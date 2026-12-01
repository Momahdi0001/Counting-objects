#!/usr/bin/env python3
"""Centroid-based object tracker with IoU matching for the NCS pipeline.

Implements a simple yet effective multi-object tracker that associates
MobileNet-SSD detections across consecutive frames using bounding-box IoU.
Unmatched detections receive new track IDs; stale tracks are pruned after
a configurable number of missed frames.
"""

import math
import time
from typing import Dict, List, Optional, Tuple


class TrackedObject:
    """A single tracked object across frames."""

    __slots__ = (
        "track_id",
        "class_id",
        "confidence",
        "centroid_x",
        "centroid_y",
        "bbox",
        "frames_seen",
        "frames_missed",
        "last_seen",
        "crossed_line",
        "cross_direction",
        "prev_centroid_x",
        "prev_centroid_y",
    )

    def __init__(
        self,
        track_id: int,
        class_id: int,
        centroid_x: float,
        centroid_y: float,
        bbox: Tuple[int, int, int, int],
        confidence: float = 0.0,
    ):
        self.track_id = track_id
        self.class_id = class_id
        self.confidence = confidence
        self.centroid_x = centroid_x
        self.centroid_y = centroid_y
        self.prev_centroid_x = centroid_x
        self.prev_centroid_y = centroid_y
        self.bbox = bbox
        self.frames_seen = 1
        self.frames_missed = 0
        self.last_seen = time.perf_counter()
        self.crossed_line = False
        self.cross_direction = 0

    def update(
        self,
        centroid_x: float,
        centroid_y: float,
        bbox: Tuple[int, int, int, int],
        confidence: float = 0.0,
    ):
        """Update track with a new detection match."""
        self.prev_centroid_x = self.centroid_x
        self.prev_centroid_y = self.centroid_y
        self.centroid_x = centroid_x
        self.centroid_y = centroid_y
        self.bbox = bbox
        self.confidence = confidence
        self.frames_seen += 1
        self.frames_missed = 0
        self.last_seen = time.perf_counter()

    def mark_missed(self):
        """Mark this track as not matched in the current frame."""
        self.frames_missed += 1


def _iou(box_a: Tuple[int, int, int, int], box_b: Tuple[int, int, int, int]) -> float:
    """Intersection over Union between two bounding boxes (x1, y1, x2, y2)."""
    x1_a, y1_a, x2_a, y2_a = box_a
    x1_b, y1_b, x2_b, y2_b = box_b

    x_left = max(x1_a, x1_b)
    y_top = max(y1_a, y1_b)
    x_right = min(x2_a, x2_b)
    y_bottom = min(y2_a, y2_b)

    if x_right <= x_left or y_bottom <= y_top:
        return 0.0

    inter_area = (x_right - x_left) * (y_bottom - y_top)
    area_a = (x2_a - x1_a) * (y2_a - y1_a)
    area_b = (x2_b - x1_b) * (y2_b - y1_b)
    return inter_area / (area_a + area_b - inter_area)


class CentroidTracker:
    """Multi-object tracker using greedy IoU and centroid-distance association."""

    def __init__(
        self,
        max_missed: int = 5,
        iou_threshold: float = 0.30,
        min_frames_seen: int = 3,
        max_centroid_distance: float = 75.0,
    ):
        self._max_missed = max_missed
        self._iou_threshold = iou_threshold
        self._min_frames_seen = min_frames_seen
        self._max_centroid_distance = max_centroid_distance
        self._next_id = 1
        self._tracks: Dict[int, TrackedObject] = {}

    @property
    def tracks(self) -> Dict[int, TrackedObject]:
        return self._tracks

    def update(
        self,
        detections: List[Dict],
    ) -> List[TrackedObject]:
        for track in self._tracks.values():
            track.mark_missed()

        if not detections:
            self._prune_stale()
            return [t for t in self._tracks.values() if t.frames_missed == 0]

        det_boxes = []
        det_centroids = []
        for d in detections:
            x1, y1, x2, y2 = d["x1"], d["y1"], d["x2"], d["y2"]
            det_boxes.append((x1, y1, x2, y2))
            det_centroids.append(((x1 + x2) / 2.0, (y1 + y2) / 2.0))

        active_tracks = [t for t in self._tracks.values() if t.frames_missed < self._max_missed]
        if not active_tracks:
            for i, d in enumerate(detections):
                cx, cy = det_centroids[i]
                box = det_boxes[i]
                new_track = TrackedObject(
                    self._next_id, d["class_id"], cx, cy, box, d.get("confidence", 0.0)
                )
                self._tracks[self._next_id] = new_track
                self._next_id += 1
            self._prune_stale()
            return [t for t in self._tracks.values() if t.frames_missed == 0]

        pairs = []
        for ti, track in enumerate(active_tracks):
            tc_x = (track.bbox[0] + track.bbox[2]) / 2.0
            tc_y = (track.bbox[1] + track.bbox[3]) / 2.0
            for di, det_box in enumerate(det_boxes):
                score = _iou(track.bbox, det_box)
                if score >= self._iou_threshold:
                    if track.class_id == detections[di]["class_id"]:
                        score += 0.01
                    pairs.append((score, ti, di))
                else:
                    # IoU too low — fall back to centroid distance
                    dc_x, dc_y = det_centroids[di]
                    dist = math.hypot(dc_x - tc_x, dc_y - tc_y)
                    if dist <= self._max_centroid_distance:
                        score = 0.01 * (1.0 - dist / self._max_centroid_distance)
                        if track.class_id == detections[di]["class_id"]:
                            score += 0.005
                        pairs.append((score, ti, di))

        pairs.sort(key=lambda x: x[0], reverse=True)

        matched_tracks = set()
        matched_dets = set()

        for score, ti, di in pairs:
            if ti in matched_tracks or di in matched_dets:
                continue
            track = active_tracks[ti]
            cx, cy = det_centroids[di]
            box = det_boxes[di]
            track.update(cx, cy, box, detections[di].get("confidence", 0.0))
            track.class_id = detections[di]["class_id"]
            matched_tracks.add(ti)
            matched_dets.add(di)

        for di in range(len(detections)):
            if di not in matched_dets:
                cx, cy = det_centroids[di]
                box = det_boxes[di]
                new_track = TrackedObject(
                    self._next_id,
                    detections[di]["class_id"],
                    cx,
                    cy,
                    box,
                    detections[di].get("confidence", 0.0),
                )
                self._tracks[self._next_id] = new_track
                self._next_id += 1

        self._prune_stale()
        return [t for t in self._tracks.values() if t.frames_missed == 0]

    def _prune_stale(self):
        stale = [
            tid
            for tid, track in self._tracks.items()
            if track.frames_missed >= self._max_missed
        ]
        for tid in stale:
            del self._tracks[tid]

    def reset(self):
        self._tracks.clear()
        self._next_id = 1

    @property
    def total_tracks(self) -> int:
        return self._next_id - 1
