"""Minimal IoU/centroid tracker used by the offline video processor."""

import math
from typing import Dict, List, Tuple


def iou(box_a: Tuple[int, int, int, int], box_b: Tuple[int, int, int, int]) -> float:
    left = max(box_a[0], box_b[0])
    top = max(box_a[1], box_b[1])
    right = min(box_a[2], box_b[2])
    bottom = min(box_a[3], box_b[3])
    if right <= left or bottom <= top:
        return 0.0
    intersection = (right - left) * (bottom - top)
    area_a = max(0, box_a[2] - box_a[0]) * max(0, box_a[3] - box_a[1])
    area_b = max(0, box_b[2] - box_b[0]) * max(0, box_b[3] - box_b[1])
    union = area_a + area_b - intersection
    return intersection / union if union else 0.0


class Track:
    def __init__(self, track_id: int, detection: Dict):
        self.track_id = track_id
        self.update(detection, first=True)
        self.frames_missed = 0

    def update(self, detection: Dict, first: bool = False):
        previous_x = getattr(self, "centroid_x", None)
        previous_y = getattr(self, "centroid_y", None)
        x1, y1, x2, y2 = detection["bbox"]
        self.bbox = (x1, y1, x2, y2)
        self.class_id = detection["class_id"]
        self.confidence = detection["confidence"]
        self.centroid_x = (x1 + x2) / 2.0
        self.centroid_y = (y1 + y2) / 2.0
        if first:
            self.prev_centroid_x = self.centroid_x
            self.prev_centroid_y = self.centroid_y
            self.frames_seen = 1
        else:
            self.prev_centroid_x = previous_x
            self.prev_centroid_y = previous_y
            self.frames_seen += 1
        self.frames_missed = 0


class CentroidTracker:
    """Greedy IoU tracker with centroid-distance fallback."""

    def __init__(self, max_missed: int = 5, iou_threshold: float = 0.30,
                 max_centroid_distance: float = 75.0):
        self.max_missed = max_missed
        self.iou_threshold = iou_threshold
        self.max_centroid_distance = max_centroid_distance
        self._next_id = 1
        self._tracks: Dict[int, Track] = {}

    def update(self, detections: List[Dict]) -> List[Track]:
        for track in self._tracks.values():
            track.frames_missed += 1

        active = list(self._tracks.values())
        pairs = []
        for track_index, track in enumerate(active):
            for detection_index, detection in enumerate(detections):
                score = iou(track.bbox, detection["bbox"])
                if score < self.iou_threshold:
                    x1, y1, x2, y2 = detection["bbox"]
                    distance = math.hypot(
                        (x1 + x2) / 2.0 - track.centroid_x,
                        (y1 + y2) / 2.0 - track.centroid_y,
                    )
                    if distance > self.max_centroid_distance:
                        continue
                    score = 0.01 * (1.0 - distance / self.max_centroid_distance)
                if track.class_id == detection["class_id"]:
                    score += 0.01
                pairs.append((score, track_index, detection_index))

        matched_tracks = set()
        matched_detections = set()
        for _, track_index, detection_index in sorted(pairs, reverse=True):
            if track_index in matched_tracks or detection_index in matched_detections:
                continue
            active[track_index].update(detections[detection_index])
            matched_tracks.add(track_index)
            matched_detections.add(detection_index)

        for detection_index, detection in enumerate(detections):
            if detection_index in matched_detections:
                continue
            track = Track(self._next_id, detection)
            self._tracks[self._next_id] = track
            self._next_id += 1

        for track_id in list(self._tracks):
            if self._tracks[track_id].frames_missed >= self.max_missed:
                del self._tracks[track_id]
        return [track for track in self._tracks.values() if track.frames_missed == 0]

    def reset(self):
        self._tracks.clear()
        self._next_id = 1
