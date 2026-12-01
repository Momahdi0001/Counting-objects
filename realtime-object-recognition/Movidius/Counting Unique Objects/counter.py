#!/usr/bin/env python3
"""Rectangular ROI entry counter for tracked objects."""

from collections import defaultdict
from typing import Dict, List, Tuple

from tracker import TrackedObject


ROI_ZONE = (0.2, 0.2, 0.8, 0.8)


class ZoneEntryCounter:
    """Counts each tracked object when its centroid enters a rectangular ROI."""

    def __init__(
        self,
        roi_zone: Tuple[float, float, float, float] = ROI_ZONE,
        min_frames_seen: int = 3,
    ):
        if len(roi_zone) != 4:
            raise ValueError("ROI zone must be (x_min, y_min, x_max, y_max)")
        x_min, y_min, x_max, y_max = roi_zone
        if not (x_min < x_max and y_min < y_max):
            raise ValueError("ROI zone minimums must be less than maximums")
        self._roi_zone = tuple(float(value) for value in roi_zone)
        self._min_frames_seen = min_frames_seen
        self._counts: Dict[str, int] = defaultdict(int)
        self._track_inside: Dict[int, bool] = {}
        self._total_entries = 0

    @property
    def roi_zone(self) -> Tuple[float, float, float, float]:
        return self._roi_zone

    @property
    def counts(self) -> Dict[str, int]:
        return dict(self._counts)

    @property
    def total_entries(self) -> int:
        return self._total_entries

    @property
    def total_crossings(self) -> int:
        """Compatibility alias for the existing HTTP response field."""
        return self._total_entries

    def update(
        self,
        tracks: List[TrackedObject],
        labels: Tuple[str, ...],
        frame_shape: Tuple[int, int] = None,
    ) -> List[Dict]:
        """Check for centroid transitions from outside to inside the ROI."""
        if frame_shape:
            height, width = frame_shape
            x_min = self._roi_zone[0] * width if 0.0 <= self._roi_zone[0] <= 1.0 else self._roi_zone[0]
            y_min = self._roi_zone[1] * height if 0.0 <= self._roi_zone[1] <= 1.0 else self._roi_zone[1]
            x_max = self._roi_zone[2] * width if 0.0 <= self._roi_zone[2] <= 1.0 else self._roi_zone[2]
            y_max = self._roi_zone[3] * height if 0.0 <= self._roi_zone[3] <= 1.0 else self._roi_zone[3]
        else:
            x_min, y_min, x_max, y_max = self._roi_zone

        events = []
        for track in tracks:
            tid = track.track_id
            inside = x_min <= track.centroid_x <= x_max and y_min <= track.centroid_y <= y_max
            previous_inside = self._track_inside.get(tid, inside)
            if (not previous_inside and inside and track.frames_seen >= self._min_frames_seen):
                label = labels[track.class_id] if track.class_id < len(labels) else "unknown"
                self._counts[label] += 1
                self._total_entries += 1
                events.append({
                    "track_id": tid, "class_id": track.class_id, "label": label,
                    "confidence": getattr(track, "confidence", 0.0),
                    "bbox": track.bbox, "entry_status": "entered",
                    "centroid_x": track.centroid_x, "centroid_y": track.centroid_y,
                })
            self._track_inside[tid] = inside

        # Clean up sides for tracks that are no longer active
        active_ids = {t.track_id for t in tracks}
        stale = [tid for tid in self._track_inside if tid not in active_ids]
        for tid in stale:
            del self._track_inside[tid]

        return events

    def reset(self):
        """Reset all counters and state."""
        self._counts.clear()
        self._track_inside.clear()
        self._total_entries = 0

    def summary(self) -> Dict:
        """Return a summary of all counting state."""
        all_labels = set(self._counts.keys())
        per_class = {}
        for label in sorted(all_labels):
            per_class[label] = {
                "entries": self._counts.get(label, 0),
                "total": self._counts.get(label, 0),
            }
        return {
            "total_entries": self._total_entries,
            "total_crossings": self._total_entries,
            "per_class": per_class,
        }


LineCrossingCounter = ZoneEntryCounter
