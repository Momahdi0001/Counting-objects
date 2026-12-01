#!/usr/bin/env python3
"""Offline MobileNet-SSD forbidden-zone intrusion video processor."""

import argparse
import csv
import datetime as dt
import math
from pathlib import Path
from typing import Dict, Tuple

import cv2

from tracker import CentroidTracker


# Configuration section: normalized coordinates or absolute pixels.
FORBIDDEN_ZONE = (0.25, 0.25, 0.75, 0.75)
DEFAULT_THRESHOLD = 0.55
DEFAULT_JPEG_MODEL_DIR = Path(__file__).resolve().parent / "models" / "mobilenet-ssd"

LABELS = (
    "background", "aeroplane", "bicycle", "bird", "boat", "bottle", "bus",
    "car", "cat", "chair", "cow", "diningtable", "dog", "horse", "motorbike",
    "person", "pottedplant", "sheep", "sofa", "train", "tvmonitor",
)
COLORS = tuple(
    (int((37 * index + 80) % 255), int((17 * index + 170) % 255),
     int((29 * index + 230) % 255))
    for index in range(len(LABELS))
)


def resolve_zone(zone: Tuple[float, float, float, float],
                 width: int, height: int) -> Tuple[int, int, int, int]:
    x_min, y_min, x_max, y_max = zone
    values = (
        x_min * width if 0.0 <= x_min <= 1.0 else x_min,
        y_min * height if 0.0 <= y_min <= 1.0 else y_min,
        x_max * width if 0.0 <= x_max <= 1.0 else x_max,
        y_max * height if 0.0 <= y_max <= 1.0 else y_max,
    )
    x1, y1, x2, y2 = (int(round(value)) for value in values)
    return max(0, x1), max(0, y1), min(width - 1, x2), min(height - 1, y2)


class Detector:
    def __init__(self, model_xml: Path, model_bin: Path, target: str,
                 threshold: float):
        if not model_xml.is_file() or not model_bin.is_file():
            raise FileNotFoundError(
                f"Model files not found: {model_xml} and {model_bin}. "
                "Copy MobileNetSSD_deploy.xml/.bin into this subproject or "
                "provide --model-xml and --model-bin."
            )
        self.threshold = threshold
        self.target = target
        self.net = cv2.dnn.readNet(str(model_xml), str(model_bin))
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_INFERENCE_ENGINE)
        if target == "MYRIAD":
            self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_MYRIAD)
        else:
            self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

    def detect(self, frame, threshold: float):
        height, width = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(
            frame, scalefactor=0.007843, size=(300, 300),
            mean=(127.5, 127.5, 127.5), swapRB=False, crop=False,
        )
        self.net.setInput(blob)
        output = self.net.forward()
        detections = []
        for row in output.reshape(-1, 7):
            image_id, class_value, confidence, left, top, right, bottom = row
            if image_id < 0:
                break
            confidence = float(confidence)
            class_id = int(class_value)
            if (not math.isfinite(confidence) or confidence < threshold or
                    class_id <= 0 or class_id >= len(LABELS)):
                continue
            bbox = (
                max(0, min(width - 1, int(left * width))),
                max(0, min(height - 1, int(top * height))),
                max(0, min(width - 1, int(right * width))),
                max(0, min(height - 1, int(bottom * height))),
            )
            if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
                continue
            detections.append({
                "class_id": class_id, "confidence": confidence, "bbox": bbox,
            })
        return detections


def parse_args():
    parser = argparse.ArgumentParser(
        description="Process a video offline for forbidden-zone intrusions."
    )
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).resolve().parent / "output_video.mp4")
    parser.add_argument("--csv", type=Path,
                        default=Path(__file__).resolve().parent / "intrusion_events.csv")
    parser.add_argument("--model-xml", type=Path,
                        default=DEFAULT_JPEG_MODEL_DIR / "MobileNetSSD_deploy.xml")
    parser.add_argument("--model-bin", type=Path,
                        default=DEFAULT_JPEG_MODEL_DIR / "MobileNetSSD_deploy.bin")
    parser.add_argument("--target", choices=("CPU", "MYRIAD"), default="CPU")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--min-frames-seen", type=int, default=3)
    parser.add_argument("--max-missed", type=int, default=5)
    parser.add_argument("--iou-threshold", type=float, default=0.30)
    parser.add_argument("--max-centroid-distance", type=float, default=75.0)
    parser.add_argument("--zone", nargs=4, type=float, metavar=("X_MIN", "Y_MIN", "X_MAX", "Y_MAX"),
                        default=FORBIDDEN_ZONE,
                        help="Forbidden zone as normalized fractions or pixel values")
    return parser.parse_args()


def write_event(writer, frame_index: int, fps: float, track, label: str):
    timestamp = dt.datetime.now().isoformat(timespec="seconds")
    video_time = frame_index / fps if fps > 0 else 0.0
    writer.writerow([
        timestamp, f"{video_time:.3f}", frame_index, track.track_id, label,
        f"{track.confidence:.4f}", str(track.bbox), "entered_forbidden_zone",
    ])


def main():
    args = parse_args()
    if not args.input.is_file():
        raise FileNotFoundError(f"Input video not found: {args.input}")
    if not 0.0 < args.threshold < 1.0:
        raise ValueError("--threshold must be between 0 and 1")
    x_min, y_min, x_max, y_max = args.zone
    if x_min >= x_max or y_min >= y_max:
        raise ValueError("Forbidden zone minimums must be less than maximums")

    project_dir = Path(__file__).resolve().parent
    output_path = args.output.resolve()
    csv_path = args.csv.resolve()
    if project_dir not in output_path.parents and output_path != project_dir:
        raise ValueError(f"Output must be inside {project_dir}")
    if project_dir not in csv_path.parents and csv_path != project_dir:
        raise ValueError(f"CSV output must be inside {project_dir}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    capture = cv2.VideoCapture(str(args.input))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open input video: {args.input}")
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    fps = fps if math.isfinite(fps) and fps > 0 else 30.0
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    zone = resolve_zone(args.zone, width, height)

    writer = cv2.VideoWriter(
        str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    actual_output_path = output_path
    if not writer.isOpened():
        writer.release()
        actual_output_path = output_path.with_suffix(".avi")
        writer = cv2.VideoWriter(
            str(actual_output_path), cv2.VideoWriter_fourcc(*"MJPG"),
            fps, (width, height)
        )
    if not writer.isOpened():
        capture.release()
        raise RuntimeError(f"Could not create output video: {output_path} or {actual_output_path}")

    detector = Detector(args.model_xml, args.model_bin, args.target, args.threshold)
    tracker = CentroidTracker(
        max_missed=args.max_missed, iou_threshold=args.iou_threshold,
        max_centroid_distance=args.max_centroid_distance,
    )
    inside_by_id: Dict[int, bool] = {}
    with open(csv_path, "w", newline="", encoding="utf-8") as csv_file:
        event_writer = csv.writer(csv_file)
        event_writer.writerow([
            "timestamp", "video_time_seconds", "frame_index", "track_id",
            "class_name", "confidence", "bbox", "intrusion_status",
        ])
        frame_index = 0
        entries = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            detections = detector.detect(frame, args.threshold)
            tracks = tracker.update(detections)
            active_ids = {track.track_id for track in tracks}
            for track in tracks:
                x1, y1, x2, y2 = track.bbox
                inside = (zone[0] <= track.centroid_x <= zone[2] and
                          zone[1] <= track.centroid_y <= zone[3])
                previous = inside_by_id.get(track.track_id, inside)
                if (not previous and inside and
                        track.frames_seen >= args.min_frames_seen):
                    label = LABELS[track.class_id]
                    write_event(event_writer, frame_index, fps, track, label)
                    entries += 1
                inside_by_id[track.track_id] = inside
                color = (0, 0, 255) if inside else COLORS[track.class_id]
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, f"ID:{track.track_id} {LABELS[track.class_id]} "
                            f"{track.confidence:.0%}", (x1, max(18, y1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
                cv2.circle(frame, (int(track.centroid_x), int(track.centroid_y)),
                           4, color, -1)
            for track_id in set(inside_by_id) - active_ids:
                del inside_by_id[track_id]
            cv2.rectangle(frame, zone[:2], zone[2:], (0, 0, 255), 2)
            cv2.putText(frame, f"FORBIDDEN ZONE | Intrusions: {entries}",
                        (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255),
                        2, cv2.LINE_AA)
            writer.write(frame)
            frame_index += 1
            if frame_index % 100 == 0:
                print(f"Processed {frame_index}/{frame_count or '?'} frames; "
                      f"intrusions={entries}", flush=True)

    capture.release()
    writer.release()
    print(f"Completed: {frame_index} frames, {entries} intrusions")
    print(f"Video: {actual_output_path}")
    print(f"CSV:   {csv_path}")


if __name__ == "__main__":
    main()
