#!/usr/bin/env python3
"""Batch helper using an already-running NCS counting HTTP server."""

import argparse
import csv
import datetime as dt
import urllib.request
from pathlib import Path

import cv2

FORBIDDEN_ZONE = (0.25, 0.25, 0.75, 0.75)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--server", default="http://127.0.0.1:8082/detect")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    output = args.output.resolve()
    csv_path = args.csv.resolve()
    if root not in output.parents or root not in csv_path.parents:
        raise ValueError("Output and CSV must be inside the isolated project")

    capture = cv2.VideoCapture(str(args.input))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open {args.input}")
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    zone = (
        int(FORBIDDEN_ZONE[0] * width), int(FORBIDDEN_ZONE[1] * height),
        int(FORBIDDEN_ZONE[2] * width), int(FORBIDDEN_ZONE[3] * height),
    )
    writer = cv2.VideoWriter(
        str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    if not writer.isOpened():
        writer.release()
        output = output.with_suffix(".avi")
        writer = cv2.VideoWriter(
            str(output), cv2.VideoWriter_fourcc(*"MJPG"), fps, (width, height)
        )
    if not writer.isOpened():
        capture.release()
        raise RuntimeError("Could not create output video")

    with open(csv_path, "w", newline="", encoding="utf-8") as event_file:
        events = csv.writer(event_file)
        events.writerow(["timestamp", "frame_index", "track_id", "class_name",
                         "confidence", "bbox", "intrusion_status"])
        frame_index = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            encoded_ok, encoded = cv2.imencode(
                ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70]
            )
            if not encoded_ok:
                raise RuntimeError(f"Could not encode frame {frame_index}")
            request = urllib.request.Request(
                f"{args.server}?threshold=0.55",
                data=encoded.tobytes(),
                headers={"Content-Type": "image/jpeg"},
                method="POST",
            )
            with urllib.request.urlopen(request, timeout=30) as response:
                annotated = cv2.imdecode(
                    __import__("numpy").frombuffer(response.read(), dtype="uint8"),
                    cv2.IMREAD_COLOR,
                )
            if annotated is None:
                raise RuntimeError(f"Server returned invalid JPEG at frame {frame_index}")
            cv2.rectangle(annotated, zone[:2], zone[2:], (0, 0, 255), 2)
            cv2.putText(annotated, "FORBIDDEN ZONE (0.25,0.25)-(0.75,0.75)",
                        (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255),
                        1, cv2.LINE_AA)
            writer.write(annotated)
            frame_index += 1
            if frame_index % 25 == 0:
                print(f"Processed {frame_index} frames", flush=True)
    capture.release()
    writer.release()
    print(f"Completed {frame_index} frames")
    print(f"Video: {output}")
    print(f"CSV: {csv_path}")


if __name__ == "__main__":
    main()
