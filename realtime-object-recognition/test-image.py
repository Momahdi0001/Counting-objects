#!/usr/bin/env python3
"""Run one image through the same MobileNet-SSD/NCS path as the live server."""

import argparse
from pathlib import Path

import cv2

from server import DEFAULT_BIN, DEFAULT_XML, Detector


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("--output", type=Path, default=Path("test-output.jpg"))
    parser.add_argument("--threshold", type=float, default=0.55)
    args = parser.parse_args()

    frame = cv2.imread(str(args.image))
    if frame is None:
        raise SystemExit(f"Could not read image: {args.image}")

    detector = Detector(DEFAULT_XML, DEFAULT_BIN, args.threshold)
    annotated, detections, inference_ms = detector.detect(frame, args.threshold)
    if not cv2.imwrite(str(args.output), annotated):
        raise SystemExit(f"Could not write output: {args.output}")

    print(f"Inference: {inference_ms:.1f} ms")
    print(f"Detections: {len(detections)}")
    for detection in detections:
        print(
            f"  {detection['label']}: {detection['confidence']:.1%} "
            f"{detection['box']}"
        )
    print(f"Annotated image: {args.output.resolve()}")


if __name__ == "__main__":
    main()
