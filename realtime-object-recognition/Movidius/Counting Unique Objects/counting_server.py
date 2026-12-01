#!/usr/bin/env python3
"""HTTP server that counts unique objects entering a rectangular ROI.

Extends the MobileNet-SSD detection pipeline with centroid-based tracking
and line-crossing counting. Each frame is processed through:
  1. MobileNet-SSD detection (Movidius NCS / MYRIAD)
  2. Centroid tracker association (IoU matching)
  3. ROI entry check (centroid inside/outside transition)

The annotated frame shows bounding boxes, track IDs, the rectangular ROI,
and a real-time counting summary.
"""

import argparse
import csv
import datetime
import errno
import json
import math
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

# Import the parent project's detector
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from server import Detector, LABELS, COLORS, MAX_FRAME_BYTES  # noqa: E402

from tracker import CentroidTracker  # noqa: E402
from counter import ROI_ZONE, ZoneEntryCounter  # noqa: E402

ROOT = Path(__file__).resolve().parent
DEFAULT_XML = PROJECT_ROOT / "models/mobilenet-ssd/MobileNetSSD_deploy.xml"
DEFAULT_BIN = PROJECT_ROOT / "models/mobilenet-ssd/MobileNetSSD_deploy.bin"
COUNTING_HTML = ROOT / "counting.html"
CROSSINGS_CSV = ROOT / "crossings.csv"

# Descriptive text for each PASCAL VOC class (MobileNet-SSD)
CLASS_DESCRIPTIONS = {
    "background": "Background — no object detected",
    "aeroplane": "Passenger or military aircraft with wings and engines",
    "bicycle": "Two-wheeled pedal-powered vehicle with handlebars",
    "bird": "Avian animal with wings, beak, and feathers",
    "boat": "Watercraft vessel for transport on water",
    "bottle": "Glass or plastic container with narrow neck",
    "bus": "Large passenger road vehicle for public transport",
    "car": "Four-wheeled motor vehicle for personal transport",
    "cat": "Small domestic feline with whiskers and tail",
    "chair": "Seating furniture with backrest and four legs",
    "cow": "Large bovine livestock animal with horns and udder",
    "diningtable": "Flat surface furniture for eating meals",
    "dog": "Domestic canine with four legs and tail",
    "horse": "Large equine animal used for riding and transport",
    "motorbike": "Motorized two-wheeled vehicle with handlebars",
    "person": "Human individual standing or walking",
    "pottedplant": "Plant growing in a container or flowerpot",
    "sheep": "Woolly ovine livestock animal with four legs",
    "sofa": "Cushioned multi-seat furniture for sitting or lying",
    "train": "Rail vehicle running on tracks with multiple carriages",
    "tvmonitor": "Electronic display screen for television or computer",
}

class CountingPipeline:
    """Detection + tracking + ROI entry counting in a single pipeline."""

    def __init__(
        self,
        detector: Detector,
        roi_zone=ROI_ZONE,
        csv_path: Path = None,
        max_missed: int = 5,
        iou_threshold: float = 0.30,
        min_frames_seen: int = 3,
        max_centroid_distance: float = 75.0,
    ):
        self._detector = detector
        self._csv_path = csv_path
        self._tracker = CentroidTracker(
            max_missed=max_missed,
            iou_threshold=iou_threshold,
            min_frames_seen=min_frames_seen,
            max_centroid_distance=max_centroid_distance,
        )
        self._counter = ZoneEntryCounter(
            roi_zone=roi_zone,
            min_frames_seen=min_frames_seen,
        )
        self._lock = threading.Lock()
        self._csv_lock = threading.Lock()

        # Initialize CSV with header if path is set and file doesn't exist
        if self._csv_path is not None:
            self._init_csv()

    def _init_csv(self):
        """Create the CSV file with header row if it doesn't exist."""
        with self._csv_lock:
            if not self._csv_path.exists():
                self._csv_path.write_text(
                    "timestamp,track_id,class_name,confidence,bbox,entry_status\n"
                )

    def _log_entry(self, event):
        """Append a crossing event to the CSV file."""
        if self._csv_path is None:
            return
        label = event["label"]
        now = datetime.datetime.now().isoformat(timespec="seconds")
        with self._csv_lock:
            with open(self._csv_path, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    now,
                    event["track_id"],
                    label,
                    f"{event.get('confidence', 0.0):.4f}",
                    str(event.get("bbox", ())),
                    event.get("entry_status", "entered"),
                ])

    @property
    def counter(self) -> ZoneEntryCounter:
        return self._counter

    def process(self, frame: np.ndarray, threshold: float):
        """Run detection, tracking, and counting on a single frame.

        Returns:
            Tuple of (annotated_frame, detections, inference_ms, tracks, crossing_events).
        """
        height, width = frame.shape[:2]

        # Detection
        with self._lock:
            annotated, detections, inference_ms = self._detector.detect(frame, threshold)

        # Tracking
        tracks = self._tracker.update(detections)

        # Counting
        crossing_events = self._counter.update(tracks, LABELS, frame_shape=(height, width))

        # Log crossing events to CSV
        for event in crossing_events:
            self._log_entry(event)

        # Draw tracking and counting annotations on top of detection annotations
        self._draw_tracks(annotated, tracks)
        self._draw_roi(annotated)
        self._draw_counter(annotated)
        self._draw_crossing_events(annotated, crossing_events)

        return annotated, detections, inference_ms, tracks, crossing_events

    def _draw_tracks(self, image: np.ndarray, tracks):
        """Draw track IDs and centroids on the image."""
        for track in tracks:
            if track.frames_seen < 2:
                continue
            cx, cy = int(track.centroid_x), int(track.centroid_y)
            cv2.circle(image, (cx, cy), 4, (255, 255, 0), -1)
            cv2.putText(
                image,
                f"ID:{track.track_id}",
                (cx + 6, cy - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.40,
                (255, 255, 0),
                1,
                cv2.LINE_AA,
            )

    def _draw_roi(self, image: np.ndarray):
        """Draw the configured rectangular ROI."""
        x_min, y_min, x_max, y_max = self._counter.roi_zone
        height, width = image.shape[:2]
        x1_i = int(x_min * width) if 0.0 <= x_min <= 1.0 else int(x_min)
        y1_i = int(y_min * height) if 0.0 <= y_min <= 1.0 else int(y_min)
        x2_i = int(x_max * width) if 0.0 <= x_max <= 1.0 else int(x_max)
        y2_i = int(y_max * height) if 0.0 <= y_max <= 1.0 else int(y_max)
        cv2.rectangle(image, (x1_i, y1_i), (x2_i, y2_i), (0, 255, 255), 2)
        cv2.putText(image, "ROI Zone", (x1_i + 4, max(18, y1_i - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)

    def _draw_counter(self, image: np.ndarray):
        """Draw the counting summary overlay."""
        summary = self._counter.summary()
        y = 20
        cv2.putText(
            image,
            f"ROI entries: {summary['total_entries']}",
            (8, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )
        y += 20
        for label, counts in summary.get("per_class", {}).items():
            if counts["total"] > 0:
                cv2.putText(
                    image,
                    f"  {label}: {counts['total']}",
                    (8, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.40,
                    (200, 255, 200),
                    1,
                    cv2.LINE_AA,
                )
                y += 16

    def _draw_crossing_events(self, image: np.ndarray, events):
        """Flash a brief alert for newly entered objects."""
        for event in events:
            text = f"{event['label']} entered ROI!"
            h, w = image.shape[:2]
            cv2.putText(
                image,
                text,
                (w // 2 - 80, h - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )

    def reset(self):
        """Reset tracking and counting state."""
        self._tracker.reset()
        self._counter.reset()


def make_handler(
    pipeline: CountingPipeline,
    jpeg_quality: int,
    counting_html: Path,
):
    """Build a RequestHandler class with the counting pipeline wired in."""

    class RequestHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            parsed = urlparse(self.path)
            if parsed.path == "/" or parsed.path == "/counting.html":
                body = counting_html.read_bytes()
                self._send_bytes(HTTPStatus.OK, body, "text/html; charset=utf-8")
                return

            if parsed.path == "/health":
                self._send_bytes(
                    HTTPStatus.OK,
                    json.dumps({
                        "status": "ok",
                        "target": "MYRIAD",
                        "pipeline": "counting",
                        "total_entries": pipeline.counter.total_entries,
                        "total_crossings": pipeline.counter.total_crossings,
                    }).encode(),
                    "application/json",
                )
                return

            if parsed.path == "/counts":
                summary = pipeline.counter.summary()
                self._send_bytes(
                    HTTPStatus.OK,
                    json.dumps(summary).encode(),
                    "application/json",
                )
                return

            if parsed.path == "/reset":
                pipeline.reset()
                self._send_bytes(
                    HTTPStatus.OK,
                    json.dumps({"status": "reset"}).encode(),
                    "application/json",
                )
                return

            if parsed.path == "/crossings.csv":
                csv_path = pipeline._csv_path
                if csv_path is not None and csv_path.is_file():
                    body = csv_path.read_bytes()
                    self._send_bytes(HTTPStatus.OK, body, "text/csv; charset=utf-8")
                else:
                    self._send_bytes(
                        HTTPStatus.OK,
                        b"timestamp,track_id,class_name,confidence,bbox,entry_status\n",
                        "text/csv; charset=utf-8",
                    )
                return

            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self):
            parsed = urlparse(self.path)
            if parsed.path != "/detect":
                self.send_error(HTTPStatus.NOT_FOUND)
                return

            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self.send_error(HTTPStatus.BAD_REQUEST, "Invalid Content-Length")
                return
            if length <= 0 or length > MAX_FRAME_BYTES:
                self.send_error(
                    HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                    f"JPEG must be between 1 and {MAX_FRAME_BYTES} bytes",
                )
                return

            encoded = np.frombuffer(self.rfile.read(length), dtype=np.uint8)
            frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
            if frame is None:
                self.send_error(HTTPStatus.BAD_REQUEST, "Body is not a valid image")
                return

            query = parse_qs(parsed.query)
            try:
                threshold = float(query.get("threshold", [pipeline._detector.threshold])[0])
                threshold = max(0.05, min(0.99, threshold))
            except (TypeError, ValueError):
                threshold = pipeline._detector.threshold

            try:
                annotated, detections, inference_ms, tracks, events = pipeline.process(
                    frame, threshold
                )
                ok, result = cv2.imencode(
                    ".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]
                )
                if not ok:
                    raise RuntimeError("JPEG encoding failed")
            except (cv2.error, AttributeError, RuntimeError, FileNotFoundError) as error:
                self.send_error(HTTPStatus.INTERNAL_SERVER_ERROR, str(error))
                return

            body = result.tobytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Inference-Ms", f"{inference_ms:.3f}")
            self.send_header("X-Detections", str(len(detections)))
            self.send_header("X-Tracks", str(len(tracks)))
            self.send_header("X-Crossings", str(pipeline.counter.total_crossings))
            self.end_headers()
            self.wfile.write(body)

        def _send_bytes(self, status, body, content_type):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt, *args):
            print(
                f"{self.log_date_time_string()} {self.client_address[0]} "
                f"{fmt % args}",
                flush=True,
            )

    return RequestHandler


def parse_args():
    parser = argparse.ArgumentParser(
        description="Object counting server: detect, track, and count ROI entries."
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=8082, type=int)
    parser.add_argument("--threshold", default=0.55, type=float)
    parser.add_argument("--jpeg-quality", default=60, type=int)
    parser.add_argument("--model-xml", default=DEFAULT_XML, type=Path)
    parser.add_argument("--model-bin", default=DEFAULT_BIN, type=Path)
    parser.add_argument(
        "--inference-timeout", default=5.0, type=float,
        help="Seconds to wait for NCS inference before reinitializing")
    parser.add_argument("--roi-x-min", default=ROI_ZONE[0], type=float)
    parser.add_argument("--roi-y-min", default=ROI_ZONE[1], type=float)
    parser.add_argument("--roi-x-max", default=ROI_ZONE[2], type=float)
    parser.add_argument("--roi-y-max", default=ROI_ZONE[3], type=float)
    parser.add_argument(
        "--max-missed", default=5, type=int,
        help="Max frames a track can be missed before removal")
    parser.add_argument(
        "--iou-threshold", default=0.30, type=float,
        help="IoU threshold for track-detection association")
    parser.add_argument(
        "--min-frames-seen", default=3, type=int,
        help="Min frames a track must be seen before counting crossings")
    parser.add_argument(
        "--max-centroid-distance", default=75.0, type=float,
        help="Max pixel distance for centroid-distance tracker fallback (default: 75.0)")
    parser.add_argument(
        "--csv-path", default=CROSSINGS_CSV, type=Path,
        help="Path to CSV file for crossing event logs (default: crossings.csv)")
    return parser.parse_args()


def main():
    args = parse_args()
    if not COUNTING_HTML.is_file():
        raise FileNotFoundError(f"Web interface not found: {COUNTING_HTML}")
    if not 1 <= args.port <= 65535:
        raise ValueError("Port must be between 1 and 65535")

    print("Loading MobileNet-SSD FP16 on MYRIAD...", flush=True)
    detector = Detector(
        args.model_xml,
        args.model_bin,
        args.threshold,
        target="MYRIAD",
        inference_timeout=max(1.0, args.inference_timeout),
    )

    pipeline = CountingPipeline(
        detector=detector,
        csv_path=args.csv_path,
        roi_zone=(args.roi_x_min, args.roi_y_min, args.roi_x_max, args.roi_y_max),
        max_missed=args.max_missed,
        iou_threshold=args.iou_threshold,
        min_frames_seen=args.min_frames_seen,
        max_centroid_distance=args.max_centroid_distance,
    )

    handler = make_handler(pipeline, max(30, min(95, args.jpeg_quality)), COUNTING_HTML)
    try:
        server = ThreadingHTTPServer((args.host, args.port), handler)
    except OSError as error:
        if error.errno == errno.EADDRINUSE:
            raise RuntimeError(
                f"Port {args.port} is already in use. Stop the existing "
                f"server or start with --port <free-port>."
            ) from error
        raise
    server.daemon_threads = True
    roi = pipeline.counter.roi_zone
    print(f"ROI zone: ({roi[0]:.2f}, {roi[1]:.2f}) -> ({roi[2]:.2f}, {roi[3]:.2f})", flush=True)
    print(f"Ready: http://{args.host}:{args.port}", flush=True)
    print("Press Ctrl+C to stop.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping...", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
