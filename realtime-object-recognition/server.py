#!/usr/bin/env python3
"""Browser-webcam MobileNet-SSD server for OpenVINO 2020.3 + Movidius NCS v1."""

import argparse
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


ROOT = Path(__file__).resolve().parent
DEFAULT_XML = ROOT / "models/mobilenet-ssd/MobileNetSSD_deploy.xml"
DEFAULT_BIN = ROOT / "models/mobilenet-ssd/MobileNetSSD_deploy.bin"
INDEX_HTML = ROOT / "web/index.html"
MAX_FRAME_BYTES = 3 * 1024 * 1024

LABELS = (
    "background",
    "aeroplane",
    "bicycle",
    "bird",
    "boat",
    "bottle",
    "bus",
    "car",
    "cat",
    "chair",
    "cow",
    "diningtable",
    "dog",
    "horse",
    "motorbike",
    "person",
    "pottedplant",
    "sheep",
    "sofa",
    "train",
    "tvmonitor",
)

COLORS = tuple(
    (int((37 * i + 80) % 255), int((17 * i + 170) % 255), int((29 * i + 230) % 255))
    for i in range(len(LABELS))
)


class Detector:
    def __init__(
        self,
        xml_path: Path,
        bin_path: Path,
        threshold: float,
        target: str = "CPU",
        inference_timeout: float = 5.0,
    ):
        self._xml_path = xml_path
        self._bin_path = bin_path
        self.threshold = threshold
        self._target = target
        self._inference_timeout = inference_timeout
        self._lock = threading.Lock()
        self._net = None
        self._init_net()

    def _init_net(self):
        """Create or recreate the OpenCV DNN network on the selected target."""
        xml_path = self._xml_path
        bin_path = self._bin_path
        if not xml_path.is_file() or not bin_path.is_file():
            raise FileNotFoundError(f"Model files not found: {xml_path}, {bin_path}")
        self.net = cv2.dnn.readNet(str(xml_path), str(bin_path))
        if self._target == "CPU":
            self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_INFERENCE_ENGINE)
            self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        else:
            self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_INFERENCE_ENGINE)
            self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_MYRIAD)

    def detect(self, frame: np.ndarray, threshold: float):
        height, width = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(
            frame,
            scalefactor=0.007843,
            size=(300, 300),
            mean=(127.5, 127.5, 127.5),
            swapRB=False,
            crop=False,
        )

        started = time.perf_counter()

        # Try to acquire the lock with a timeout.  If the previous forward()
        # call is hung (e.g. NCS disconnected), we reinitialize the detector
        # so that subsequent requests can continue.
        if not self._lock.acquire(timeout=self._inference_timeout):
            print(
                "WARNING: Inference lock timed out — NCS may have disconnected. "
                "Reinitializing detector...",
                flush=True,
            )
            self._recover()
            self._lock.acquire()

        try:
            self.net.setInput(blob)
            output = self.net.forward()
        except (cv2.error, AttributeError, RuntimeError) as error:
            print(
                f"WARNING: Inference error ({error}) — reinitializing detector.",
                file=sys.stderr,
                flush=True,
            )
            self._recover()
            raise
        finally:
            self._lock.release()

        inference_ms = (time.perf_counter() - started) * 1000.0

        detections = []
        for row in output.reshape(-1, 7):
            image_id, class_id_value, confidence, left, top, right, bottom = row
            if image_id < 0:
                break
            confidence_f = float(confidence)
            if not math.isfinite(confidence_f) or confidence_f < threshold:
                continue

            class_id = int(class_id_value)
            if class_id <= 0 or class_id >= len(LABELS):
                continue

            x1 = max(0, min(width - 1, int(float(left) * width)))
            y1 = max(0, min(height - 1, int(float(top) * height)))
            x2 = max(0, min(width - 1, int(float(right) * width)))
            y2 = max(0, min(height - 1, int(float(bottom) * height)))
            if x2 <= x1 or y2 <= y1:
                continue

            detections.append({
                "class_id": class_id,
                "confidence": confidence_f,
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
            })

        # Only draw annotations if there are detections (saves CPU on empty frames)
        if detections:
            for d in detections:
                label = LABELS[d["class_id"]]
                score = d["confidence"]
                color = COLORS[d["class_id"]]
                text = f"{label} {score:.0%}"
                x1, y1, x2, y2 = d["x1"], d["y1"], d["x2"], d["y2"]

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                (text_width, text_height), baseline = cv2.getTextSize(
                    text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1
                )
                text_top = max(0, y1 - text_height - baseline - 6)
                cv2.rectangle(
                    frame,
                    (x1, text_top),
                    (min(width - 1, x1 + text_width + 8), y1),
                    color,
                    -1,
                )
                cv2.putText(
                    frame,
                    text,
                    (x1 + 4, max(text_height + 1, y1 - baseline - 3)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )

        engine_name = "NCS" if self._target == "MYRIAD" else "CPU"
        overlay = f"{engine_name} inference: {inference_ms:.1f} ms | objects: {len(detections)}"
        cv2.putText(
            frame,
            overlay,
            (10, height - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )
        return frame, detections, inference_ms

    def _recover(self):
        """Recreate the network after a failed inference."""
        self.net = None
        self._init_net()


def make_handler(detector: Detector, jpeg_quality: int):
    class RequestHandler(BaseHTTPRequestHandler):
        server_version = "PiNCSObjectRecognition/1.0"

        def do_GET(self):
            path = urlparse(self.path).path
            if path == "/":
                page = INDEX_HTML.read_text(encoding="utf-8")
                if detector._target == "CPU":
                    page = (
                        page
                        .replace("Raspberry Pi NCS Object Recognition",
                                 "Raspberry Pi Object Recognition")
                        .replace("Raspberry Pi + Movidius NCS object recognition",
                                 "Raspberry Pi object recognition")
                        .replace("NCS inference", "CPU inference")
                        .replace("prevents overwhelming the NCS",
                                 "keeps CPU request load manageable")
                    )
                self._send_bytes(
                    HTTPStatus.OK,
                    page.encode("utf-8"),
                    "text/html; charset=utf-8",
                )
                return
            if path == "/health":
                payload = json.dumps(
                    {
                        "ok": True,
                        "model": "MobileNet-SSD FP16",
                        "device": f"{detector._target} {'(Movidius NCS v1)' if detector._target == 'MYRIAD' else '(Raspberry Pi CPU)'}",
                        "labels": LABELS[1:],
                    }
                ).encode()
                self._send_bytes(HTTPStatus.OK, payload, "application/json")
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
                threshold = float(query.get("threshold", [detector.threshold])[0])
                threshold = max(0.05, min(0.99, threshold))
            except (TypeError, ValueError):
                threshold = detector.threshold

            try:
                annotated, detections, inference_ms = detector.detect(frame, threshold)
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
        description="Receive browser webcam JPEGs and run MobileNet-SSD on NCS v1."
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=8080, type=int)
    parser.add_argument("--threshold", default=0.55, type=float)
    parser.add_argument("--jpeg-quality", default=60, type=int)
    parser.add_argument("--model-xml", default=DEFAULT_XML, type=Path)
    parser.add_argument("--model-bin", default=DEFAULT_BIN, type=Path)
    parser.add_argument(
        "--target", default="CPU", choices=["CPU", "MYRIAD"],
        help="Inference target device: CPU (Raspberry Pi CPU) or MYRIAD (Movidius NCS) (default: CPU)")
    parser.add_argument(
        "--inference-timeout", default=5.0, type=float,
        help="Seconds to wait for NCS inference before reinitializing (default: 5.0)")
    return parser.parse_args()


def main():
    args = parse_args()
    if not INDEX_HTML.is_file():
        raise FileNotFoundError(f"Web interface not found: {INDEX_HTML}")
    if not 1 <= args.port <= 65535:
        raise ValueError("Port must be between 1 and 65535")

    print(f"Loading MobileNet-SSD FP16 on {args.target}...", flush=True)
    detector = Detector(
        args.model_xml,
        args.model_bin,
        args.threshold,
        target=args.target,
        inference_timeout=max(1.0, args.inference_timeout),
    )
    handler = make_handler(detector, max(30, min(95, args.jpeg_quality)))
    try:
        server = ThreadingHTTPServer((args.host, args.port), handler)
    except OSError as error:
        if error.errno == errno.EADDRINUSE:
            raise RuntimeError(
                f"Port {args.port} is already in use. Stop the existing "
                f"object-recognition server or start this target with "
                f"--port <free-port>."
            ) from error
        raise
    server.daemon_threads = True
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
