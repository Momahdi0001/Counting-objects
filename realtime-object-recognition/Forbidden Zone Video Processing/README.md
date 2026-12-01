# Forbidden Zone Video Processing

This is an isolated, offline video-processing subproject. It does not import
or modify the parent web server or `Counting Unique Objects` project.

## Files

- `process_video.py` — command-line batch processor.
- `tracker.py` — local IoU/centroid tracker copy.
- `models/mobilenet-ssd/` — place the MobileNet-SSD OpenVINO IR files here.
- `output_video.mp4` — default annotated output location.
- `intrusion_events.csv` — default event log location.

## Model setup

Copy these files into `models/mobilenet-ssd/`:

```text
MobileNetSSD_deploy.xml
MobileNetSSD_deploy.bin
```

Alternatively, pass `--model-xml` and `--model-bin` explicitly. The processor
uses OpenCV DNN with the OpenVINO Inference Engine backend and supports
`--target CPU` and `--target MYRIAD`.

## Run

From this directory:

```bash
python3 process_video.py \
  --input input_video.mp4 \
  --output output_video.mp4 \
  --csv intrusion_events.csv \
  --target MYRIAD
```

CPU example:

```bash
python3 process_video.py --input input_video.mp4 --target CPU
```

The default forbidden zone is configured at the top of `process_video.py`:

```python
FORBIDDEN_ZONE = (0.25, 0.25, 0.75, 0.75)
```

Override it from the command line:

```bash
python3 process_video.py --input input_video.mp4 \
  --zone 0.20 0.15 0.80 0.85
```

Coordinates between `0.0` and `1.0` are normalized fractions. Other values are
treated as pixels. Output video dimensions and FPS are copied from the input
video. Each continuous track entry into the forbidden zone produces one CSV
event; leaving and re-entering produces another event.
