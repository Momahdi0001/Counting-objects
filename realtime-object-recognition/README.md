# Laptop webcam object recognition on Raspberry Pi + Movidius NCS v1

This project captures the **laptop webcam in the laptop browser**, sends one
JPEG at a time through an SSH port-forward to the Raspberry Pi, runs
MobileNet-SSD FP16 on the Movidius NCS v1 (`MYRIAD`), and returns an annotated
JPEG to the browser.

## Start it

On the Raspberry Pi:

```bash
cd /home/mahdi/realtime-object-recognition
./run-server.sh
```

On the laptop, create the SSH tunnel in a terminal and leave it open:

```bash
ssh -L 8080:127.0.0.1:8080 mahdi@PI_ADDRESS
```

If the laptop already uses port 8080, use another local port:

```bash
ssh -L 9090:127.0.0.1:8080 mahdi@PI_ADDRESS
```

Then open `http://localhost:8080` (or `http://localhost:9090`) in Chrome,
Edge, or Firefox on the laptop. Click **Start laptop webcam** and permit camera
access. Browsers treat `localhost` as a secure camera context.

The SSH command above requires a normal SSH endpoint (LAN, VPN, Tailscale,
public forwarding, etc.). The web shell at `connect.raspberrypi.com` does not
itself expose the laptop webcam as `/dev/video0` on the Pi and may not provide
arbitrary local port forwarding.

## Options

```bash
./run-server.sh --help
./run-server.sh --port 8081
./run-server.sh --host 0.0.0.0
./run-server.sh --threshold 0.60
```

The default bind address is `127.0.0.1`, so the service is reachable only
through the Pi itself or an SSH tunnel. Binding to `0.0.0.0` exposes it on the
local network; use that only on a trusted network.

## One-image test

```bash
set +u
source /opt/intel/openvino_2020.3/bin/setupvars.sh
set -u
cd /home/mahdi/realtime-object-recognition
python3 test-image.py /path/to/image.jpg --output result.jpg
```

## Recognized classes

MobileNet-SSD is trained on the 20 PASCAL VOC object classes:
aeroplane, bicycle, bird, boat, bottle, bus, car, cat, chair, cow,
diningtable, dog, horse, motorbike, person, pottedplant, sheep, sofa, train,
and tvmonitor.

## Files

- `server.py`: HTTP server, image decoding, NCS inference, and annotations.
- `web/index.html`: laptop webcam capture and live browser display.
- `run-server.sh`: OpenVINO/NCS checks and server launcher.
- `test-image.py`: repeatable single-image test.
- `models/mobilenet-ssd/`: FP16 IR, source model files, and licenses.
- `REPORT.md`: step-by-step implementation and verification report.

## Troubleshooting

- **No camera prompt:** open the page on the laptop at `localhost`, not in a
  browser running on the Pi.
- **No MYRIAD device:** unplug/reinsert the NCS, wait five seconds, and run
  `./run-server.sh` again.
- **Slow first frame:** the NCS graph is initialized on the first inference.
- **High latency:** use a wired LAN or local Wi-Fi SSH connection, keep the
  browser at 640x480, and avoid stacking multiple SSH relays.
- **Port already used:** change only the laptop side of the tunnel, for
  example `-L 9090:127.0.0.1:8080`.
