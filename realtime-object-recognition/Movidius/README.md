# Movidius NCS v1 runtime

This directory runs the shared MobileNet-SSD application on an Intel Movidius
Neural Compute Stick v1. Start it with:

```bash
./run-server.sh
```

The launcher selects the OpenVINO `MYRIAD` target and validates that an NCS is
visible before starting the service.

By default it listens on all network interfaces so a browser on another
computer can connect. Find the Pi address with `hostname -I`, then open:

```text
http://PI_ADDRESS:8080/
```

If the browser is running directly on the Pi, `http://127.0.0.1:8080/` also
works. To restrict access to the Pi only, run:

```bash
./run-server.sh --host=127.0.0.1
```
