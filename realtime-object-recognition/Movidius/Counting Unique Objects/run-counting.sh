#!/usr/bin/env bash
# Launch the object counting server for Movidius NCS v1.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"

# Source OpenVINO environment if available
if [ -f /opt/intel/openvino/bin/setupvars.sh ]; then
  source /opt/intel/openvino/bin/setupvars.sh >/dev/null 2>&1 || true
fi

# Default ROI: centered rectangle using normalized frame coordinates
ROI_X_MIN="${ROI_X_MIN:-0.2}"
ROI_Y_MIN="${ROI_Y_MIN:-0.2}"
ROI_X_MAX="${ROI_X_MAX:-0.8}"
ROI_Y_MAX="${ROI_Y_MAX:-0.8}"

cd "$PROJECT_DIR"
exec python3 "$SCRIPT_DIR/counting_server.py" \
  --host "${HOST:-0.0.0.0}" \
  --port "${PORT:-8082}" \
  --roi-x-min "$ROI_X_MIN" \
  --roi-y-min "$ROI_Y_MIN" \
  --roi-x-max "$ROI_X_MAX" \
  --roi-y-max "$ROI_Y_MAX" \
  "$@"
