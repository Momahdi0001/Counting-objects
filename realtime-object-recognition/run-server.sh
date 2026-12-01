#!/usr/bin/env bash
set -euo pipefail

readonly PROJECT_DIR="/home/mahdi/realtime-object-recognition"
readonly OPENVINO_SETUP="/opt/intel/openvino_2020.3/bin/setupvars.sh"
readonly QUERY_DEVICE="/home/mahdi/inference_engine_cpp_samples_build/armv7l/Release/hello_query_device"
readonly RUN_ARGS=("$@")

fail() {
    printf 'ERROR: %s\n' "$*" >&2
    exit 1
}

# Determine target from command-line arguments (default: CPU)
TARGET="CPU"
PORT="8080"
for arg in "$@"; do
    case "$arg" in
        --target)  ;;  # next arg is the value
        --target=*) TARGET="${arg#*=}" ;;
        MYRIAD|CPU) TARGET="$arg" ;;  # in case the value follows --target as next arg
        --port=*) PORT="${arg#*=}" ;;
    esac
done
# Handle --target VALUE pattern
prev=""
for arg in "$@"; do
    if [[ "$prev" == "--target" ]]; then
        TARGET="$arg"
    fi
    if [[ "$prev" == "--port" ]]; then
        PORT="$arg"
    fi
    prev="$arg"
done

[[ -r "${OPENVINO_SETUP}" ]] || fail "OpenVINO setup script is missing."
[[ -r "${PROJECT_DIR}/models/mobilenet-ssd/MobileNetSSD_deploy.xml" ]] || fail "Model XML is missing."
[[ -r "${PROJECT_DIR}/models/mobilenet-ssd/MobileNetSSD_deploy.bin" ]] || fail "Model BIN is missing."

# OpenVINO 2020.3's vendor setup script reads optional unset variables.
set +u
# shellcheck disable=SC1090
source "${OPENVINO_SETUP}" >/dev/null
set -u

if [[ "${TARGET}" == "MYRIAD" ]]; then
    [[ -x "${QUERY_DEVICE}" ]] || fail "hello_query_device is missing."

    if ! lsusb | grep -qi '03e7:'; then
        fail "No Intel Movidius USB device is visible. Insert the NCS and retry."
    fi

    query_output="$("${QUERY_DEVICE}" 2>&1)"
    if ! grep -q 'Device: MYRIAD' <<<"${query_output}"; then
        printf '%s\n' "${query_output}" >&2
        fail "OpenVINO does not expose the NCS as a MYRIAD device."
    fi
fi

if [[ "${TARGET}" == "CPU" ]]; then
    CPU_PLUGIN_DIR="${INTEL_OPENVINO_DIR:-/opt/intel/openvino_2020.3}/deployment_tools/inference_engine/lib/armv7l"
    if [[ ! -r "${CPU_PLUGIN_DIR}/libMKLDNNPlugin.so" ]]; then
        fail "OpenVINO CPU plugin is missing (${CPU_PLUGIN_DIR}/libMKLDNNPlugin.so). Reinstall the Raspberry Pi OpenVINO runtime with CPU support; the installed runtime currently contains MYRIAD only."
    fi
fi

cd "${PROJECT_DIR}"

printf '\n'
printf 'Starting the server.  On the laptop side, use this SSH command to\n'
printf 'create a tunnel with keepalive so the connection does not drop:\n'
printf '\n'
printf '  ssh -o ServerAliveInterval=30 -L %s:127.0.0.1:%s mahdi@PI_ADDRESS\n' "${PORT}" "${PORT}"
printf '\n'
printf 'Then open http://localhost:%s in a browser.\n' "${PORT}"
printf '\n'
exec python3 server.py "${RUN_ARGS[@]}"
