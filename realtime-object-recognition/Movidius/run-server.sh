#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# A browser on another computer cannot reach a service bound to 127.0.0.1
# on the Pi.  Listen on all interfaces unless the caller supplied --host.
HOST_SET=0
for arg in "$@"; do
    case "$arg" in
        --host|--host=*) HOST_SET=1 ;;
    esac
done

if [[ "${HOST_SET}" -eq 0 ]]; then
    exec "${PROJECT_DIR}/run-server.sh" --target=MYRIAD --host=0.0.0.0 "$@"
else
    exec "${PROJECT_DIR}/run-server.sh" --target=MYRIAD "$@"
fi
