#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
BACKEND="${FGC_SANDBOX_BACKEND:-gvisor}"
exec fgc-growth --root "$PWD" advanced-cycle --backend "$BACKEND" "$@"
