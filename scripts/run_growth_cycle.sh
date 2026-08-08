#!/usr/bin/env sh
set -eu
ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}" \
python -m fgc_growth.cli --root "$ROOT" cycle \
  --research-queries 3 \
  --max-results 3 \
  --generations 16 \
  --population 14 \
  --max-new-features 2 \
  "$@"
