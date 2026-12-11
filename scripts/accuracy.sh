#!/usr/bin/env bash
# The accuracy of the tracer against the FP64 reference, and what it costs (scripts/accuracy.py).
#
#   bash scripts/accuracy.sh                       # all (about 8 min on a V100)
#   bash scripts/accuracy.sh --scenes film2600 --candidates "fp64 default,fp64 stops"
# CSV: out/accuracy/accuracy_<host>_<time>.csv
set -euo pipefail
cd "$(dirname "$0")/.."
uv run --frozen --extra gpu python scripts/accuracy.py --out out/accuracy "$@"
