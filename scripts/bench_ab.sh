#!/usr/bin/env bash
# For the kernel optimization: compares two versions of the
# code on the same GPU in the same run (A/B), so that the speedup is not mixed up with
# differences between GPUs or nodes.
#
# Runs scripts/bench_baseline.sh in directory A, then in directory B (two copies of the
# repository, each with its own .venv and build/, e.g. an unmodified copy of the baseline
# commit and the working tree), then prints the speedup of B over A for every kernel and
# precision (best of the runs of each).
#
#   bash scripts/bench_ab.sh <dir A> [<dir B>]     (B: this repository)
set -euo pipefail
cd "$(dirname "$0")/.."
A=$(realpath "$1")
B=$(realpath "${2:-$PWD}")

for d in "$A" "$B"; do
    echo "##### $d"
    (cd "$d" && bash scripts/bench_baseline.sh)
done

logA=$(ls -t "$A"/out/baseline_*.log | head -1)
logB=$(ls -t "$B"/out/baseline_*.log | head -1)
python3 - "$logA" "$logB" <<'EOF'
import re, sys

def best(path):
    """{(precision, kernel): best ms} from a bench_baseline.sh log."""
    out, prec = {}, None
    for line in open(path):
        m = re.match(r"== (fp32|fp64), run", line)
        if m:
            prec = m.group(1)
        m = re.match(r"\s+(naive|tiled|persistent|wavefront)\s+([\d.]+) ms", line)
        if m and prec:
            key = (prec, m.group(1))
            out[key] = min(out.get(key, float("inf")), float(m.group(2)))
    return out

a, b = best(sys.argv[1]), best(sys.argv[2])
print(f"##### A/B (best of runs, ms)\n  A: {sys.argv[1]}\n  B: {sys.argv[2]}")
print(f"  {'precision':9s} {'kernel':10s} {'A ms':>9s} {'B ms':>9s} {'speedup':>8s}")
for key in sorted(a):
    if key in b:
        print(f"  {key[0]:9s} {key[1]:10s} {a[key]:9.1f} {b[key]:9.1f} {a[key] / b[key]:7.2f}x")
EOF
