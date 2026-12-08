#!/usr/bin/env bash
# figure19/run_all.sh — single-entry Figure 19 FID/TB memory-breakdown pipeline.
#
# Measures LZ4 / Deflate / IAA compression of the FID and TB buffers for every
# dataset listed in the config, writes fid_tb_compression.csv, and plots the
# memory breakdown. Uses this server's data under /storage5/jykang5.
#
# Usage:
#   bash figure19/run_all.sh [--datasets sift1m laion hnm sift1b arxiv]
#                            [--numa 0] [--out-dir PATH] [--config FILE]
#                            [--skip-build] [--no-plot] [--fill-missing-from-reference]
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python3}"
CONFIG="$SCRIPT_DIR/configs/experiments.final.json"
OUT_DIR="$SCRIPT_DIR/out/run_$(date -u +%Y%m%dT%H%M%SZ 2>/dev/null || echo manual)"
PASS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config)   CONFIG="$2"; shift 2 ;;
    --out-dir)  OUT_DIR="$2"; shift 2 ;;
    --datasets) shift; DS=(); while [[ $# -gt 0 && "$1" != --* ]]; do DS+=("$1"); shift; done; PASS+=(--datasets "${DS[@]}") ;;
    --numa)     PASS+=(--numa "$2"); shift 2 ;;
    --skip-build) PASS+=(--skip-build); shift ;;
    --no-plot)  PASS+=(--no-plot); shift ;;
    --fill-missing-from-reference) PASS+=(--fill-missing-from-reference); shift ;;
    -h|--help) grep '^#' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

echo "=== [figure19] config=$CONFIG out=$OUT_DIR ==="
"$PYTHON" "$SCRIPT_DIR/run_experiments.py" --config "$CONFIG" --out-dir "$OUT_DIR" "${PASS[@]}"
echo "=== [figure19] done. CSV: $OUT_DIR/fid_tb_compression.csv  Figure: $OUT_DIR/figure/memory_breakdown.{png,pdf} ==="
