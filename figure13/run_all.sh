#!/usr/bin/env bash
# figure13/run_all.sh — single-entry Figure 13 roofline pipeline for THIS server.
#
# Runs, for each "dataset" (vector dimension 128/512/2048) the distance sweep,
# then the shared IAA/LZ4 decompression sweep, writes CSVs under out/, and plots.
#
# Data on this server lives under /storage5/jykang5. Figure 13's distance
# benchmark only needs vectors of the right dimension (its measured value is a
# content-independent distance latency), so the query files double as base
# vectors: sift1m_query=128D, laion_query=512D, hnm_query=2048D.
#
# Distance is measured with scalar code (l2_sq in profile.cpp is built without
# auto-vectorization), like the original Figure 13 numbers. Scalar distance here
# is ~1.36x slower than the reference, so the decompression chunk per dimension
# is 40 KB (reference: 32 KB): a 4K-128K sweep on this host showed 40 KB best
# matches the reference curves' positions relative to the distance curve for
# 128D, 512D and 2048D alike.
#
# By default the IAA engine sweep runs over 1,2,4,8 engines/device. Reconfiguring
# the device needs sudo: the password is asked once at the start and kept alive
# for the run. Each count is set with configure_iaa.sh (which detaches the other
# engines) and /dev/iax is given back to this user; the sweep ends at 8 engines,
# the configuration figures 15/16/19 expect.
# --no-full-sweep (or --engines N) skips sudo and measures only the engine count
# currently configured (N, default 8).
#
# Usage:
#   bash figure13/run_all.sh [--chunk-size N] [--chunk-128 N] [--chunk-512 N]
#                            [--chunk-2048 N] [--no-full-sweep | --engines N]
#                            [--warmup 10] [--iters 50] [--dist-iters 200]
#                            [--cpu-core 8] [--numa-node 0] [--out-dir PATH] [--skip-plot]
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
BIN="$SCRIPT_DIR/profile"
PLOT_PY="$SCRIPT_DIR/plot_figure.py"
PYTHON="${PYTHON:-python3}"

DATA_DIR=/storage5/jykang5
BASE_128="$DATA_DIR/query/sift1m_query.fvecs"   # 128D
BASE_512="$DATA_DIR/query/laion_query.fvecs"    # 512D
BASE_2048="$DATA_DIR/query/hnm_query.fvecs"     # 2048D

CHUNK_128=40960
CHUNK_512=40960
CHUNK_2048=40960
ENGINES=8
FULL_SWEEP=1
WARMUP=10
ITERS=50
DIST_ITERS=200   # distance medians are noisy at 50 iterations
POOL_SIZE=128
CPU_CORE=8
NUMA_NODE=0
OUT_DIR="$SCRIPT_DIR/out"
SKIP_PLOT=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --chunk-size) CHUNK_128="$2"; CHUNK_512="$2"; CHUNK_2048="$2"; shift 2 ;;
    --chunk-128)  CHUNK_128="$2";  shift 2 ;;
    --chunk-512)  CHUNK_512="$2";  shift 2 ;;
    --chunk-2048) CHUNK_2048="$2"; shift 2 ;;
    --dist-iters) DIST_ITERS="$2"; shift 2 ;;
    --engines)    ENGINES="$2"; FULL_SWEEP=0; shift 2 ;;
    --full-sweep) FULL_SWEEP=1;    shift   ;;   # default; kept for compatibility
    --no-full-sweep) FULL_SWEEP=0; shift   ;;
    --warmup)     WARMUP="$2";     shift 2 ;;
    --iters)      ITERS="$2";      shift 2 ;;
    --pool-size)  POOL_SIZE="$2";  shift 2 ;;
    --cpu-core)   CPU_CORE="$2";   shift 2 ;;
    --numa-node)  NUMA_NODE="$2";  shift 2 ;;
    --out-dir)    OUT_DIR="$2";    shift 2 ;;
    --skip-plot)  SKIP_PLOT=1;     shift   ;;
    -h|--help) grep '^#' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

# Ask for sudo up front (not after the distance sweep) and keep it alive.
if [[ "$FULL_SWEEP" -eq 1 ]]; then
  echo "=== [figure13] IAA 1/2/4/8-engine sweep needs sudo (use --no-full-sweep to skip) ==="
  sudo -v || { echo "ERROR: sudo unavailable; rerun with --no-full-sweep" >&2; exit 1; }
  ( while kill -0 "$$" 2>/dev/null; do sudo -n true 2>/dev/null; sleep 60; done ) &
  SUDO_KEEPALIVE=$!
  trap 'kill "$SUDO_KEEPALIVE" 2>/dev/null || true' EXIT
fi

# Always (re)build so the binary has the scalar distance kernel; no-op when up to date.
echo "=== [figure13] building profiler ==="
make -C "$SCRIPT_DIR" -s || { echo "ERROR: figure13 build failed" >&2; exit 1; }
[[ -x "$BIN" ]] || { echo "ERROR: $BIN missing after build" >&2; exit 1; }
mkdir -p "$OUT_DIR"
OUT_DIR="$(cd -- "$OUT_DIR" && pwd)"
DIST_CSV="$OUT_DIR/results_dist.csv"
DECOMP_CSV="$OUT_DIR/decomp_latency.csv"
pin=(--cpu-core "$CPU_CORE" --numa-node "$NUMA_NODE")
CHUNKS="$(printf '%s\n' "$CHUNK_128" "$CHUNK_512" "$CHUNK_2048" | sort -nu | paste -sd,)"

# ── Distance sweep: one "dataset" per dimension ──────────────────────────────
echo "=== [figure13] distance sweep (128/512/2048) ==="
dims=(128 512 2048); files=("$BASE_128" "$BASE_512" "$BASE_2048")
append=()
for i in "${!dims[@]}"; do
  f="${files[$i]}"
  [[ -f "$f" ]] || { echo "  dim ${dims[$i]}: SKIP (missing $f)"; continue; }
  echo "  dim ${dims[$i]} <- $f"
  "$BIN" distance --dim "${dims[$i]}" --base-file "$f" \
    --out-csv "$DIST_CSV" "${append[@]}" --warmup "$WARMUP" --iters "$DIST_ITERS" "${pin[@]}"
  append=(--append)
done

# ── Decompression sweep (IAA + LZ4), shared across dimensions ────────────────
echo "=== [figure13] decompression sweep (chunks=$CHUNKS) ==="
if [[ "$FULL_SWEEP" -eq 1 ]]; then
  ENG_LIST=(1 2 4 8); PLOT_ENGINES="1,2,4,8"
else
  ENG_LIST=("$ENGINES"); PLOT_ENGINES="$ENGINES"
fi
append=()
for e in "${ENG_LIST[@]}"; do
  if [[ "$FULL_SWEEP" -eq 1 ]]; then
    echo "  reconfiguring IAA to $e engine(s)/device (sudo)..."
    sudo bash "$SCRIPT_DIR/configure_iaa.sh" --engines "$e" --numa-node "$NUMA_NODE"
    sudo chown -R "$(id -un)" /dev/iax   # re-created root-owned on each reconfiguration
  fi
  bash "$SCRIPT_DIR/configure_iaa.sh" --engines "$e" --numa-node "$NUMA_NODE" --check
  echo "  measuring decomp at $e engine(s)..."
  "$BIN" decomp --engine-count "$e" --chunk-sizes "$CHUNKS" --pool-size "$POOL_SIZE" \
    --out-csv "$DECOMP_CSV" "${append[@]}" --warmup "$WARMUP" --iters "$ITERS" "${pin[@]}"
  append=(--append)
done

# ── Plot ─────────────────────────────────────────────────────────────────────
if [[ "$SKIP_PLOT" -eq 1 ]]; then
  echo "Skipping plot (--skip-plot)"
else
  echo "=== [figure13] plotting ==="
  "$PYTHON" "$PLOT_PY" --data-dir "$OUT_DIR" --out-dir "$OUT_DIR" \
    --engines "$PLOT_ENGINES" --chunk-128 "$CHUNK_128" --chunk-512 "$CHUNK_512" --chunk-2048 "$CHUNK_2048"
  echo "Figure: $OUT_DIR/roofline_single_expansion.{pdf,png}"
fi
echo "=== [figure13] done. CSVs: $DIST_CSV , $DECOMP_CSV ==="
