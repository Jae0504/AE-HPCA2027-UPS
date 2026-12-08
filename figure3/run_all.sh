#!/usr/bin/env bash
# figure3/run_all.sh — single-entry Figure 3 decompression/traversal pipeline.
#
# For each dataset it runs the section-3 profiler at that dataset's decompression
# block size (DS_BLOCK_SIZE below), records the per-node results in a CSV, writes
# <dataset>_profile.log, and plots. The block size changes per-node LZ4/Deflate
# decompression latency; the per-dataset sizes were chosen from a 4K-64K sweep on
# this host as the ones whose decompression/baseline ratios best match the
# original Figure 3 logs:
#   sift1m 64KB, laion 32KB, hnm 16KB, arxiv 32KB; sift1b uses 64KB.
# --sweep additionally measures every size in --block-sizes (plot still uses
# DS_BLOCK_SIZE); --plot-block-size N forces one size for every dataset.
#
# Data lives under /storage5/jykang5. SIFT1B's graph is ~500 GB, so it is loaded
# with --mmap (read-only, page-cache backed, "lean": no label map / per-node
# mutexes / full-file scan, so RSS stays ~15 GB). As a host-safety net, mmap
# datasets run inside a systemd user scope with MemoryMax=$MMAP_MEM_LIMIT
# (default 160G; page cache is charged and reclaimed inside the scope, and an
# overrun OOM-kills only the profiler, never the whole machine). mmap datasets
# also run every query once untimed first (--warmup) so the measured pass sees an
# in-memory graph, like the original in-RAM SIFT1B measurement.
# Distance calculation is scalar (Makefile: -DNO_MANUAL_VECTORIZATION
# -fno-tree-vectorize), matching the original COMPASS build.
#
# Usage:
#   bash figure3/run_all.sh [--datasets sift1m laion hnm arxiv sift1b]
#                           [--sweep] [--block-sizes "4096 8192 16384 32768 65536"]
#                           [--plot-block-size N] [--k 10] [--num-queries 100]
#                           [--synthetic] [--out-dir PATH] [--skip-plot]
#                           [--mem-limit 160G | --mem-limit none]
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
BIN="$SCRIPT_DIR/profile_section3_decompression"
PLOT_PY="$SCRIPT_DIR/plot_fig.py"
PYTHON="${PYTHON:-python3}"
DATA=/storage5/jykang5

declare -A GRAPHS=(
  [sift1m]="$DATA/graphs/sift_m128_efc200.bin"
  [sift1b]="$DATA/graphs/sift1b_m44_efc200.bin"
  [laion]="$DATA/graphs/laion_m128_efc200.bin"
  [hnm]="$DATA/graphs/hnm_m128_efc200.bin"
  [arxiv]="$DATA/graphs/arxive_m128_efc200.bin"
)
declare -A QUERIES=(
  [sift1m]="$DATA/query/sift1m_query.fvecs"
  [sift1b]="$DATA/query/sift1b_query.bvecs"
  [laion]="$DATA/query/laion_query.fvecs"
  [hnm]="$DATA/query/hnm_query.fvecs"
  [arxiv]="$DATA/query/arxiv_query.fvecs"
)
# Datasets that must be memory-mapped (graph too large to load into RAM).
declare -A MMAP=( [sift1b]=1 )

DATASETS=(sift1m laion hnm arxiv sift1b)   # sift1b is mmap-loaded (~500 GB graph)
# Per-dataset decompression block size (bytes) used for the figure.
# Metadata size (nodes) to synthesize per dataset; unset = the graph's node count.
# SIFT1B uses SIFT1M's size (1M nodes -> 1 MB, 16 blocks at 64KB) so its
# per-node decompression is comparable with SIFT1M's.
declare -A META_ELEMENTS=( [sift1b]=1000000 )
declare -A DS_BLOCK_SIZE=( [sift1m]=65536 [laion]=32768 [hnm]=16384 [arxiv]=32768 [sift1b]=65536 )
DEFAULT_BLOCK_SIZE=65536
BLOCK_SIZES=(4096 8192 16384 32768 65536)
SWEEP=0
PLOT_BLOCK_SIZE=""   # empty = use DS_BLOCK_SIZE
K=10
NUM_QUERIES=100
SYNTHETIC=0
OUT_DIR="$SCRIPT_DIR/out"
SKIP_PLOT=0
MMAP_MEM_LIMIT="${MMAP_MEM_LIMIT:-160G}"   # cgroup cap for --mmap datasets; "none" disables

while [[ $# -gt 0 ]]; do
  case "$1" in
    --datasets) shift; DATASETS=(); while [[ $# -gt 0 && "$1" != --* ]]; do DATASETS+=("$1"); shift; done ;;
    --sweep) SWEEP=1; shift ;;
    --block-sizes) shift; read -r -a BLOCK_SIZES <<< "$1"; shift ;;
    --plot-block-size) PLOT_BLOCK_SIZE="$2"; shift 2 ;;
    --k) K="$2"; shift 2 ;;
    --num-queries) NUM_QUERIES="$2"; shift 2 ;;
    --synthetic) SYNTHETIC=1; shift ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --skip-plot) SKIP_PLOT=1; shift ;;
    --mem-limit) MMAP_MEM_LIMIT="$2"; shift 2 ;;
    -h|--help) grep '^#' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

# Always (re)build first so the binary matches the Makefile's measurement flags
# (scalar distance). make is a no-op when nothing changed.
echo "=== [figure3] building profiler ==="
make -C "$SCRIPT_DIR" -s || { echo "ERROR: figure3 build failed" >&2; exit 1; }
[[ -x "$BIN" ]] || { echo "ERROR: $BIN missing after build" >&2; exit 1; }
mkdir -p "$OUT_DIR"; OUT_DIR="$(cd -- "$OUT_DIR" && pwd)"
SWEEP_CSV="$OUT_DIR/block_size_sweep.csv"
echo "dataset,block_size,common_lz4_ns_per_node,common_deflate_ns_per_node,graph_traversal_ns_per_node,distance_calculation_ns_per_node,candidate_update_ns_per_node" > "$SWEEP_CSV"

extract() { # $1=log $2=field  -> prints the numeric ns value
  grep -oE "^\s*\([0-9a-z]+\)\s+$2:\s*[0-9]+" "$1" 2>/dev/null | grep -oE '[0-9]+$' | head -1
}

synth=(); [[ "$SYNTHETIC" -eq 1 ]] && synth=(--synthetic)

# Wrapper that confines a command to a memory-capped cgroup (no sudo needed).
mem_cap=()
if [[ "$MMAP_MEM_LIMIT" != none ]]; then
  if command -v systemd-run >/dev/null && systemd-run --user --scope -q -p MemoryMax=1G true 2>/dev/null; then
    mem_cap=(systemd-run --user --scope -q -p "MemoryMax=$MMAP_MEM_LIMIT" -p MemorySwapMax=0)
  else
    echo "WARNING: systemd-run --user unavailable; mmap datasets run WITHOUT a memory cap" >&2
  fi
fi

for ds in "${DATASETS[@]}"; do
  g="${GRAPHS[$ds]:-}"; q="${QUERIES[$ds]:-}"
  [[ -f "$g" ]] || { echo "[$ds] SKIP (graph missing: $g)"; continue; }
  [[ -f "$q" ]] || { echo "[$ds] SKIP (query missing: $q)"; continue; }
  # mmap'd graphs also get an untimed --warmup pass so the measured pass reads an
  # in-memory graph (page faults to NVMe would otherwise be billed to distance calc).
  meta=(); [[ -n "${META_ELEMENTS[$ds]:-}" ]] && meta=(--metadata-elements "${META_ELEMENTS[$ds]}")
  mmap=(); cap=(); [[ "${MMAP[$ds]:-0}" == 1 ]] && { mmap=(--mmap --warmup); cap=("${mem_cap[@]}"); }
  ds_bs="${PLOT_BLOCK_SIZE:-${DS_BLOCK_SIZE[$ds]:-$DEFAULT_BLOCK_SIZE}}"
  if [[ "$SWEEP" -eq 1 ]]; then run_sizes=("${BLOCK_SIZES[@]}"); [[ " ${run_sizes[*]} " == *" $ds_bs "* ]] || run_sizes+=("$ds_bs")
  else run_sizes=("$ds_bs"); fi
  echo "=== [figure3] $ds (mmap=${MMAP[$ds]:-0}, block_size=$ds_bs, runs: ${run_sizes[*]}) ==="
  rm -f "$OUT_DIR/${ds}_profile.log"
  for bs in "${run_sizes[@]}"; do
    log="$OUT_DIR/.sweep_${ds}_${bs}.log"
    echo "  block_size=$bs ..."
    "${cap[@]}" "$BIN" "$g" "$q" "$K" "$NUM_QUERIES" --block-size "$bs" "${synth[@]}" "${meta[@]}" "${mmap[@]}" --log-out "$log"
    printf '%s,%s,%s,%s,%s,%s,%s\n' "$ds" "$bs" \
      "$(extract "$log" common_lz4_ns_per_node)" \
      "$(extract "$log" common_deflate_ns_per_node)" \
      "$(extract "$log" graph_traversal_ns_per_node)" \
      "$(extract "$log" distance_calculation_ns_per_node)" \
      "$(extract "$log" candidate_update_ns_per_node)" >> "$SWEEP_CSV"
    # Keep the chosen block size's log as the plot input for this dataset.
    if [[ "$bs" == "$ds_bs" ]]; then cp -f "$log" "$OUT_DIR/${ds}_profile.log"; fi
  done
done
rm -f "$OUT_DIR"/.sweep_*.log

echo "=== [figure3] sweep CSV: $SWEEP_CSV ==="
cat "$SWEEP_CSV"

if [[ "$SKIP_PLOT" -eq 1 ]]; then
  echo "Skipping plot (--skip-plot)"
else
  echo "=== [figure3] plotting ==="
  # The plot expects a log for every dataset (SIFT1M/SIFT1B/LAION/H&M/arXiv) in OUT_DIR.
  "$PYTHON" "$PLOT_PY" --input-dir "$OUT_DIR" --output "$OUT_DIR/graph_traversal_decompression_bars_v3.png"
  echo "Figure: $OUT_DIR/graph_traversal_decompression_bars_v3.png"
fi
