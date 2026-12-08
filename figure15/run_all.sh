#!/usr/bin/env bash
# figure15/run_all.sh — single-entry Figure 15 QPS-vs-recall pipeline for THIS server.
#
# Runs the five methods — hnswlib, overlay-only, overlay-sw, ups-immediate, ups —
# for each dataset, writes the measured CSVs under the run directory, and plots
# qps_recall_5methods.{pdf,png,svg}. Uses the /storage5 config
# (configs/experiments.storage5.json). All five datasets run by default, including
# SIFT1B, which uses mmap / resident harnesses internally (never loads the 500 GB
# graph into RAM) and is the long-running one; use --datasets to run a subset.
# SIFT1B: before each condition (1%, 10%) one untimed warmup pass (overlay-only at
# the largest ef over all queries) pulls the graph pages the queries traverse into
# the page cache; the five methods of that condition then run back to back on it.
# --no-warmup skips it. hnswlib reads the precomputed exact top-k
# (groundtruth_gen/sift1b) for recall instead of brute-force scanning 1B vectors.
# As a host-safety net, when SIFT1B is selected the whole run is confined to a
# systemd user scope with MemoryMax=$MEM_LIMIT (default 400G, no swap): page
# cache is charged and reclaimed inside the scope (400G keeps the traversed part
# of the 500 GB graph resident), and an overrun OOM-kills only the measurement,
# never the host. --mem-limit none disables it.
# systemd-oomd on this host kills any cgroup under user@<uid>.service whose memory
# pressure stays above 50% for 20 s, and SIFT1B page faults on the mmap'd graph
# trip it (the scope was killed at ~44G). So for a SIFT1B run the script asks for
# sudo once, stops systemd-oomd (service, and socket if present) for the run, and starts it again on exit (also on
# failure or Ctrl-C). --keep-oomd leaves it running (no sudo).
#
# Prereqs already satisfied on this host: Intel IPP (overlay-sw) and an 8-engine
# IAA user queue on NUMA 0 (ups / ups-immediate). Build once with figure15/build.py.
#
# Usage:
#   bash figure15/run_all.sh [--datasets sift1m laion hnm arxiv sift1b]
#                            [--ef 16 32 64 ...] [--queries N] [--repeats N]
#                            [--cpu 8] [--numa 0] [--out-dir PATH]
#                            [--skip-build] [--no-plot] [--no-warmup] [--mem-limit 400G|none]
#                            [--keep-oomd]
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python3}"
CONFIG="$SCRIPT_DIR/configs/experiments.storage5.json"
METHODS=(hnswlib overlay-only overlay-sw ups-immediate ups)
DATASETS=(sift1m laion hnm arxiv sift1b)
OUT_DIR="$SCRIPT_DIR/out/run_$(date -u +%Y%m%dT%H%M%SZ 2>/dev/null || echo manual)"
EXTRA=()
MEM_LIMIT="${MEM_LIMIT:-400G}"
KEEP_OOMD=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --datasets) shift; DATASETS=(); while [[ $# -gt 0 && "$1" != --* ]]; do DATASETS+=("$1"); shift; done ;;
    --ef)       shift; EF=(); while [[ $# -gt 0 && "$1" != --* ]]; do EF+=("$1"); shift; done; EXTRA+=(--ef "${EF[@]}") ;;
    --queries)  EXTRA+=(--queries "$2"); shift 2 ;;
    --repeats)  EXTRA+=(--repeats "$2"); shift 2 ;;
    --cpu)      EXTRA+=(--cpu "$2"); shift 2 ;;
    --numa)     EXTRA+=(--numa "$2"); shift 2 ;;
    --out-dir)  OUT_DIR="$2"; shift 2 ;;
    --config)   CONFIG="$2"; shift 2 ;;
    --skip-build) EXTRA+=(--skip-build); shift ;;
    --no-plot)  EXTRA+=(--no-plot); shift ;;
    --no-warmup) EXTRA+=(--no-warmup); shift ;;
    --keep-oomd) KEEP_OOMD=1; shift ;;
    --mem-limit) MEM_LIMIT="$2"; shift 2 ;;
    -h|--help) grep '^#' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

echo "=== [figure15] datasets=${DATASETS[*]} methods=${METHODS[*]} out=$OUT_DIR ==="
cap=()
# Only the oomd units this host has (some ship no systemd-oomd.socket).
OOMD_UNITS=()
for u in systemd-oomd.socket systemd-oomd.service; do
  systemctl list-unit-files --no-legend "$u" 2>/dev/null | grep -q "^$u" && OOMD_UNITS+=("$u")
done
if [[ " ${DATASETS[*]} " == *" sift1b "* && $KEEP_OOMD == 0 ]] && systemctl is-active -q systemd-oomd.service; then
  echo "=== [figure15] sift1b selected: stopping systemd-oomd for this run (sudo; --keep-oomd to skip) ==="
  sudo -v || { echo "ERROR: sudo unavailable; rerun with --keep-oomd" >&2; exit 1; }
  ( while kill -0 "$$" 2>/dev/null; do sudo -n true 2>/dev/null; sleep 60; done ) &
  restore_oomd() {
    sudo -n systemctl start "${OOMD_UNITS[@]}" && echo "=== [figure15] systemd-oomd restarted ===" \
      || echo "WARNING: could not restart systemd-oomd; run: sudo systemctl start ${OOMD_UNITS[*]}" >&2
  }
  trap restore_oomd EXIT
  trap 'exit 130' INT TERM
  sudo systemctl stop "${OOMD_UNITS[@]}"
fi
if [[ " ${DATASETS[*]} " == *" sift1b "* && "$MEM_LIMIT" != none ]]; then
  if command -v systemd-run >/dev/null && systemd-run --user --scope -q -p MemoryMax=1G true 2>/dev/null; then
    cap=(systemd-run --user --scope -q -p "MemoryMax=$MEM_LIMIT" -p MemorySwapMax=0)
    echo "=== [figure15] sift1b selected: running under MemoryMax=$MEM_LIMIT ==="
  else
    echo "WARNING: systemd-run --user unavailable; running WITHOUT a memory cap" >&2
  fi
fi
"${cap[@]}" "$PYTHON" "$SCRIPT_DIR/run_experiments.py" \
  --config "$CONFIG" --out-dir "$OUT_DIR" \
  --datasets "${DATASETS[@]}" --methods "${METHODS[@]}" "${EXTRA[@]}"
echo "=== [figure15] done. CSVs under $OUT_DIR, figure: $OUT_DIR/qps_recall_5methods.{pdf,png} ==="
