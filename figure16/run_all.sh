#!/usr/bin/env bash
# figure16/run_all.sh — single-entry Figure 16 query-time-decomposition pipeline.
#
# For each dataset it runs the instrumented + control search processes, writes
# measurements.csv / summary.csv under the run directory, and plots the stacked
# query-time decomposition. Uses the /storage5 config
# (configs/experiments.storage5.json).
#
# The figure needs all 10 conditions, so all five datasets, SIFT1B included, are
# measured by default; with --datasets a subset is measured and not plotted.
# SIFT1B (mmap'd 500 GB graph, resident harness) is the long-running one:
#   * every SIFT1B process first runs one untimed pass over the same queries
#     (warmup_passes in the config): the first pass of a process is page-fault
#     bound, ~100x slower than the following ones;
#   * the run is confined to a systemd user scope with MemoryMax=$MEM_LIMIT
#     (default 400G, no swap) so an overrun kills only the measurement;
#   * systemd-oomd on this host kills such a scope under SIFT1B's page-fault
#     pressure, so the script asks for sudo once, stops systemd-oomd for the run
#     and starts it again on exit (--keep-oomd leaves it running, no sudo).
#     Without a terminal, set SUDO_ASKPASS to an askpass helper (sudo -A).
#
# Prereqs: 8-engine IAA user queue on NUMA 0; build once with figure16/build.py.
#
# Usage:
#   bash figure16/run_all.sh [--datasets sift1m laion hnm arxiv sift1b]
#                            [--repeats N] [--cpu 8] [--numa 0]
#                            [--out-dir PATH] [--skip-build] [--no-plot]
#                            [--mem-limit 400G|none] [--keep-oomd]
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python3}"
CONFIG="$SCRIPT_DIR/configs/experiments.storage5.json"
DATASETS=(sift1m laion hnm arxiv sift1b)
OUT_DIR="$SCRIPT_DIR/out/run_$(date -u +%Y%m%dT%H%M%SZ 2>/dev/null || echo manual)"
EXTRA=()
MEM_LIMIT="${MEM_LIMIT:-400G}"
KEEP_OOMD=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --datasets) shift; DATASETS=(); while [[ $# -gt 0 && "$1" != --* ]]; do DATASETS+=("$1"); shift; done ;;
    --repeats)  EXTRA+=(--repeats "$2"); shift 2 ;;
    --cpu)      EXTRA+=(--cpu "$2"); shift 2 ;;
    --numa)     EXTRA+=(--numa "$2"); shift 2 ;;
    --out-dir)  OUT_DIR="$2"; shift 2 ;;
    --config)   CONFIG="$2"; shift 2 ;;
    --skip-build) EXTRA+=(--skip-build); shift ;;
    --no-plot)  EXTRA+=(--no-plot); shift ;;
    --mem-limit) MEM_LIMIT="$2"; shift 2 ;;
    --keep-oomd) KEEP_OOMD=1; shift ;;
    -h|--help) grep '^#' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

echo "=== [figure16] datasets=${DATASETS[*]} out=$OUT_DIR ==="
cap=()
if [[ " ${DATASETS[*]} " == *" sift1b "* ]]; then
  OOMD_UNITS=()
  for u in systemd-oomd.socket systemd-oomd.service; do
    systemctl list-unit-files --no-legend "$u" 2>/dev/null | grep -q "^$u" && OOMD_UNITS+=("$u")
  done
  if [[ $KEEP_OOMD == 0 ]] && systemctl is-active -q systemd-oomd.service; then
    echo "=== [figure16] sift1b selected: stopping systemd-oomd for this run (sudo; --keep-oomd to skip) ==="
    SUDO=(sudo); [[ -n "${SUDO_ASKPASS:-}" ]] && SUDO=(sudo -A)
    "${SUDO[@]}" -v || { echo "ERROR: sudo unavailable; rerun with --keep-oomd" >&2; exit 1; }
    ( while kill -0 "$$" 2>/dev/null; do sudo -n true 2>/dev/null; sleep 60; done ) &
    restore_oomd() {
      "${SUDO[@]}" systemctl start "${OOMD_UNITS[@]}" && echo "=== [figure16] systemd-oomd restarted ===" \
        || echo "WARNING: could not restart systemd-oomd; run: sudo systemctl start ${OOMD_UNITS[*]}" >&2
    }
    trap restore_oomd EXIT
    trap 'exit 130' INT TERM
    "${SUDO[@]}" systemctl stop "${OOMD_UNITS[@]}"
  fi
  if [[ "$MEM_LIMIT" != none ]]; then
    if command -v systemd-run >/dev/null && systemd-run --user --scope -q -p MemoryMax=1G true 2>/dev/null; then
      cap=(systemd-run --user --scope -q -p "MemoryMax=$MEM_LIMIT" -p MemorySwapMax=0)
      echo "=== [figure16] sift1b selected: running under MemoryMax=$MEM_LIMIT ==="
    else
      echo "WARNING: systemd-run --user unavailable; running WITHOUT a memory cap" >&2
    fi
  fi
fi
"${cap[@]}" "$PYTHON" "$SCRIPT_DIR/run_experiments.py" \
  --config "$CONFIG" --out-dir "$OUT_DIR" --datasets "${DATASETS[@]}" "${EXTRA[@]}"
echo "=== [figure16] done. CSVs under $OUT_DIR, figure: $OUT_DIR/figure/*.{png,pdf} ==="
