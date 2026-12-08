#!/usr/bin/env bash
# table5/run_all.sh — Table 5: energy per query (J), Overlay-Only / Overlay-SW / UPS.
#
# Energy is the CPU package RAPL counter read right before and right after each native search call
# (cache reset, async drain, GT/recall and output excluded), summed over the queries of a run and
# divided by their number; the table shows the mean of 3 runs. DRAM is not added and idle power is
# not subtracted. The searches are figure15's harnesses built with -DENERGY_PROBE into
# figure15/build_energy/ (figure15's own binaries are unchanged), on CPU 8 / NUMA 0, one thread.
#
# Conditions (configs/table5.json, overriding figure15's experiments.storage5.json) follow the
# original energy runs: one efSearch per condition (SIFT1M 112/1000, LAION 96/256, H&M 9/36,
# SIFT1B 1920/16000, arXiv EPTCS 340 / null 160), 100 queries (arXiv 10), SIFT1M UPS TB block
# 16 KiB, SIFT1B 10% FID/TB blocks 1.5 MiB. SIFT1B uses figure15's untimed page-cache warmup.
# Every condition and method runs one extra pass first that is dropped (warmup_repeats in the
# config); on SIFT1B the first pass of a process is page-fault bound, ~100x slower than the rest.
#
# sudo is asked for once: the RAPL energy_uj files are root-only, so they are made readable for
# the run and restored on exit (also on failure or Ctrl-C). With SIFT1B selected, systemd-oomd is
# also stopped for the run and the measurement runs in a systemd user scope with
# MemoryMax=$MEM_LIMIT (default 400G), as in figure15/run_all.sh. Without a terminal, set
# SUDO_ASKPASS to an askpass helper (sudo -A is then used).
#
# Outputs: out/run_<UTC>/energy_repeats.csv (per run), table5.csv, and the printed table.
#
# Usage: bash table5/run_all.sh [--conditions sift1m_pct1 ...] [--repeats 3] [--out-dir PATH]
#                               [--skip-build] [--mem-limit 400G|none] [--keep-oomd]
#        bash table5/run_all.sh --table-only RUN_DIR
set -euo pipefail
DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(dirname "$DIR")"
OUT="$DIR/out/run_$(date -u +%Y%m%dT%H%M%SZ)"
CONDITIONS=(); EXTRA=(); MEM_LIMIT="${MEM_LIMIT:-400G}"; KEEP_OOMD=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --conditions) shift; while [[ $# -gt 0 && "$1" != --* ]]; do CONDITIONS+=("$1"); shift; done ;;
    --repeats) EXTRA+=(--repeats "$2"); shift 2 ;;
    --out-dir) OUT="$2"; shift 2 ;;
    --skip-build) EXTRA+=(--skip-build); shift ;;
    --mem-limit) MEM_LIMIT="$2"; shift 2 ;;
    --keep-oomd) KEEP_OOMD=1; shift ;;
    --table-only) python3 "$DIR/table.py" "$2"; exit 0 ;;
    -h|--help) grep '^#' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done
[[ ${#CONDITIONS[@]} -gt 0 ]] && EXTRA+=(--conditions "${CONDITIONS[@]}")
SIFT1B=0
[[ ${#CONDITIONS[@]} -eq 0 || " ${CONDITIONS[*]} " == *" sift1b_"* ]] && SIFT1B=1

bash "$REPO/figure13/configure_iaa.sh" --engines 8 --numa-node 0 --check >/dev/null || {
  echo "ERROR: need 8 IAA engines with a user work queue on NUMA 0:" >&2
  echo "  sudo bash $REPO/figure13/configure_iaa.sh --engines 8 --numa-node 0 && sudo chown -R \$(id -un) /dev/iax" >&2
  exit 1; }
[[ -f "$REPO/build/qpl/sources/libqpl.a" ]] || make -C "$REPO" qpl

# RAPL package counters (root-only by default).
RAPL=()
for d in /sys/class/powercap/intel-rapl:*; do
  [[ -f "$d/name" && "$(cat "$d/name")" == package-* ]] && RAPL+=("$d/energy_uj")
done
[[ ${#RAPL[@]} -gt 0 ]] || { echo "ERROR: no RAPL package domain in /sys/class/powercap" >&2; exit 1; }
OOMD_UNITS=()
for u in systemd-oomd.socket systemd-oomd.service; do
  systemctl list-unit-files --no-legend "$u" 2>/dev/null | grep -q "^$u" && OOMD_UNITS+=("$u")
done
STOP_OOMD=0
[[ $SIFT1B == 1 && $KEEP_OOMD == 0 ]] && systemctl is-active -q systemd-oomd.service && STOP_OOMD=1

SUDO=(sudo); [[ -n "${SUDO_ASKPASS:-}" ]] && SUDO=(sudo -A)
echo "=== [table5] sudo: make RAPL energy_uj readable for this run$([[ $STOP_OOMD == 1 ]] && echo ', stop systemd-oomd') ==="
"${SUDO[@]}" -v || { echo "ERROR: sudo is needed to read RAPL energy counters" >&2; exit 1; }
( while kill -0 "$$" 2>/dev/null; do sudo -n true 2>/dev/null; sleep 60; done ) &
restore() {
  "${SUDO[@]}" chmod o-r "${RAPL[@]}" && echo "=== [table5] RAPL energy_uj permissions restored ===" \
    || echo "WARNING: run: sudo chmod o-r ${RAPL[*]}" >&2
  if [[ $STOP_OOMD == 1 ]]; then
    "${SUDO[@]}" systemctl start "${OOMD_UNITS[@]}" && echo "=== [table5] systemd-oomd restarted ===" \
      || echo "WARNING: run: sudo systemctl start ${OOMD_UNITS[*]}" >&2
  fi
}
trap restore EXIT
trap 'exit 130' INT TERM
"${SUDO[@]}" chmod o+r "${RAPL[@]}"
[[ $STOP_OOMD == 1 ]] && "${SUDO[@]}" systemctl stop "${OOMD_UNITS[@]}"

cap=()
if [[ $SIFT1B == 1 && "$MEM_LIMIT" != none ]]; then
  if command -v systemd-run >/dev/null && systemd-run --user --scope -q -p MemoryMax=1G true 2>/dev/null; then
    cap=(systemd-run --user --scope -q -p "MemoryMax=$MEM_LIMIT" -p MemorySwapMax=0)
  else
    echo "WARNING: systemd-run --user unavailable; running WITHOUT a memory cap" >&2
  fi
fi

echo "=== [table5] out=$OUT ==="
mkdir -p "$OUT"
"${cap[@]}" python3 "$DIR/run_table.py" --out-dir "$OUT" "${EXTRA[@]}" 2>&1 | tee -a "$OUT/stdout.log"
python3 "$DIR/table.py" "$OUT" | tee "$OUT/table5.md"
echo "=== [table5] done: $OUT ==="
