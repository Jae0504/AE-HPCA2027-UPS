#!/usr/bin/env bash
# figure18/run_all.sh — Figure 18: UPS multi-thread scalability against Overlay-Only.
#
# Figure 18 shares Figure 17's workload, binary and measurements (EM, 10% selectivity,
# recall@10 = 0.957; see figure17/run_all.sh). figure17/run_all.sh measures Overlay-Only,
# Uncoordinated and Cooperative (UPS) for 1-32 threads; this script plots Overlay-Only vs UPS QPS
# (mean batch QPS, median of the processes) with the UPS / Overlay-Only ratio.
#
# Source of the numbers, in order:
#   --from RUN_DIR   a given figure17 run directory;
#   otherwise        the newest figure17/out/run_* whose summary.csv has overlay_only and
#                    ups_cooperative for every thread count — plot only, nothing is measured;
#   if none exists   (or with --rerun) run figure17/run_all.sh first, then plot.
#
# Outputs: out/<figure17 run name>/ups_scalability.{pdf,png} and source.txt (which run was used).
#
# Usage: bash figure18/run_all.sh [--from RUN_DIR] [--rerun] [--out-dir PATH]
#        Any other arguments (--threads, --reps, --runs, --warmup) are passed to figure17/run_all.sh
#        when it has to measure.
set -euo pipefail
DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
F17="$(dirname "$DIR")/figure17"
FROM=""; RERUN=0; OUT=""; PASS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --from) FROM="$2"; shift 2 ;;
    --rerun) RERUN=1; shift ;;
    --out-dir) OUT="$2"; shift 2 ;;
    -h|--help) grep '^#' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) PASS+=("$1"); shift ;;
  esac
done

complete() {  # does RUN_DIR/summary.csv hold both methods for every thread count it lists?
  [[ -f "$1/summary.csv" ]] && python3 - "$1/summary.csv" <<'EOF'
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1])))
threads = {r['threads'] for r in rows}
have = {(r['threads'], r['method']) for r in rows}
sys.exit(0 if threads and all((t, m) in have for t in threads
                              for m in ('overlay_only', 'ups_cooperative')) else 1)
EOF
}

if [[ -z "$FROM" && $RERUN == 0 ]]; then
  for d in $(ls -1d "$F17"/out/run_* 2>/dev/null | sort -r); do
    if complete "$d"; then FROM="$d"; break; fi
  done
fi
if [[ -z "$FROM" ]]; then
  FROM="$F17/out/run_$(date -u +%Y%m%dT%H%M%SZ)"
  echo "=== [figure18] no usable Figure 17 run; measuring with figure17/run_all.sh ==="
  bash "$F17/run_all.sh" --out-dir "$FROM" "${PASS[@]}"
else
  echo "=== [figure18] plotting from existing Figure 17 run: $FROM ==="
fi
complete "$FROM" || { echo "ERROR: $FROM/summary.csv lacks overlay_only/ups_cooperative" >&2; exit 1; }

OUT="${OUT:-$DIR/out/$(basename "$FROM")}"
mkdir -p "$OUT"
echo "$(cd "$FROM" && pwd)" > "$OUT/source.txt"
python3 "$DIR/plot_figure.py" --summary "$FROM/summary.csv" --out "$OUT/ups_scalability"
echo "=== [figure18] done: $OUT ==="
