#!/usr/bin/env bash
# ============================================================================
# Unified progress view of the additional experiments across machines
#
# The training machines mount the same shared directory and write their logs to results/_rebuttal_logs/, so running this script on any
# one of them shows everything. Machines are assigned by experiment stage:
# webnlg_*  -> machine A; rte_ / sst2_ / e2e_* -> machine B
#
# Usage (60-second refresh):
#   watch -n 60 bash scripts/controlled_experiments/watch_progress.sh
# or a single view:
#   bash scripts/controlled_experiments/watch_progress.sh
# ============================================================================
cd "$(dirname "$0")/../.." || exit 1
NOW=$(date '+%H:%M:%S')

echo "===== active runs (log written within the last 5 minutes) @ $NOW ====="
found=0
for f in results/_rebuttal_logs/REB_*.log; do
  [ -f "$f" ] || continue
  [ -n "$(find "$f" -mmin -5 2>/dev/null)" ] || continue
  found=$((found + 1))
  base=$(basename "$f" .log)
  # Strip the REB_ prefix; label the machine by stage
  stage=${base#REB_}
  case "$stage" in
    webnlg_*) host="[A]" ;;
    rte_*|sst2_*|e2e_*) host="[B]" ;;
    *) host="[?]" ;;
  esac
  prog=$(tail -c 500 "$f" | tr '\r' '\n' | grep -oE '[0-9]+%\|[^|]*\| *[0-9]+/[0-9]+ \[[0-9:]+<[0-9:]+' | tail -1)
  if [ -z "$prog" ]; then
    if grep -q "\[run\] DONE" "$f" 2>/dev/null; then state="finished"
    else state="running/evaluating"; fi
    printf "  %-14s %-48s %s\n" "$host" "$base" "$state"
  else
    printf "  %-14s %-48s %s\n" "$host" "$base" "$prog"
  fi
done
[ "$found" = 0 ] && echo "  (no active run)"

echo
echo "===== tail of the driver log ====="
for g in results/_rebuttal_logs/grid_webnlg_ext2.log \
         results/_rebuttal_logs/finals_batch1_a.log \
         results/_rebuttal_logs/grid_roberta_b.log; do
  [ -f "$g" ] || continue
  echo "-- $(basename "$g") (updated $(stat -c%y "$g" | cut -c12-16))"
  tail -30 "$g" | grep -E "^\[(launch|done|FAIL|skip|grid|wave|-{5})" | tail -3
done
echo
echo "Hint: when finished, summarize with python3 scripts/controlled_experiments/collect_rebuttal.py (BLEU/accuracy are distinguished automatically)"
