#!/usr/bin/env bash
# ============================================================================
# Adding seeds 43/44 for LoCA match98k at lr=1e-2
#
# Background: the LR grid showed that LoCA match98k was still not saturated at 5e-3 (19.087), so the 3-seed wave also tests
# 1e-2; its seed 42 gives 20.470 > the 3-seed mean at 5e-3 of 18.429±1.226, so 1e-2 is the best lr for this configuration.
# Following the consistent principle "select within the grid, then run 3 seeds" (as for LoRA r1/WaveFT), seeds 43/44 are added to form
# a complete set of 3 seeds, so that the final LoCA numbers leave no room for the objection that LoCA was under-tuned.
# Only 2 runs, about 50 min each.
# ============================================================================
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
PYTHON_EXEC=${PYTHON_EXEC:-/usr/local/bin/python}
RESULTS_ROOT=${RESULTS_ROOT:-results}
LOG_DIR=$RESULTS_ROOT/_wave_logs
CFG=experiments/configs/_gaussian_es
TAG=loca_match98k_1e2_seeds4344_0831
mkdir -p "$LOG_DIR"

declare -a PIDS=() NAMES=() CARDS=()
card=0
for seed in 43 44; do
  name="loca_match98k_lr1e-2_s${seed}"
  log="$LOG_DIR/${TAG}_${name}_npu${card}.log"
  echo "[launch] $name -> NPU $card"
  ASCEND_RT_VISIBLE_DEVICES=$card ACCELERATE_MIXED_PRECISION=no \
    nohup "$PYTHON_EXEC" -u experiments/run.py \
      --config "$CFG/gpt2_medium_webnlg_loca_match98k_b64.yaml" --seed "$seed" --lr 1e-2 \
      --results_root "$RESULTS_ROOT" --run_tag "${TAG}_${name}" \
      --npu_disable_amp --save_adapter > "$log" 2>&1 &
  PIDS+=("$!"); NAMES+=("$name"); CARDS+=("$card")
  card=$((card+1)); sleep 12
done

echo "[$TAG] launched ${#PIDS[@]} jobs"
echo "[$TAG] progress: grep -l 'DONE in' $LOG_DIR/${TAG}_*.log | wc -l  # expected 2"
echo "[$TAG] errors: grep -l 'Traceback' $LOG_DIR/${TAG}_*.log | xargs grep -L 'Connection refused'"
fail=0
for i in "${!PIDS[@]}"; do
  wait "${PIDS[$i]}" && echo "[done] ${NAMES[$i]} (npu${CARDS[$i]}) OK" \
    || { echo "[done] ${NAMES[$i]} (npu${CARDS[$i]}) FAILED"; fail=1; }
done
echo "[$TAG] all finished, fail=$fail"
exit $fail
