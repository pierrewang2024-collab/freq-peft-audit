#!/usr/bin/env bash
# ============================================================================
# Additional WaveFT runs of the Llama-3-8B learning-rate grid
#
# Background: when the main grid script launch_llama3_webnlg_lrgrid_20260901.sh was started,
# WAVEFT_PYTHON was not set, so the 3 WaveFT tasks were skipped by design; the other 13 tasks occupy
# the remaining cards. This script only runs the 3 WaveFT tasks on free cards and does not
# conflict with the running jobs, so it can be started immediately in parallel.
#
# Usage (on the training machine):
#     bash scripts/launch_llama3_waveft_lrgrid_20260901.sh
# Note: the script uses the python of the isolated WaveFT venv directly, so WAVEFT_PYTHON does not need to be exported.
# ============================================================================
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
PYTHON_EXEC=${PYTHON_EXEC:-/usr/local/bin/python}
WAVEFT_PYTHON="$ROOT/.venv_waveft/bin/python"
RESULTS_ROOT=${RESULTS_ROOT:-results}
LOG_DIR=$RESULTS_ROOT/_wave_logs
CFG=experiments/configs/_llama3_8b
TAG=llama3_lrgrid_0901  # Same TAG as the main grid, so the run names match and the results are merged automatically during aggregation
mkdir -p "$LOG_DIR"

echo "===== preflight ====="
if [ ! -x "$WAVEFT_PYTHON" ]; then
  echo "[error] the isolated WaveFT environment does not exist: $WAVEFT_PYTHON"
  echo "[error] run first: bash scripts/setup_waveft_env.sh"
  exit 2
fi
"$WAVEFT_PYTHON" -c "import peft;assert hasattr(peft,'WaveFTConfig');print('[preflight] waveft env peft',peft.__version__,'OK')" || {
  echo "[error] the WaveFT environment is broken (no WaveFTConfig); rebuild it: rm -rf the venv and rerun bash scripts/setup_waveft_env.sh"; exit 2; }
MODEL_DIR=local_models/meta-llama__Meta-Llama-3-8B
[ -f "$MODEL_DIR/config.json" ] || { echo "[error] weights missing: $MODEL_DIR"; exit 2; }
echo "===== preflight done ====="
echo

declare -a PIDS=() NAMES=() CARDS=()
launch() {
  local name="$1" card="$2"; shift 2
  local log="$LOG_DIR/${TAG}_${name}_npu${card}.log"
  echo "[launch] $name -> NPU $card"
  ASCEND_RT_VISIBLE_DEVICES=$card ACCELERATE_MIXED_PRECISION=no \
    nohup "$@" > "$log" 2>&1 &
  PIDS+=("$!"); NAMES+=("$name"); CARDS+=("$card")
  sleep 20
}

card=9  # The main grid occupies the other cards; use the free ones here
for lr in 1e-3 5e-3 1e-2; do
  launch "waveft_lr${lr}_s42" $card \
    "$WAVEFT_PYTHON" -u experiments/run.py \
      --config "$CFG/llama3_8b_webnlg_waveft_426k_b64.yaml" --seed 42 --lr "$lr" \
      --results_root "$RESULTS_ROOT" --run_tag "${TAG}_waveft_lr${lr}_s42" \
      --npu_disable_amp --save_adapter
  card=$((card+1))
done

echo
echo "[$TAG] launched ${#PIDS[@]} WaveFT jobs"
echo "tracking: tail -f $LOG_DIR/${TAG}_waveft_*.log"
echo "progress: grep -l 'DONE in' $LOG_DIR/${TAG}_waveft_*.log | wc -l   # expected 3"
echo "real errors: grep -l 'Traceback' $LOG_DIR/${TAG}_waveft_*.log | xargs grep -L 'Connection refused'"
fail=0
for i in "${!PIDS[@]}"; do
  wait "${PIDS[$i]}" && echo "[done] ${NAMES[$i]} (npu${CARDS[$i]}) OK" \
    || { echo "[done] ${NAMES[$i]} (npu${CARDS[$i]}) FAILED"; fail=1; }
done

echo
echo "========== WaveFT grid results (seed 42) =========="
"$PYTHON_EXEC" - <<'PY'
import glob, json, os
rows = []
for d in glob.glob("results/*llama3_lrgrid_0901_waveft*/"):
    m = os.path.join(d, "metrics.json")
    if not os.path.isfile(m):
        continue
    j = json.load(open(m))
    tag = os.path.basename(d.rstrip("/"))
    lr = tag.split("_lr")[1].split("_")[0] if "_lr" in tag else "?"
    rows.append((lr, j.get("BLEU"), j.get("METEOR"), j.get("trainable_params"), j.get("time_min")))
rows.sort()
for r in rows:
    print(f"waveft lr={r[0]:7} BLEU={r[1]:.3f} METEOR={r[2]:.2f} params={r[3]} min={r[4]}")
if rows:
    best = max(rows, key=lambda r: r[1])
    print(f"\nBest WaveFT grid point: lr={best[0]} BLEU={best[1]:.3f} (used for the 3 seeds of wave 2)")
PY
echo "============================================="
echo "[$TAG] WaveFT runs all finished, fail=$fail"
exit $fail
