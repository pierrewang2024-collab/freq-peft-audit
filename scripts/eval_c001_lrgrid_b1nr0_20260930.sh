#!/usr/bin/env bash
# ============================================================================
# Re-score: unified decoding (b1/nr0) of the Fisher/Vanilla-98K learning-rate grid (GPT-2 WebNLG)
#
# Background: the 12 grid points trained by scripts/launch_c001_fisher_vanilla_lrgrid_20260926.sh
#   {fisher,vanilla} x {3e-3,3e-2} x {s42,s43,s44}
# were evaluated with the config-default decoding (beam 5 / no-repeat 2), whereas the lr=1e-2 center points (Fisher-98K and
# Vanilla-96K in the main table) use greedy b1/nr0; the two are not comparable, so the conclusion "1e-2 is the grid optimum" was on hold.
# This script only runs eval_only (no retraining) and re-scores the 12 points under b1/nr0
# using the saved final_adapter.pt files (which contain indices_by_module).
#
# Optional: RUN_VANILLA98K_CENTER=1 additionally trains Vanilla-98K at lr=1e-2 with three seeds (training + b1/nr0
# evaluation, about 100 min per run), to complete a strict center point with the same 98,304 parameters as the grid points; off by default.
#
# Launch (from the repository root on the training machine):
#   CARDS="0 1 2 3 4 5 6 7 8 9 10 11" nohup bash scripts/eval_c001_lrgrid_b1nr0_20260930.sh \
#     > results/_wave_logs/c001_b1nr0_eval_launcher.log 2>&1 & disown
#
# Log tracking:
# tail -f results/_wave_logs/c001_b1nr0_eval_launcher.log                 # driver and final summary
# grep -H "DONE in\|Traceback" results/_wave_logs/C001_B1NR0_EVAL_*.log     # finished / errors
# ls -d results/*__C001_B1NR0_EVAL_*/metrics.json 2>/dev/null | wc -l      # number finished (target 12)
#
# Bugfix: the old card=$(next_card) incremented the counter inside a command substitution (a subshell),
# so all 12 tasks were assigned to NPU 0. Replaced with inline arithmetic in the main shell.
# To restart after the fix: first run pkill -f "run_tag C001_B1NR0_EVAL" and pkill -f eval_c001_lrgrid,
# then rerun this script (finished evaluations are skipped automatically based on metrics.json).
# ============================================================================
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
PYTHON_EXEC=${PYTHON_EXEC:-/usr/local/bin/python}
RESULTS_ROOT=${RESULTS_ROOT:-results}
LOG_DIR=$RESULTS_ROOT/_wave_logs
CFG=experiments/configs/_gaussian_es
TAG=C001_B1NR0_EVAL
SRC_TAG=C001_LRGRID
CARDS=(${CARDS:-0 1 2 3 4 5 6 7 8 9 10 11})
RUN_VANILLA98K_CENTER=${RUN_VANILLA98K_CENTER:-0}
mkdir -p "$LOG_DIR"

echo "===== preflight ====="
"$PYTHON_EXEC" -c "import torch,torch_npu;print('[preflight] npu',torch.npu.is_available())" || exit 2
for c in "$CFG/gpt2_medium_webnlg_fisher_topk_98k_b64.yaml" "$CFG/gpt2_medium_webnlg_vanilla_98k_b64.yaml"; do
  [ -f "$c" ] || { echo "[preflight] missing config: $c"; exit 2; }
done
echo "[preflight] cards: ${CARDS[*]}"
echo "===== preflight done ====="

cfg_of() { case "$1" in fisher) echo "$CFG/gpt2_medium_webnlg_fisher_topk_98k_b64.yaml";; vanilla) echo "$CFG/gpt2_medium_webnlg_vanilla_98k_b64.yaml";; esac; }

PIDS=(); NAMES=(); ci=0

launch_eval() {  # launch_eval <method> <lr> <seed>
  local method="$1" lr="$2" seed="$3" name card log adapter
  name="${method}_lr${lr}_s${seed}"
  if ls "$RESULTS_ROOT"/*"__${TAG}_${name}"/metrics.json >/dev/null 2>&1; then
    echo "[skip] $name already has a re-scored result"; return 0; fi
  adapter=$(ls -dt "$RESULTS_ROOT"/*"__${SRC_TAG}_${name}" 2>/dev/null | head -1)/final_adapter.pt
  if [ ! -f "$adapter" ]; then echo "[skip] $name missing adapter: $adapter"; return 0; fi
  card=${CARDS[$((ci % ${#CARDS[@]}))]}; ci=$((ci + 1))
  log="$LOG_DIR/${TAG}_${name}_npu${card}.log"
  echo "[launch] eval $name -> NPU $card"
  ASCEND_RT_VISIBLE_DEVICES=$card ACCELERATE_MIXED_PRECISION=no \
    "$PYTHON_EXEC" -u experiments/run.py \
      --config "$(cfg_of "$method")" --seed "$seed" \
      --load_adapter_path "$adapter" --eval_only \
      --num_beams 1 --no_repeat_ngram_size 0 \
      --results_root "$RESULTS_ROOT" --run_tag "${TAG}_${name}" \
      --npu_disable_amp > "$log" 2>&1 &
  PIDS+=("$!"); NAMES+=("$name"); sleep 10
}

launch_train_center() {  # Vanilla-98K lr=1e-2 training + b1/nr0 evaluation
  local seed="$1" name="vanilla_lr1e-2_s${seed}" card log
  if ls "$RESULTS_ROOT"/*"__${TAG}_${name}"/metrics.json >/dev/null 2>&1; then
    echo "[skip] $name already finished"; return 0; fi
  card=${CARDS[$((ci % ${#CARDS[@]}))]}; ci=$((ci + 1))
  log="$LOG_DIR/${TAG}_${name}_npu${card}.log"
  echo "[launch] train $name -> NPU $card"
  ASCEND_RT_VISIBLE_DEVICES=$card ACCELERATE_MIXED_PRECISION=no \
    "$PYTHON_EXEC" -u experiments/run.py \
      --config "$(cfg_of vanilla)" --seed "$seed" --lr 1e-2 \
      --num_beams 1 --no_repeat_ngram_size 0 \
      --results_root "$RESULTS_ROOT" --run_tag "${TAG}_${name}" \
      --npu_disable_amp --save_adapter > "$log" 2>&1 &
  PIDS+=("$!"); NAMES+=("$name"); sleep 10
}

for method in fisher vanilla; do
  for lr in 3e-3 3e-2; do
    for seed in 42 43 44; do launch_eval "$method" "$lr" "$seed"; done
  done
done
if [ "$RUN_VANILLA98K_CENTER" = "1" ]; then
  for seed in 42 43 44; do launch_train_center "$seed"; done
fi

fail=0
for k in "${!PIDS[@]}"; do
  wait "${PIDS[$k]}" && echo "[done] ${NAMES[$k]} OK" || { echo "[FAIL] ${NAMES[$k]}"; fail=1; }
done

echo
echo "========== C001 unified-decoding (b1/nr0) summary =========="
"$PYTHON_EXEC" - <<'PY'
import glob, json, os, re, statistics as st
from collections import defaultdict
rows = defaultdict(dict)
for d in glob.glob("results/*__C001_B1NR0_EVAL_*/"):
    m = os.path.join(d, "metrics.json")
    if not os.path.isfile(m):
        continue
    mo = re.search(r"(fisher|vanilla)_lr([\de.-]+)_s(\d+)$", os.path.basename(d.rstrip("/")))
    j = json.load(open(m))
    if mo and j.get("BLEU") is not None:
        rows[(mo.group(1), mo.group(2))][int(mo.group(3))] = j["BLEU"]
for (meth, lr), s in sorted(rows.items()):
    v = [s[k] for k in sorted(s)]
    sd = st.stdev(v) if len(v) > 1 else 0.0
    print(f"{meth:8s} lr={lr:6s} n={len(v)}  BLEU {st.mean(v):.3f}±{sd:.3f}  {[round(x,3) for x in v]}")
print()
print("Center points (b1/nr0, main table): Fisher-98K 1e-2 = 26.744±0.023; Vanilla-96K 1e-2 = 25.781±0.215")
print("Reference: LoRA r1 36.287±0.256 / WaveFT 38.743±0.429")
print("Reading: if any off-center point scores above the center point under b1/nr0, the Fisher/Vanilla rows of the main table must use that lr,")
print("         and the gaps of Fisher/Vanilla relative to LoRA, and the Fisher-Vanilla difference, must be updated accordingly.")
PY
echo "=================================================="
echo "[$TAG] finished, fail=$fail"
exit $fail
