#!/usr/bin/env bash
# ============================================================================
# Split-phase timing retraining of the six WebNLG-98K methods (GPT-2-Medium)
#
# Purpose: the Pareto figure needs train_phase_min (the wall-clock of the pure training phase), but the historical runs of the WebNLG
# main matrix were produced before the split-phase timing infrastructure existed and have only the end-to-end
# time_min. This script retrains the six methods under the main-table protocol (98K budget, b1/nr0 decoding, 3 seeds)
# and produces method_apply/train/eval timings plus unified-decoding BLEU:
# lora    : lora_r1_match98k_lr5e4_b64_10e.yaml (lr 5e-4, as in the main table)
#   dora    : dora_r1_match98k_b64_10e.yaml（lr 5e-4）
# waveft  : waveft_match98k_b64.yaml (lr 1e-2, isolated venv with PEFT 0.18.1)
#   loca    : loca_match98k_b64.yaml（lr 1e-2）
# fisher  : fisher_topk_98k_b64.yaml (lr 1e-2, the protocol point)
# vanilla : vanilla_96k_b64.yaml (lr 1e-2, 96K approximate budget, as for the Vanilla row of the main table)
#
# 18 runs in total. The BLEU should reproduce the unified-decoding values of the main table seed by seed (same seed, config, and hardware);
# the training times are used only for the WebNLG panel of the Pareto figure and do not replace the quality numbers of the main table.
#
# Expected wall-clock: 21-80 min of training + 6-47 min of evaluation per run (unmerged WaveFT evaluation is the slowest),
# about 3-3.5 hours in two waves (12+6) on 12 cards.
#
# Launch (from the repository root on the training machine):
#   CARDS="0 1 2 3 4 5 6 7 8 9 10 11" nohup bash scripts/launch_webnlg_98k_split_timing_20260930.sh \
#     > results/_wave_logs/wt98k_split_launcher.log 2>&1 & disown
#
# Log tracking:
# tail -f results/_wave_logs/wt98k_split_launcher.log                    # driver and final summary
# grep -H "DONE in\|Traceback" results/_wave_logs/WT98K_SPLIT_*.log      # finished / errors
# ls -d results/*__WT98K_SPLIT_*/metrics.json 2>/dev/null | wc -l        # number finished (target 18)
# ============================================================================
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
PYTHON_EXEC=${PYTHON_EXEC:-/usr/local/bin/python}
WAVEFT_PYTHON=${WAVEFT_PYTHON:-$ROOT/.venv_waveft/bin/python}
RESULTS_ROOT=${RESULTS_ROOT:-results}
LOG_DIR=$RESULTS_ROOT/_wave_logs
CFG=experiments/configs/_gaussian_es
TAG=WT98K_SPLIT
CARDS=(${CARDS:-0 1 2 3 4 5 6 7 8 9 10 11})
mkdir -p "$LOG_DIR"

echo "===== preflight ====="
"$PYTHON_EXEC" -c "import torch,torch_npu;print('[preflight] npu',torch.npu.is_available())" || exit 2
if [ ! -x "$WAVEFT_PYTHON" ]; then
  echo "[error] the isolated WaveFT environment is not available: $WAVEFT_PYTHON (run scripts/setup_waveft_env.sh first)"; exit 2
fi
"$WAVEFT_PYTHON" -c "import peft;assert hasattr(peft,'WaveFTConfig');print('[preflight] waveft peft',peft.__version__)" || exit 2
CONFIGS=(
  lora:"$CFG/gpt2_medium_webnlg_lora_r1_match98k_lr5e4_b64_10e.yaml":5e-4
  dora:"$CFG/gpt2_medium_webnlg_dora_r1_match98k_b64_10e.yaml":5e-4
  waveft:"$CFG/gpt2_medium_webnlg_waveft_match98k_b64.yaml":1e-2
  loca:"$CFG/gpt2_medium_webnlg_loca_match98k_b64.yaml":1e-2
  fisher:"$CFG/gpt2_medium_webnlg_fisher_topk_98k_b64.yaml":1e-2
  vanilla:"$CFG/gpt2_medium_webnlg_vanilla_96k_b64.yaml":1e-2
)
for spec in "${CONFIGS[@]}"; do
  c=$(echo "$spec" | cut -d: -f2 | sed 's/^ *//;s/ *$//')
  [ -f "$c" ] || { echo "[preflight] missing config: $c"; exit 2; }
done
echo "[preflight] ${#CARDS[@]} cards: ${CARDS[*]}"
echo "===== preflight done ====="

pyexec_of() { [ "$1" = "waveft" ] && echo "$WAVEFT_PYTHON" || echo "$PYTHON_EXEC"; }
cfg_of()    { for spec in "${CONFIGS[@]}"; do [ "${spec%%:*}" = "$1" ] && { echo "$spec" | cut -d: -f2 | sed 's/^ *//;s/ *$//'; return; }; done; }
lr_of()     { for spec in "${CONFIGS[@]}"; do [ "${spec%%:*}" = "$1" ] && { echo "$spec" | cut -d: -f3; return; }; done; }

PIDS=(); NAMES=(); CARDS_USED=()

launch_one() {  # launch_one <method> <seed> <card>
  local method="$1" seed="$2" card="$3" name log pyexec cfg lr
  name="${method}_s${seed}"
  if ls "$RESULTS_ROOT"/*"__${TAG}_${name}"/metrics.json >/dev/null 2>&1; then
    echo "[skip] $name already has a result"; return 0; fi
  pyexec=$(pyexec_of "$method"); cfg=$(cfg_of "$method"); lr=$(lr_of "$method")
  log="$LOG_DIR/${TAG}_${name}_npu${card}.log"
  echo "[launch] train $name (lr=$lr) -> NPU $card ($pyexec)"
  ASCEND_RT_VISIBLE_DEVICES=$card ACCELERATE_MIXED_PRECISION=no \
    "$pyexec" -u experiments/run.py \
      --config "$cfg" --seed "$seed" --lr "$lr" \
      --num_beams 1 --no_repeat_ngram_size 0 \
      --results_root "$RESULTS_ROOT" --run_tag "${TAG}_${name}" \
      --npu_disable_amp --save_adapter > "$log" 2>&1 &
  PIDS+=("$!"); NAMES+=("$name"); CARDS_USED+=("$card"); sleep 8
}

# Two waves: one run per card in the first wave (12 runs on 12 cards), then the remaining 6 after wait.
WAVE1=(lora:42 lora:43 lora:44 dora:42 dora:43 dora:44 waveft:42 waveft:43 waveft:44 loca:42 loca:43 loca:44)
WAVE2=(fisher:42 fisher:43 fisher:44 vanilla:42 vanilla:43 vanilla:44)

echo "===== wave 1/2: ${#WAVE1[@]} runs ====="
k=0
for job in "${WAVE1[@]}"; do
  launch_one "${job%%:*}" "${job##*:}" "${CARDS[$((k % ${#CARDS[@]}))]}"; k=$((k + 1))
done
fail=0
for i in "${!PIDS[@]}"; do
  wait "${PIDS[$i]}" && echo "[done] ${NAMES[$i]} OK" || { echo "[FAIL] ${NAMES[$i]} -- see $LOG_DIR/${TAG}_${NAMES[$i]}_npu${CARDS_USED[$i]}.log"; fail=1; }
done

echo "===== wave 2/2: ${#WAVE2[@]} runs ====="
PIDS=(); NAMES=(); CARDS_USED=()
k=0
for job in "${WAVE2[@]}"; do
  launch_one "${job%%:*}" "${job##*:}" "${CARDS[$((k % ${#CARDS[@]}))]}"; k=$((k + 1))
done
for i in "${!PIDS[@]}"; do
  wait "${PIDS[$i]}" && echo "[done] ${NAMES[$i]} OK" || { echo "[FAIL] ${NAMES[$i]} -- see $LOG_DIR/${TAG}_${NAMES[$i]}_npu${CARDS_USED[$i]}.log"; fail=1; }
done

echo
echo "========== WebNLG-98K split-phase timing summary (b1/nr0, 3 seeds) =========="
"$PYTHON_EXEC" - <<'PY'
import glob, json, os, statistics as st
from collections import defaultdict
REF = {  # Reference values of the main table under unified decoding (mean±sd)
    "lora": (36.287, 0.256), "dora": (36.206, 0.184), "waveft": (38.743, 0.429),
    "loca": (22.957, 1.332), "fisher": (26.744, 0.023), "vanilla": (25.781, 0.215),
}
rows = defaultdict(dict)
for d in glob.glob("results/*__WT98K_SPLIT_*/"):
    m = os.path.join(d, "metrics.json")
    if not os.path.isfile(m):
        continue
    tag = os.path.basename(d.rstrip("/")).split("__")[-1]
    tag = tag.replace("WT98K_SPLIT_", "", 1)  # Strip the run_tag prefix, otherwise meth is parsed as "WT98K_SPLIT_fisher"
    meth, seed = tag.rsplit("_s", 1)
    rows[meth][int(seed)] = json.load(open(m))
print(f"{'method':8s} {'n':>2s} {'train(min)':>12s} {'eval(min)':>10s} {'apply(min)':>10s} {'BLEU':>14s}  {'main-table ref':>14s}")
for meth in ("lora", "dora", "waveft", "loca", "fisher", "vanilla"):
    s = rows.get(meth, {})
    if not s:
        print(f"{meth:8s}  0  (no results)"); continue
    def col(key):
        v = [s[k].get(key) for k in sorted(s) if s[k].get(key) is not None]
        return f"{st.mean(v):.1f}" if v else "-"
    b = [s[k]["BLEU"] for k in sorted(s) if s[k].get("BLEU") is not None]
    bl = f"{st.mean(b):.3f}±{st.stdev(b):.3f}" if len(b) > 1 else f"{b[0]:.3f}"
    r = REF[meth]
    print(f"{meth:8s} {len(s):2d} {col('train_phase_min'):>12s} {col('eval_phase_min'):>10s} "
          f"{col('method_apply_phase_min'):>10s} {bl:>14s}  {r[0]:.3f}±{r[1]:.3f}")
print()
print("Reading: BLEU should match the main-table reference seed by seed (same seed and config); train/eval/apply are new data for the figure.")
print("After finishing, merge this summary into the aggregated results and update the Pareto figure.")
PY
echo "=================================================="
echo "[$TAG] finished, fail=$fail"
exit $fail
