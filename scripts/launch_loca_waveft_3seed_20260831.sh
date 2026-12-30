#!/usr/bin/env bash
# ============================================================================
# Main runs, second stage: completing 3 seeds for LoCA / WaveFT
#
# Selected lr (from the grid, chosen within an equal 3-point budget per method):
#   WaveFT WebNLG match98k : 1e-2  (BLEU 30.915)
#   WaveFT NLU  sst2/rte   : 1e-3  (90.83% / 55.96%)
#   LoCA  WebNLG specmatch : 1e-3  (BLEU 19.510)
#   LoCA  NLU   sst2       : 5e-3  (90.94%)
#   LoCA  NLU   rte        : 1e-3  (66.43%)
# LoCA  WebNLG match98k  : to be decided -- the grid was still rising at 5e-3 (19.087), so this wave runs both
# (a) seed 42 at lr=1e-2 (decides the final lr);
# (b) seeds 43/44 at lr=5e-3 (fallback: if 1e-2 is not better, the 3 seeds at 5e-3 are complete directly).
# If 1e-2 is clearly better, only its two remaining runs (seeds 43/44) need to be added later.
#
# Card assignment (11 jobs):
# 0   LoCA match98k @1e-2 s42   (extra grid point)
# 1-2 WaveFT match98k @1e-2 s43/44   [WAVEFT_PYTHON, ~90min, long tail]
# 3-4 LoCA match98k @5e-3 s43/44 (fallback)
#   5-6 LoCA specmatch @1e-3 s43/44
# 7-8 WaveFT NLU (rte@1e-3 -> sst2@1e-3 sequentially) s43/44   [WAVEFT_PYTHON]
# 9-10 LoCA NLU (rte@1e-3 -> sst2@5e-3 sequentially) s43/44
#
# Usage:
# bash scripts/setup_waveft_env.sh   # if the isolated environment has not been created yet
#     export WAVEFT_PYTHON=$PWD/.venv_waveft/bin/python
#     bash scripts/launch_loca_waveft_3seed_20260831.sh
# ============================================================================
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
PYTHON_EXEC=${PYTHON_EXEC:-/usr/local/bin/python}
WAVEFT_PYTHON=${WAVEFT_PYTHON:-}
RESULTS_ROOT=${RESULTS_ROOT:-results}
LOG_DIR=$RESULTS_ROOT/_wave_logs
GCFG=experiments/configs/_gaussian_es
NCFG=experiments/configs
TAG=3seed_loca_waveft_0831
mkdir -p "$LOG_DIR"

echo "===== preflight ====="
"$PYTHON_EXEC" -c "import torch,torch_npu,peft;print('[preflight] sys peft',peft.__version__,'npu',torch.npu.is_available())" || exit 2
if [ -n "$WAVEFT_PYTHON" ]; then
  "$WAVEFT_PYTHON" -c "import peft;assert hasattr(peft,'WaveFTConfig');print('[preflight] waveft env peft',peft.__version__,'OK')" || {
    echo "[error] the WAVEFT_PYTHON environment is broken; run scripts/setup_waveft_env.sh first"; exit 2; }
  RUN_WAVEFT=1
else
  echo "[preflight] WARN: WAVEFT_PYTHON is not set -> the 4 WaveFT tasks are skipped"
  RUN_WAVEFT=0
fi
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
  sleep 12
}

launch_nlu_pair() {
  # Usage: launch_nlu_pair <method> <card> <seed> <rte_lr> <sst2_lr> <python>
  local method="$1" card="$2" seed="$3" rte_lr="$4" sst2_lr="$5" py="$6"
  local name="${method}_nlu_s${seed}"
  local log="$LOG_DIR/${TAG}_${name}_npu${card}.log"
  echo "[launch] $name (rte@${rte_lr} -> sst2@${sst2_lr}) -> NPU $card"
  (
    export ASCEND_RT_VISIBLE_DEVICES=$card ACCELERATE_MIXED_PRECISION=no
    echo "########## $method rte lr=$rte_lr seed=$seed ##########"
    "$py" -u experiments/run.py \
      --config "$NCFG/roberta_base_rte_${method}.yaml" --seed "$seed" --lr "$rte_lr" \
      --results_root "$RESULTS_ROOT" --run_tag "${TAG}_${method}_rte_s${seed}" \
      --npu_disable_amp --save_adapter || exit 1
    echo "########## $method sst2 lr=$sst2_lr seed=$seed ##########"
    "$py" -u experiments/run.py \
      --config "$NCFG/roberta_base_sst2_${method}.yaml" --seed "$seed" --lr "$sst2_lr" \
      --results_root "$RESULTS_ROOT" --run_tag "${TAG}_${method}_sst2_s${seed}" \
      --npu_disable_amp --save_adapter || exit 1
  ) > "$log" 2>&1 &
  PIDS+=("$!"); NAMES+=("$name"); CARDS+=("$card")
  sleep 12
}

# ---- Card 0: LoCA match98k @1e-2 extra point (seed 42) ----
launch "loca_match98k_lr1e-2_s42" 0 \
  "$PYTHON_EXEC" -u experiments/run.py \
    --config "$GCFG/gpt2_medium_webnlg_loca_match98k_b64.yaml" --seed 42 --lr 1e-2 \
    --results_root "$RESULTS_ROOT" --run_tag "${TAG}_loca_match98k_lr1e-2_s42" \
    --npu_disable_amp --save_adapter

# ---- npu1-2: WaveFT match98k @1e-2 seed43/44 ----
if [ "$RUN_WAVEFT" = "1" ]; then
  for seed in 43 44; do
    launch "waveft_match98k_lr1e-2_s${seed}" $((seed - 42)) \
      "$WAVEFT_PYTHON" -u experiments/run.py \
        --config "$GCFG/gpt2_medium_webnlg_waveft_match98k_b64.yaml" --seed "$seed" --lr 1e-2 \
        --results_root "$RESULTS_ROOT" --run_tag "${TAG}_waveft_match98k_lr1e-2_s${seed}" \
        --npu_disable_amp --save_adapter
  done
fi

# ---- Cards 3-4: LoCA match98k @5e-3 seeds 43/44 (fallback) ----
for seed in 43 44; do
  launch "loca_match98k_lr5e-3_s${seed}" $((seed - 40)) \
    "$PYTHON_EXEC" -u experiments/run.py \
      --config "$GCFG/gpt2_medium_webnlg_loca_match98k_b64.yaml" --seed "$seed" --lr 5e-3 \
      --results_root "$RESULTS_ROOT" --run_tag "${TAG}_loca_match98k_lr5e-3_s${seed}" \
      --npu_disable_amp --save_adapter
done

# ---- npu5-6: LoCA specmatch @1e-3 seed43/44 ----
for seed in 43 44; do
  launch "loca_specmatch_lr1e-3_s${seed}" $((seed - 38)) \
    "$PYTHON_EXEC" -u experiments/run.py \
      --config "$GCFG/gpt2_medium_webnlg_loca_specmatch_b64.yaml" --seed "$seed" --lr 1e-3 \
      --results_root "$RESULTS_ROOT" --run_tag "${TAG}_loca_specmatch_lr1e-3_s${seed}" \
        --npu_disable_amp --save_adapter
done

# ---- npu7-8: WaveFT NLU seed43/44（rte@1e-3 -> sst2@1e-3） ----
if [ "$RUN_WAVEFT" = "1" ]; then
  launch_nlu_pair waveft 7 43 1e-3 1e-3 "$WAVEFT_PYTHON"
  launch_nlu_pair waveft 8 44 1e-3 1e-3 "$WAVEFT_PYTHON"
fi

# ---- npu9-10: LoCA NLU seed43/44（rte@1e-3 -> sst2@5e-3） ----
launch_nlu_pair loca 9 43 1e-3 5e-3 "$PYTHON_EXEC"
launch_nlu_pair loca 10 44 1e-3 5e-3 "$PYTHON_EXEC"

echo
echo "[$TAG] launched ${#PIDS[@]} jobs (WaveFT enabled=$RUN_WAVEFT)"
echo "[$TAG] tracking: tail -f $LOG_DIR/${TAG}_*.log"
echo "[$TAG] progress: grep -l 'DONE in' $LOG_DIR/${TAG}_*.log | wc -l"
echo "[$TAG] errors: grep -l 'Traceback' $LOG_DIR/${TAG}_*.log | grep -v 'Connection refused' "
echo "         (note: the ConnectionRefusedError raised by a library finalizer at process exit is known harmless noise)"
fail=0
for i in "${!PIDS[@]}"; do
  wait "${PIDS[$i]}" && echo "[done] ${NAMES[$i]} (npu${CARDS[$i]}) OK" \
    || { echo "[done] ${NAMES[$i]} (npu${CARDS[$i]}) FAILED"; fail=1; }
done

echo
echo "========== 3-seed completion summary (lrgrid seed 42 + this wave's seeds 43/44) =========="
"$PYTHON_EXEC" - <<'PY'
import glob, json, os, re
from collections import defaultdict
import statistics as st

groups = defaultdict(dict)  # (method, variant, lr) -> {seed: metrics}
for d in glob.glob("results/*__*3seed_loca_waveft_0831_*/") + glob.glob("results/*__*lrgrid_loca_waveft_0830_*/"):
    m = os.path.join(d, "metrics.json")
    if not os.path.isfile(m):
        continue
    j = json.load(open(m))
    tag = os.path.basename(d.rstrip("/"))
    mo = re.search(r"(3seed|lrgrid)_loca_waveft_08\d\d_(\w+?)_(match98k|specmatch|rte|sst2)(?:_lr([0-9e.\-]+))?_s(\d+)", tag)
    if not mo:
        continue
    _, method, variant, lr, seed = mo.groups()
    if lr is None:
        # The run_tag of the 3-seed waves does not contain the lr (the selected value is in the config); infer it from the grid results or the script header
        # The selected values for match98k/specmatch/rte/sst2 are stated in the script header
        chosen = {"loca": {"match98k": None, "specmatch": "1e-3", "rte": "1e-3", "sst2": "5e-3"},
                  "waveft": {"match98k": "1e-2", "specmatch": None, "rte": "1e-3", "sst2": "1e-3"}}
        lr = chosen.get(method, {}).get(variant) or "chosen"
    groups[(method, variant, lr)][int(seed)] = j

print(f"{'method':8} {'variant':10} {'lr':7} {'seeds':12} {'metric (mean±sd)':26}")
for (method, variant, lr), seeds in sorted(groups.items()):
    if not seeds:
        continue
    vals = []
    for s, j in sorted(seeds.items()):
        vals.append(j["BLEU"] if "BLEU" in j else j["accuracy"])
    mean = st.mean(vals)
    sd = st.stdev(vals) if len(vals) > 1 else 0.0
    unit = "BLEU" if "BLEU" in list(seeds.values())[0] else "acc"
    print(f"{method:8} {variant:10} {lr:7} {str(sorted(seeds)):12} {unit}={mean:.4f}±{sd:.4f}  {[round(v,4) for v in vals]}")
PY
echo "===================================================================================="
echo "[$TAG] all finished, fail=$fail"
exit $fail
