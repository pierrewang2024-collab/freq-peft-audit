#!/usr/bin/env bash
# ============================================================================
# Cross-NLG matrix on E2E-98K, second wave: completing 3 seeds
#
# Selected lr (from the first-wave grid, chosen within an equal budget per method):
#   WaveFT @5e-3  (12.892)   [WAVEFT_PYTHON]
#   LoRA r1 @2e-4 (11.889)
#   LoCA   @1e-2  (11.839)
# Fisher/Vanilla at 0.01 (fixed by the protocol, no grid needed)
# This wave adds seeds 43/44 x 5 methods = 10 runs; afterwards 5 methods x 3 seeds are complete.
#
# Card assignment (10 tasks):
# 0-1  WaveFT  @5e-3 s43/44      ~262min, long tail  [WAVEFT_PYTHON]
# 2-3  Fisher  @0.01 s43/44      ~275min, long tail
# 4-5  Vanilla @0.01 s43/44      ~277min, long tail
#   6-7  LoCA    @1e-2 s43/44      ~143min
# 8-9  LoRA    @2e-4 s43/44      ~85min (finishes first and can be released early)
# The whole wave takes about 4.6h (limited by the longest task).
# ============================================================================
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
PYTHON_EXEC=${PYTHON_EXEC:-/usr/local/bin/python}
WAVEFT_PYTHON=${WAVEFT_PYTHON:-}
RESULTS_ROOT=${RESULTS_ROOT:-results}
LOG_DIR=$RESULTS_ROOT/_wave_logs
GCFG=experiments/configs/_gaussian_es
TAG=e2e98k_wave2_0901
mkdir -p "$LOG_DIR"

echo "===== preflight ====="
"$PYTHON_EXEC" -c "import torch,torch_npu,datasets;print('[preflight] sys ok, npu',torch.npu.is_available())" || exit 2
if [ -n "$WAVEFT_PYTHON" ]; then
  "$WAVEFT_PYTHON" -c "import peft;assert hasattr(peft,'WaveFTConfig');print('[preflight] waveft env peft',peft.__version__,'OK')" || {
    echo "[error] the WAVEFT_PYTHON environment is broken; run scripts/setup_waveft_env.sh first"; exit 2; }
  RUN_WAVEFT=1
else
  echo "[preflight] WARN: WAVEFT_PYTHON is not set -> the 2 WaveFT tasks are skipped"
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

# ---- Cards 0-1: WaveFT @5e-3 (long tail, launched first) ----
if [ "$RUN_WAVEFT" = "1" ]; then
  card=0
  for seed in 43 44; do
    launch "waveft_lr5e-3_s${seed}" $card \
      "$WAVEFT_PYTHON" -u experiments/run.py \
        --config "$GCFG/gpt2_medium_e2e_waveft_match98k_b64.yaml" --seed "$seed" --lr 5e-3 \
        --results_root "$RESULTS_ROOT" --run_tag "${TAG}_waveft_lr5e-3_s${seed}" \
        --npu_disable_amp --save_adapter
    card=$((card+1))
  done
else
  card=2
fi

# ---- NPU 2-3: Fisher @0.01 ----
for seed in 43 44; do
  launch "fisher98k_s${seed}" $card \
    "$PYTHON_EXEC" -u experiments/run.py \
      --config "$GCFG/gpt2_medium_e2e_fisher_topk_98k_b64.yaml" --seed "$seed" \
      --results_root "$RESULTS_ROOT" --run_tag "${TAG}_fisher98k_s${seed}" \
      --npu_disable_amp --save_adapter
  card=$((card+1))
done

# ---- NPU 4-5: Vanilla @0.01 ----
for seed in 43 44; do
  launch "vanilla98k_s${seed}" $card \
    "$PYTHON_EXEC" -u experiments/run.py \
      --config "$GCFG/gpt2_medium_e2e_vanilla_98k_b64.yaml" --seed "$seed" \
      --results_root "$RESULTS_ROOT" --run_tag "${TAG}_vanilla98k_s${seed}" \
      --npu_disable_amp --save_adapter
  card=$((card+1))
done

# ---- NPU 6-7: LoCA @1e-2 ----
for seed in 43 44; do
  launch "loca_lr1e-2_s${seed}" $card \
    "$PYTHON_EXEC" -u experiments/run.py \
      --config "$GCFG/gpt2_medium_e2e_loca_match98k_b64.yaml" --seed "$seed" --lr 1e-2 \
      --results_root "$RESULTS_ROOT" --run_tag "${TAG}_loca_lr1e-2_s${seed}" \
      --npu_disable_amp --save_adapter
  card=$((card+1))
done

# ---- NPU 8-9: LoRA @2e-4 ----
for seed in 43 44; do
  launch "lora_r1_lr2e-4_s${seed}" $card \
    "$PYTHON_EXEC" -u experiments/run.py \
      --config "$GCFG/gpt2_medium_e2e_lora_r1_match98k_b64.yaml" --seed "$seed" --lr 2e-4 \
      --results_root "$RESULTS_ROOT" --run_tag "${TAG}_lora_r1_lr2e-4_s${seed}" \
      --npu_disable_amp --save_adapter
  card=$((card+1))
done

echo
echo "[$TAG] launched ${#PIDS[@]} jobs (WaveFT=$RUN_WAVEFT)"
echo "[$TAG] tracking: tail -f $LOG_DIR/${TAG}_*.log"
echo "[$TAG] progress: grep -l 'DONE in' $LOG_DIR/${TAG}_*.log | wc -l   # expected 10"
echo "[$TAG] real errors: grep -l 'Traceback' $LOG_DIR/${TAG}_*.log | xargs grep -L 'Connection refused'"
fail=0
for i in "${!PIDS[@]}"; do
  wait "${PIDS[$i]}" && echo "[done] ${NAMES[$i]} (npu${CARDS[$i]}) OK" \
    || { echo "[done] ${NAMES[$i]} (npu${CARDS[$i]}) FAILED"; fail=1; }
done

echo
echo "========== E2E-98K 3-seed summary (wave 1: s42 + wave 2: s43/44) =========="
"$PYTHON_EXEC" - <<'PY'
import glob, json, os, re
from collections import defaultdict
import statistics as st

groups = defaultdict(dict)
for d in glob.glob("results/*e2e98k_wave[12]_09*/"):
    m = os.path.join(d, "metrics.json")
    if not os.path.isfile(m):
        continue
    j = json.load(open(m))
    tag = os.path.basename(d.rstrip("/"))
    mo = re.search(r"e2e98k_wave\d_09\d\d_(\w+?)(?:_lr([0-9e.\-]+))?_s(\d+)", tag)
    if not mo:
        continue
    method, lr, seed = mo.groups()
    groups[(method, lr or "0.01")][int(seed)] = j

chosen = {("waveft","5e-3"), ("lora_r1","2e-4"), ("loca","1e-2"),
          ("fisher98k","0.01"), ("vanilla98k","0.01")}
print(f"{'method':10} {'lr':7} {'seeds':12} {'BLEU mean±sd':18} {'CIDEr':>7} {'METEOR':>7} {'min':>6}")
for (method, lr), seeds in sorted(groups.items()):
    if (method, lr) not in chosen and len(seeds) < 3:
        continue  # Rows with a non-selected lr are shown only when needed to complete 3 seeds
    vals = [j["BLEU"] for j in seeds.values()]
    cide = st.mean([j["CIDEr"] for j in seeds.values()])
    met = st.mean([j["METEOR"] for j in seeds.values()])
    tm = st.mean([j["time_min"] for j in seeds.values()])
    mean = st.mean(vals); sd = st.stdev(vals) if len(vals)>1 else 0.0
    print(f"{method:10} {lr:7} {str(sorted(seeds)):12} {mean:.3f}±{sd:.3f}{'':6} {cide:>7.3f} {met:>7.2f} {tm:>6.1f}")
PY
echo "======================================================================"
echo "[$TAG] all finished, fail=$fail"
exit $fail
