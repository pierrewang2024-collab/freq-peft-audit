#!/usr/bin/env bash
# ============================================================================
# Llama-3-8B x WebNLG frequency-domain audit matrix, first wave: learning-rate grid
#
# ---------------------------------------------------------------------------
# Purpose
# ---------------------------------------------------------------------------
# Test whether the conclusion drawn on GPT-2-Medium, that frequency-domain methods trail LoRA,
# replicates at the 8B scale. If it replicates, the main concern about limited model coverage is largely resolved;
# if it reverses (frequency-domain > LoRA), it strengthens the conditional conclusion that the outcome depends on task and scale.
#
# Budget accounting (426K, isomorphic to the GPT-2-98K design): LoRA r=1 on q+v over all 32 layers = 425,984;
# Fisher/Vanilla/WaveFT n=1901 x 224 matrices = 425,824; LoCA n=634 x 3 x 224 = 426,048.
# Protocol adaptation: batch 16 x accumulation 4 (effective 64), gradient_checkpointing, greedy decoding,
# warmup 25、10ep、FP32。
#
# LR grid (3 points per method as an equal budget; 4 for LoCA). There is no literature prior for 8B, so Fisher/Vanilla
# also get a grid (fairer to frequency-domain methods than the GPT-2 main table, and conservative with respect to our negative conclusions):
# LoRA  {5e-5, 1e-4, 3e-4} (the usual range for 8B)
# Fisher/Vanilla/WaveFT {1e-3, 5e-3, 1e-2} (covering up to the GPT-2 protocol value 0.01)
#   LoCA  {5e-4, 1e-3, 5e-3, 1e-2}
#
# 16 runs in total = one full batch of 16 cards. One run takes about 4-8h (about 518 optimization steps x accumulation 4
# of 8B FP32 forward/backward + greedy evaluation of 1667 examples). The whole wave takes about 6-9h.
#
# Preconditions:
# 1. the Llama-3-8B weights are available at a local path readable from the training machine
# (no copy needed if the path is on a shared disk)
# 2. the WaveFT environment has been created: bash scripts/setup_waveft_env.sh
#      export WAVEFT_PYTHON=$PWD/.venv_waveft/bin/python
# ============================================================================
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
PYTHON_EXEC=${PYTHON_EXEC:-/usr/local/bin/python}
WAVEFT_PYTHON=${WAVEFT_PYTHON:-}
RESULTS_ROOT=${RESULTS_ROOT:-results}
LOG_DIR=$RESULTS_ROOT/_wave_logs
CFG=experiments/configs/_llama3_8b
TAG=llama3_lrgrid_0901
mkdir -p "$LOG_DIR"

echo "===== preflight ====="
MODEL_DIR=local_models/meta-llama__Meta-Llama-3-8B
if [ ! -f "$MODEL_DIR/config.json" ]; then
  echo "[error] Llama-3-8B weights not found: $MODEL_DIR/config.json"
  echo "[error] put the weights at that path first (a path on a disk shared with the training machine can be read directly)"
  exit 2
fi
echo "[preflight] model dir: $MODEL_DIR ($(ls "$MODEL_DIR" | grep -c safetensors) safetensors shards)"
"$PYTHON_EXEC" -c "import torch,torch_npu;print('[preflight] sys ok, npu',torch.npu.is_available())" || exit 2
if [ -n "$WAVEFT_PYTHON" ]; then
  "$WAVEFT_PYTHON" -c "import peft;assert hasattr(peft,'WaveFTConfig');print('[preflight] waveft env peft',peft.__version__,'OK')" || {
    echo "[error] the WAVEFT_PYTHON environment is broken"; exit 2; }
  RUN_WAVEFT=1
else
  echo "[preflight] WARN: WAVEFT_PYTHON is not set -> the 3 WaveFT tasks are skipped (15/16)"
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
  sleep 20
}

card=0
# ---- Cards for the LoRA grid ----
for lr in 5e-5 1e-4 3e-4; do
  launch "lora_r1_lr${lr}_s42" $card \
    "$PYTHON_EXEC" -u experiments/run.py \
      --config "$CFG/llama3_8b_webnlg_lora_r1_qv_b64.yaml" --seed 42 --lr "$lr" \
      --results_root "$RESULTS_ROOT" --run_tag "${TAG}_lora_r1_lr${lr}_s42" \
      --npu_disable_amp --save_adapter
  card=$((card+1))
done

# ---- Cards for the Fisher grid ----
for lr in 1e-3 5e-3 1e-2; do
  launch "fisher_lr${lr}_s42" $card \
    "$PYTHON_EXEC" -u experiments/run.py \
      --config "$CFG/llama3_8b_webnlg_fisher_topk_426k_b64.yaml" --seed 42 --lr "$lr" \
      --results_root "$RESULTS_ROOT" --run_tag "${TAG}_fisher_lr${lr}_s42" \
      --npu_disable_amp --save_adapter
  card=$((card+1))
done

# ---- Cards for the Vanilla grid ----
for lr in 1e-3 5e-3 1e-2; do
  launch "vanilla_lr${lr}_s42" $card \
    "$PYTHON_EXEC" -u experiments/run.py \
      --config "$CFG/llama3_8b_webnlg_vanilla_426k_b64.yaml" --seed 42 --lr "$lr" \
      --results_root "$RESULTS_ROOT" --run_tag "${TAG}_vanilla_lr${lr}_s42" \
      --npu_disable_amp --save_adapter
  card=$((card+1))
done

# ---- Cards for the WaveFT grid ----
if [ "$RUN_WAVEFT" = "1" ]; then
  for lr in 1e-3 5e-3 1e-2; do
    launch "waveft_lr${lr}_s42" $card \
      "$WAVEFT_PYTHON" -u experiments/run.py \
        --config "$CFG/llama3_8b_webnlg_waveft_426k_b64.yaml" --seed 42 --lr "$lr" \
        --results_root "$RESULTS_ROOT" --run_tag "${TAG}_waveft_lr${lr}_s42" \
        --npu_disable_amp --save_adapter
    card=$((card+1))
  done
else
  card=$((card+3))
fi

# ---- Cards for the LoCA grid (4 points) ----
for lr in 5e-4 1e-3 5e-3 1e-2; do
  launch "loca_lr${lr}_s42" $card \
    "$PYTHON_EXEC" -u experiments/run.py \
      --config "$CFG/llama3_8b_webnlg_loca_426k_b64.yaml" --seed 42 --lr "$lr" \
      --results_root "$RESULTS_ROOT" --run_tag "${TAG}_loca_lr${lr}_s42" \
      --npu_disable_amp --save_adapter
  card=$((card+1))
done

echo
echo "[$TAG] launched ${#PIDS[@]} jobs (WaveFT=$RUN_WAVEFT)"
echo "[$TAG] tracking: tail -f $LOG_DIR/${TAG}_*.log"
echo "[$TAG] progress: grep -l 'DONE in' $LOG_DIR/${TAG}_*.log | wc -l   # expected 16"
echo "[$TAG] real errors: grep -l 'Traceback' $LOG_DIR/${TAG}_*.log | xargs grep -L 'Connection refused'"
echo "[$TAG] memory monitoring: watch for OOM during the first 30 minutes of the first run (first 8B FP32 run)"
fail=0
for i in "${!PIDS[@]}"; do
  wait "${PIDS[$i]}" && echo "[done] ${NAMES[$i]} (npu${CARDS[$i]}) OK" \
    || { echo "[done] ${NAMES[$i]} (npu${CARDS[$i]}) FAILED"; fail=1; }
done

echo
echo "========== Llama-3-8B LR grid summary (seed 42) =========="
"$PYTHON_EXEC" - <<'PY'
import glob, json, os, re
rows = []
for d in glob.glob("results/*llama3_lrgrid_0901*/"):
    m = os.path.join(d, "metrics.json")
    if not os.path.isfile(m):
        continue
    j = json.load(open(m))
    tag = os.path.basename(d.rstrip("/"))
    mo = re.search(r"llama3_lrgrid_0901_(\w+?)_lr([0-9e.\-]+)_s42", tag)
    if not mo:
        continue
    method, lr = mo.groups()
    rows.append((method, lr, j.get("BLEU"), j.get("METEOR"), j.get("ROUGE_L"),
                 j.get("trainable_params"), j.get("time_min"), j.get("peak_mem_gb")))
rows.sort()
print(f"{'method':8} {'lr':7} {'BLEU':>8} {'METEOR':>8} {'ROUGE_L':>8} {'params':>9} {'min':>7} {'GB':>8}")
for r in rows:
    print(f"{r[0]:8} {r[1]:7} {r[2]:>8.3f} {r[3]:>8.2f} {r[4]:>8.2f} {r[5]:>9} {r[6]:>7.1f} {r[7]:>8.3f}")
if rows:
    print("\nSelection (the highest BLEU per method, used for the 3 seeds of wave 2):")
    best = {}
    for r in rows:
        if r[0] not in best or r[2] > best[r[0]][1]:
            best[r[0]] = (r[1], r[2])
    for m_, (lr, b) in sorted(best.items()):
        print(f"  {m_:8} @lr={lr}  BLEU={b:.3f}")
PY
echo "========================================================"
echo "[$TAG] all finished, fail=$fail"
exit $fail
