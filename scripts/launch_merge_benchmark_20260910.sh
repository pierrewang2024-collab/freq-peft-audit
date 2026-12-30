#!/usr/bin/env bash
# ============================================================================
# Merged-vs-unmerged inference benchmark (Llama-3-8B on the full WebNLG validation set)
#
# Existing unmerged points (eval_phase_min, from the training runs):
# LoRA   8.53min (dynamic peft branch)
# DoRA  14.03min (dynamic branch + magnitude decomposition)
# WaveFT 232.07min (wavelet reconstruction at every step, the slowest)
# Fisher   ~8min (re-scored after the pre-eval merge fix, so already in the merged setting)
# This script adds the merged points: with the --merge_before_eval switch (added to run.py), the adapter is merged into the
# base weights and the forward pass is a plain GEMM. The merged BLEU should be mathematically equivalent to the unmerged one (a free correctness check).
#
# Card assignment: adjust to the cards that are free on your machine. WaveFT uses the python of the isolated venv. One eval-only run per method.
# Expected: LoRA/DoRA ~10 min, WaveFT ~10-30 min (after the merge it should be markedly faster than 232 min, which is exactly
# the quantity to be measured).
#
# Launch:
#   nohup bash scripts/launch_merge_benchmark_20260910.sh > results/_wave_logs/merge_bench_launcher.log 2>&1 & disown
# ============================================================================
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
PYTHON_EXEC=${PYTHON_EXEC:-/usr/local/bin/python}
WAVEFT_PYTHON=${WAVEFT_PYTHON:-$ROOT/.venv_waveft/bin/python}
RESULTS_ROOT=${RESULTS_ROOT:-results}
LOG_DIR=$RESULTS_ROOT/_wave_logs
CFG=experiments/configs/_llama3_8b
TAG=merge_bench_0910
mkdir -p "$LOG_DIR"

echo "===== preflight ====="
"$PYTHON_EXEC" -c "import torch,torch_npu;print('[preflight] sys ok, npu',torch.npu.is_available())" || exit 2
[ -x "$WAVEFT_PYTHON" ] || { echo "[error] WaveFT venv missing: $WAVEFT_PYTHON"; exit 2; }
echo "===== preflight done ====="
echo

find_adapter() {  # $1 = glob pattern
  local d; d=$(ls -dt $RESULTS_ROOT/$1 2>/dev/null | head -1 || true)
  [ -n "$d" ] && [ -f "$d/final_adapter.pt" ] && echo "$d/final_adapter.pt"
}

declare -a PIDS=() NAMES=()
launch_bench() {  # $1=python $2=config $3=adapter $4=name $5=card
  local pyexec="$1" cfg="$2" adapter="$3" name="$4" card="$5"
  if [ ! -f "$adapter" ]; then echo "[skip] $name missing adapter: $adapter"; return 0; fi
  if ls "$RESULTS_ROOT"/*"__${TAG}_${name}"/metrics.json >/dev/null 2>&1; then
    echo "[skip] $name already finished"; return 0
  fi
  local log="$LOG_DIR/${TAG}_${name}_npu${card}.log"
  echo "[launch] $name (merged) -> NPU $card"
  ASCEND_RT_VISIBLE_DEVICES=$card ACCELERATE_MIXED_PRECISION=no \
    nohup "$pyexec" -u experiments/run.py \
      --config "$cfg" --seed 42 \
      --load_adapter_path "$adapter" --eval_only --merge_before_eval \
      --num_beams 1 --no_repeat_ngram_size 2 \
      --results_root "$RESULTS_ROOT" --run_tag "${TAG}_${name}" \
      --npu_disable_amp > "$log" 2>&1 &
  PIDS+=("$!"); NAMES+=("$name")
  sleep 20
}

a=$(find_adapter 'LLAMA3_LORA_R1_426K_*__llama3_lrgrid_0901_lora_r1_lr3e-4_s42')
launch_bench "$PYTHON_EXEC"  "$CFG/llama3_8b_webnlg_lora_r1_qv_b64.yaml" "$a" lora_merged 0

a=$(find_adapter 'LLAMA3_DORA_R1_426K_*__llama3_dora_0903_dora_r1_lr3e-4_s42')
launch_bench "$PYTHON_EXEC"  "$CFG/llama3_8b_webnlg_dora_r1_qv_b64.yaml" "$a" dora_merged 1

a=$(find_adapter 'LLAMA3_WAVEFT426K_*__llama3_lrgrid_0901_waveft_lr5e-3_s42')
launch_bench "$WAVEFT_PYTHON" "$CFG/llama3_8b_webnlg_waveft_426k_b64.yaml" "$a" waveft_merged 2

fail=0
for i in "${!PIDS[@]}"; do
  wait "${PIDS[$i]}" && echo "[done] ${NAMES[$i]} OK" || { echo "[done] ${NAMES[$i]} FAILED"; fail=1; }
done

echo
echo "===== merged vs unmerged summary (Llama-3-8B WebNLG, 1667 examples, beam1/nr2) ====="
"$PYTHON_EXEC" - <<'PY'
import glob, json, os
UNMERGED = {"LoRA": (8.53, 29.961), "DoRA": (14.03, 30.031), "WaveFT": (232.07, 29.939),
            "Fisher(merged by fix)": (8.0, 29.519)}
print(f"{'method':24s} {'unmerged(min)':>14s} {'merged(min)':>12s} {'speedup':>8s} {'BLEU unmerged':>14s} {'BLEU merged':>13s} {'dBLEU':>8s}")
name_map = {"lora_merged": "LoRA", "dora_merged": "DoRA", "waveft_merged": "WaveFT"}
for tag, disp in name_map.items():
    hits = glob.glob(f"results/*__merge_bench_0910_{tag}/metrics.json")
    if not hits:
        print(f"{disp:24s} {'-':>14s} pending")
        continue
    j = json.load(open(hits[0]))
    m = j.get("eval_phase_min", 0)
    u, bu = UNMERGED[disp]
    bm = j["BLEU"]
    print(f"{disp:24s} {u:14.2f} {m:12.2f} {u/m:7.1f}x {bu:14.3f} {bm:13.3f} {bm-bu:+8.3f}")
print(f"{'Fisher(merged by fix)':24s} {'—':>14s} {8.0:12.2f} {'—':>8s} {'—':>14s} {29.519:13.3f}")
PY
echo "====================================================================="
echo "[$TAG] finished, fail=$fail"
exit $fail
