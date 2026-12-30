#!/usr/bin/env bash
# ============================================================================
# eval-only re-score of the Llama Fisher/Vanilla grid
#
# Background: the 6 grid runs (3 fisher + 3 vanilla) crashed with OOM in the eval stage after training
# (residual optimizer/activation memory of the training process + dense ifft2 reconstruction of 224 matrices exceeding 60GB).
# All final_adapter.pt files were saved, so an eval-only re-score in a separate process works
# (no residual optimizer state; about 35GB of memory, safe; the eval-only path was already verified on GPT-2).
#
# 6 runs x eval (beam 1 / no-repeat 2, the unified setting of the Llama matrix), one per card;
#   fisher  lr{1e-3,5e-3,1e-2} s42 -> NPU 0/1/2
#   vanilla lr{1e-3,5e-3,1e-2} s42 -> NPU 9/10/11
# about 1-1.5h expected (conservative eval_batch of 4).
#
# Afterwards launch_llama3_wave3_fisher_vanilla_20260905.sh can add seeds at the selected rates.
#
# Launch (with nohup, to survive disconnects):
#   nohup bash scripts/eval_llama3_fishvan_20260905.sh > results/_wave_logs/llama_fisheval_launcher.log 2>&1 & disown
# ============================================================================
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
PYTHON_EXEC=${PYTHON_EXEC:-/usr/local/bin/python}
RESULTS_ROOT=${RESULTS_ROOT:-results}
LOG_DIR=$RESULTS_ROOT/_wave_logs
CFG=experiments/configs/_llama3_8b
TAG=llama3_fisheval_0905
mkdir -p "$LOG_DIR"

echo "===== preflight ====="
"$PYTHON_EXEC" -c "import torch,torch_npu;print('[preflight] sys ok, npu',torch.npu.is_available())" || exit 2
echo "===== preflight done ====="
echo

declare -a PIDS=() NAMES=() CARDS=()
launch_eval() {
  local method="$1" lr="$2" seed="$3" card="$4" cfgname="$5" eb="$6"
  local name="${method}_lr${lr}_s${seed}"
  # Find the adapter of the corresponding training run
  local d a
  d=$(ls -dt $RESULTS_ROOT/LLAMA3_*_webnlg_seed${seed}__*llama3_lrgrid_0901_${method}_lr${lr}_s${seed} 2>/dev/null | head -1 || true)
  a="$d/final_adapter.pt"
  if [ -z "$d" ] || [ ! -f "$a" ]; then
    echo "[skip] $name missing adapter ($a)"
    return 0
  fi
  if ls "$RESULTS_ROOT"/*"__${TAG}_${name}"/metrics.json >/dev/null 2>&1; then
    echo "[skip] $name already has evaluation results"
    return 0
  fi
  local log="$LOG_DIR/${TAG}_${name}_npu${card}.log"
  echo "[launch] $name -> NPU $card (eval_batch=$eb)"
  ASCEND_RT_VISIBLE_DEVICES=$card ACCELERATE_MIXED_PRECISION=no \
    nohup "$PYTHON_EXEC" -u experiments/run.py \
      --config "$CFG/$cfgname" --seed "$seed" \
      --load_adapter_path "$a" --eval_only \
      --num_beams 1 --no_repeat_ngram_size 2 \
      --results_root "$RESULTS_ROOT" --run_tag "${TAG}_${name}" \
      --npu_disable_amp > "$log" 2>&1 &
  PIDS+=("$!"); NAMES+=("$name"); CARDS+=("$card")
  sleep 20
}

# ---- Fisher：NPU 0/1/2 ----
launch_eval fisher  1e-3 42 0 llama3_8b_webnlg_fisher_topk_426k_b64.yaml 4
launch_eval fisher  5e-3 42 1 llama3_8b_webnlg_fisher_topk_426k_b64.yaml 4
launch_eval fisher  1e-2 42 2 llama3_8b_webnlg_fisher_topk_426k_b64.yaml 4
# ---- Vanilla：NPU 9/10/11 ----
launch_eval vanilla 1e-3 42 9 llama3_8b_webnlg_vanilla_426k_b64.yaml 4
launch_eval vanilla 5e-3 42 10 llama3_8b_webnlg_vanilla_426k_b64.yaml 4
launch_eval vanilla 1e-2 42 11 llama3_8b_webnlg_vanilla_426k_b64.yaml 4

fail=0
for i in "${!PIDS[@]}"; do
  wait "${PIDS[$i]}" && echo "[done] ${NAMES[$i]} (npu${CARDS[$i]}) OK" \
    || { echo "[done] ${NAMES[$i]} (npu${CARDS[$i]}) FAILED"; fail=1; }
done

echo
echo "========== Fisher/Vanilla Llama grid re-score summary (beam1/nr2) =========="
"$PYTHON_EXEC" - <<'PY'
import glob, json, os, re
rows = []
for d in glob.glob('results/*llama3_fisheval_0905_*/'):
    m = os.path.join(d, 'metrics.json')
    if not os.path.isfile(m): continue
    j = json.load(open(m))
    tag = os.path.basename(d.rstrip('/')).split('__')[-1]
    mo = re.match(r'(fisher|vanilla)_lr([0-9e.\-]+)_s42$', tag)
    if not mo: continue
    rows.append((mo.group(1), mo.group(2), j))
for method in ('fisher', 'vanilla'):
    print(f'--- {method} ---')
    best = (None, -1)
    for m, lr, j in sorted([r for r in rows if r[0] == method], key=lambda x: float(x[1])):
        print(f'lr={lr:>5}: BLEU={j["BLEU"]:7.3f} CIDEr={j["CIDEr"]:.3f} METEOR={j["METEOR"]:.2f} '
              f'TER={j["TER"]:.2f} eval={j.get("eval_phase_min",0):.0f}min')
        if j['BLEU'] > best[1]: best = (lr, j['BLEU'])
    if best[0]:
        print(f'[best] {method} lr={best[0]} (BLEU={best[1]:.3f}) -- use this lr to add seeds in wave3')
print('(reference: LoRA 29.884 | DoRA 29.932 | LoCA 29.018 | WaveFT s42 29.939)')
PY
echo "=================================================================="
echo "[$TAG] finished, fail=$fail"
exit $fail
