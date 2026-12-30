#!/usr/bin/env bash
# ============================================================================
# Unified-decoding re-score of the new frequency-domain / DoRA methods on WebNLG
#
# Purpose: use the saved final_adapter.pt files to re-score the following WebNLG runs from the original
# beam=5/no_repeat=2 to beam=1/no_repeat=0:
#   - WaveFT match98k @1e-2 × 3seed
#   - LoCA match98k @1e-2 × 3seed
# - finished GPT-2 DoRA r=1 WebNLG grid runs (discovered automatically)
#
# Training is not rerun; eval only. The run directories carry TAG=webnlg_b1nr0_eval0904.
# Targets without final_adapter.pt (currently mainly DoRA lr 2e-4/5e-4 seed 44) are skipped automatically;
# after the training is completed, the script can be run again, and finished evaluations are skipped (checked via metrics.json).
# ============================================================================
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
PYTHON_EXEC=${PYTHON_EXEC:-/usr/local/bin/python}
# WaveFT must use PEFT 0.18.1 from the isolated venv (the system peft 0.13.2 has no WaveFTConfig,
# which triggers the ImportError guard in baselines/waveft.py).
WAVEFT_PYTHON=${WAVEFT_PYTHON:-$ROOT/.venv_waveft/bin/python}
RESULTS_ROOT=${RESULTS_ROOT:-results}
LOG_DIR=$RESULTS_ROOT/_wave_logs
TAG=webnlg_b1nr0_eval0904
mkdir -p "$LOG_DIR"

CFG_DIR=experiments/configs/_gaussian_es
CFG_WAVEFT="$CFG_DIR/gpt2_medium_webnlg_waveft_match98k_b64.yaml"
CFG_LOCA="$CFG_DIR/gpt2_medium_webnlg_loca_match98k_b64.yaml"
CFG_DORA="$CFG_DIR/gpt2_medium_webnlg_dora_r1_match98k_b64_10e.yaml"

echo "===== preflight ====="
for cfg in "$CFG_WAVEFT" "$CFG_LOCA" "$CFG_DORA"; do
  [ -f "$cfg" ] || { echo "[preflight] missing config: $cfg"; exit 2; }
done
"$PYTHON_EXEC" -c "import torch,torch_npu;print('[preflight] sys ok, npu',torch.npu.is_available())" || exit 2
if [ ! -x "$WAVEFT_PYTHON" ]; then
  echo "[error] the isolated WaveFT environment is not available: $WAVEFT_PYTHON"
  echo "        first run bash scripts/setup_waveft_env.sh, or export WAVEFT_PYTHON=<python with peft 0.18.1>"
  exit 2
fi
"$WAVEFT_PYTHON" -c "import peft;assert hasattr(peft,'WaveFTConfig');print('[preflight] waveft env peft',peft.__version__,'OK')" || exit 2
echo "===== preflight done ====="
echo

declare -a PIDS=() NAMES=() CARDS=()
launch_eval() {
  local pyexec="$1" cfg="$2" seed="$3" adapter="$4" card="$5" method="$6" lr="$7"
  local name="${method}_${lr}_s${seed}"
  local log="$LOG_DIR/${TAG}_${name}_npu${card}.log"
  if [ ! -f "$adapter" ]; then
    echo "[skip] $name missing adapter: $adapter"
    return 0
  fi
  # Finished evaluations are skipped directly, so the script can be restarted.
  if ls "$RESULTS_ROOT"/*"__${TAG}_${name}"/metrics.json >/dev/null 2>&1; then
    echo "[skip] $name already has evaluation results"
    return 0
  fi
  echo "[launch] $name -> NPU $card ($pyexec)"
  ASCEND_RT_VISIBLE_DEVICES=$card ACCELERATE_MIXED_PRECISION=no \
    nohup "$pyexec" -u experiments/run.py \
      --config "$cfg" --seed "$seed" \
      --load_adapter_path "$adapter" --eval_only \
      --num_beams 1 --no_repeat_ngram_size 0 \
      --results_root "$RESULTS_ROOT" --run_tag "${TAG}_${name}" \
      --npu_disable_amp > "$log" 2>&1 &
  PIDS+=("$!"); NAMES+=("$name"); CARDS+=("$card")
  sleep 15
}

find_adapter() {
  local pattern="$1"
  local d
  d=$(ls -dt $RESULTS_ROOT/$pattern 2>/dev/null | head -1 || true)
  [ -n "$d" ] && [ -f "$d/final_adapter.pt" ] && echo "$d/final_adapter.pt"
}

# Example card assignment; adjust to the cards that are free on your machine.
# ---- WaveFT: 3 seeds (requires PEFT 0.18.1 from the isolated venv) ----
a=$(find_adapter 'WAVEFT_98K_B64_gpt2_medium_webnlg_seed42__*lrgrid_loca_waveft_0830_waveft_match98k_lr1e-2'); launch_eval "$WAVEFT_PYTHON" "$CFG_WAVEFT" 42 "$a" 2 waveft lr1e-2
a=$(find_adapter 'WAVEFT_98K_B64_gpt2_medium_webnlg_seed43__*3seed_loca_waveft_0831_waveft_match98k_lr1e-2_s43'); launch_eval "$WAVEFT_PYTHON" "$CFG_WAVEFT" 43 "$a" 9 waveft lr1e-2
a=$(find_adapter 'WAVEFT_98K_B64_gpt2_medium_webnlg_seed44__*3seed_loca_waveft_0831_waveft_match98k_lr1e-2_s44'); launch_eval "$WAVEFT_PYTHON" "$CFG_WAVEFT" 44 "$a" 10 waveft lr1e-2

# ---- LoCA: 3 seeds (the re-implementation of this repository; the system python works) ----
a=$(find_adapter 'LOCA_98K_B64_gpt2_medium_webnlg_seed42__*3seed_loca_waveft_0831_loca_match98k_lr1e-2_s42'); launch_eval "$PYTHON_EXEC" "$CFG_LOCA" 42 "$a" 11 loca lr1e-2
a=$(find_adapter 'LOCA_98K_B64_gpt2_medium_webnlg_seed43__*loca_match98k_1e2_seeds4344_0831_loca_match98k_lr1e-2_s43'); launch_eval "$PYTHON_EXEC" "$CFG_LOCA" 43 "$a" 12 loca lr1e-2
a=$(find_adapter 'LOCA_98K_B64_gpt2_medium_webnlg_seed44__*loca_match98k_1e2_seeds4344_0831_loca_match98k_lr1e-2_s44'); launch_eval "$PYTHON_EXEC" "$CFG_LOCA" 44 "$a" 15 loca lr1e-2

# ---- DoRA WebNLG: automatically covers the currently finished grid runs (system python) ----
card_cycle=(2 9 10 11 12 15)
ci=0
for lr in 1e-4 2e-4 5e-4; do
  for seed in 42 43 44; do
    a=$(find_adapter "WEBNLG_DORA_R1_98K_B64_10E_gpt2_medium_seed${seed}__*gpt2_dora98k_0904_webnlg_dora_lr${lr}_s${seed}")
    launch_eval "$PYTHON_EXEC" "$CFG_DORA" "$seed" "$a" "${card_cycle[$ci]}" dora "lr${lr}"
    ci=$(( (ci + 1) % ${#card_cycle[@]} ))
  done
done

fail=0
for i in "${!PIDS[@]}"; do
  wait "${PIDS[$i]}" && echo "[done] ${NAMES[$i]} (npu${CARDS[$i]}) OK" \
    || { echo "[done] ${NAMES[$i]} (npu${CARDS[$i]}) FAILED"; fail=1; }
done

echo
echo "========== WebNLG unified-decoding re-score summary (beam 1 / no-repeat 0) =========="
"$PYTHON_EXEC" - <<'PY'
import glob, json, os, re
from collections import defaultdict
import statistics as st
grid=defaultdict(dict)
for d in glob.glob('results/*__webnlg_b1nr0_eval0904_*/'):
    m=os.path.join(d,'metrics.json')
    if not os.path.isfile(m):
        continue
    j=json.load(open(m)); tag=os.path.basename(d.rstrip('/')).split('__')[-1]
    mo=re.match(r'(waveft|loca|dora)_lr([0-9e.\-]+)_s(\d+)$',tag)
    if not mo: continue
    grid[(mo.group(1),mo.group(2))][int(mo.group(3))]=j
for method in ('waveft','loca','dora'):
    print(f'--- {method} ---')
    for (m,lr),rows in sorted(grid.items()):
        if m!=method: continue
        vals=[rows[s]['BLEU'] for s in sorted(rows)]
        detail=' '.join(f's{s}={rows[s]["BLEU"]:.3f}' for s in sorted(rows))
        if len(rows)==3:
            print(f'lr={lr:>5}: BLEU={st.mean(vals):.3f}±{st.stdev(vals):.3f}  {detail}')
        else:
            print(f'lr={lr:>5}: n={len(rows)}  {detail}')
PY
echo "================================================================"
echo "[$TAG] finished, fail=$fail"
exit $fail
