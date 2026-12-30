#!/usr/bin/env bash
# ============================================================================
# beam5/no-repeat2 re-score of GPT-2-Medium LoRA r1 on WebNLG (98K, lr 5e-4, 3 seeds)
#
# Purpose: complete the 2x2 matrix of the decoding audit (LoRA/WaveFT x greedy/beam), which addresses
# the question whether the ranking reversal comes from a cross-protocol comparison. The decoding-audit table of the paper already has
# b5/nr2 vs. b1/nr0 for WaveFT/DoRA/LoCA but lacks the b5/nr2 column of LoRA.
#
# Eval only, no retraining. Loads the three checkpoints that correspond to the 36.29 BLEU of the main table.
# Decoding is identical to the b5/nr2 column of WaveFT/DoRA/LoCA: num_beams=5,
# no_repeat_ngram_size=2, max_new_tokens=48, eval_batch_size=4 (inherited from _base.yaml).
#
# Usage (from the repository root):
# bash scripts/eval_webnlg_lora_b5nr2_20261010.sh                # b5/nr2 re-score
# MODE=sanity bash scripts/eval_webnlg_lora_b5nr2_20261010.sh    # b1/nr0 replay check
# CARDS="0 1 2" bash scripts/eval_webnlg_lora_b5nr2_20261010.sh  # choose the NPU cards
# sanity mode should reproduce 36.523/36.014/36.323 digit for digit, which confirms that the adapters are loaded correctly.
# Finished evaluations (per metrics.json) are skipped automatically, so the script can be restarted.
# ============================================================================
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
PYTHON_EXEC=${PYTHON_EXEC:-/usr/local/bin/python}  # LoRA uses the system PEFT 0.13.2; do not use the WaveFT venv
RESULTS_ROOT=${RESULTS_ROOT:-results}
LOG_DIR=$RESULTS_ROOT/_wave_logs
MODE=${MODE:-b5nr2}
read -r -a CARD_LIST <<< "${CARDS:-0 1 2}"
mkdir -p "$LOG_DIR"

case "$MODE" in
  b5nr2)  BEAMS=5; NR=2; TAG=webnlg_b5nr2_eval1010 ;;
  sanity) BEAMS=1; NR=0; TAG=webnlg_b1nr0_sanity1010 ;;
  *) echo "[error] MODE must be b5nr2 or sanity"; exit 2 ;;
esac

CFG=experiments/configs/_gaussian_es/gpt2_medium_webnlg_lora_r1_match98k_lr5e4_b64_10e.yaml
declare -A SRC=(
  [42]="LORA_R1_98K_LR5E4_B64_10E_gpt2_medium_webnlg_seed42__20260826-150055__3e981e__matched98k_lora_r1_lr5e4_s42"
  [43]="LORA_R1_98K_LR5E4_B64_10E_gpt2_medium_webnlg_seed43__20260826-165020__3e981e__completion0826_lora_r1_lr5e4_s43"
  [44]="LORA_R1_98K_LR5E4_B64_10E_gpt2_medium_webnlg_seed44__20260826-165035__3e981e__completion0826_lora_r1_lr5e4_s44"
)

echo "===== preflight (MODE=$MODE, b$BEAMS/nr$NR) ====="
[ -f "$CFG" ] || { echo "[preflight] missing config: $CFG"; exit 2; }
"$PYTHON_EXEC" -c "import torch,torch_npu,peft;print('[preflight] npu',torch.npu.is_available(),'peft',peft.__version__)" || exit 2

declare -a PIDS=() NAMES=()
i=0
for seed in 42 43 44; do
  adapter="$RESULTS_ROOT/${SRC[$seed]}/final_adapter.pt"
  name="lora_lr5e-4_s${seed}"
  card=${CARD_LIST[$(( i % ${#CARD_LIST[@]} ))]}; i=$((i + 1))
  [ -f "$adapter" ] || { echo "[skip] $name missing adapter: $adapter"; continue; }
  if ls "$RESULTS_ROOT"/*"__${TAG}_${name}"/metrics.json >/dev/null 2>&1; then
    echo "[skip] $name already has evaluation results"; continue
  fi
  log="$LOG_DIR/${TAG}_${name}_npu${card}.log"
  echo "[launch] $name -> NPU $card, log $log"
  ASCEND_RT_VISIBLE_DEVICES=$card ACCELERATE_MIXED_PRECISION=no \
    nohup "$PYTHON_EXEC" -u experiments/run.py \
      --config "$CFG" --seed "$seed" \
      --load_adapter_path "$adapter" --eval_only \
      --num_beams "$BEAMS" --no_repeat_ngram_size "$NR" \
      --results_root "$RESULTS_ROOT" --run_tag "${TAG}_${name}" \
      --npu_disable_amp > "$log" 2>&1 &
  PIDS+=("$!"); NAMES+=("$name")
  sleep 15
done

fail=0
for k in "${!PIDS[@]}"; do
  wait "${PIDS[$k]}" && echo "[done] ${NAMES[$k]} OK" || { echo "[done] ${NAMES[$k]} FAILED"; fail=1; }
done

echo
echo "========== LoRA r1 WebNLG re-score summary ($TAG) =========="
TAG="$TAG" RESULTS_ROOT="$RESULTS_ROOT" "$PYTHON_EXEC" - <<'PY'
import glob, json, os, statistics as st
tag, root = os.environ["TAG"], os.environ["RESULTS_ROOT"]
rows = {}
for d in sorted(glob.glob(f"{root}/*__{tag}_lora_lr5e-4_s*/")):
    m, snap = os.path.join(d, "metrics.json"), os.path.join(d, "config_snapshot.json")
    if not os.path.isfile(m):
        continue
    rt = json.load(open(snap)).get("resolved_runtime", {}) if os.path.isfile(snap) else {}
    seed = int(d.rstrip("/").rsplit("_s", 1)[-1])
    rows[seed] = (json.load(open(m)), rt.get("num_beams"), rt.get("no_repeat_ngram_size"))
for s, (j, b, nr) in sorted(rows.items()):
    print(f"s{s}: b{b}/nr{nr}  " + "  ".join(f"{k}={j[k]:.3f}" for k in ("BLEU","METEOR","ROUGE_L","CIDEr","TER")))
if len(rows) == 3:
    for k in ("BLEU","METEOR","ROUGE_L","CIDEr","TER"):
        v = [rows[s][0][k] for s in sorted(rows)]
        print(f"{k:8s} mean={st.mean(v):.3f} sd={st.stdev(v):.3f}")
    print("Reference: WaveFT b5/nr2 = 30.556±0.321, LoRA b1/nr0 = 36.287±0.256")
PY
echo "[$TAG] finished, fail=$fail"
exit $fail
