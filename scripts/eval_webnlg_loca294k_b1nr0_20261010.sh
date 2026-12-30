#!/usr/bin/env bash
# ============================================================================
# WebNLG re-score of LoCA spectrum-matched (294,912 parameters, n_freq=1024, lr 1e-3, 3 seeds)
#
# Purpose: the 19.16-vs-20.97 comparison behind the statement about tripling the budget
# was measured under beam 5 / no-repeat 2, which differs from the WebNLG protocol (greedy b1/nr0).
# This script re-scores the three spectrum-matched checkpoints under the protocol decoding b1/nr0.
# The 98K end of the comparison already has an in-protocol number: LoCA-98K greedy = 22.957±1.332 (22.96 in the main table).
#
# Eval only, no retraining. LoCA is the self-contained re-implementation of this repository and runs with the system python (PEFT 0.13.2).
# max_new_tokens=48 / eval_batch_size=4 are inherited from _base, as in the other re-scores.
#
# Usage (from the repository root):
# bash scripts/eval_webnlg_loca294k_b1nr0_20261010.sh                 # main task: b1/nr0
# MODE=sanity bash scripts/eval_webnlg_loca294k_b1nr0_20261010.sh     # b5/nr2 replay check
# CARDS="0 1 2" bash scripts/eval_webnlg_loca294k_b1nr0_20261010.sh   # choose the NPU cards
# sanity mode should reproduce the old b5/nr2 values 19.510/18.756/19.226 digit for digit, which confirms that the adapters are loaded correctly.
# Finished evaluations (per metrics.json) are skipped automatically, so the script can be restarted.
# ============================================================================
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
PYTHON_EXEC=${PYTHON_EXEC:-/usr/local/bin/python}
RESULTS_ROOT=${RESULTS_ROOT:-results}
LOG_DIR=$RESULTS_ROOT/_wave_logs
MODE=${MODE:-b1nr0}
read -r -a CARD_LIST <<< "${CARDS:-0 1 2}"
mkdir -p "$LOG_DIR"

case "$MODE" in
  b1nr0)  BEAMS=1; NR=0; TAG=webnlg_b1nr0_eval1010_loca294k ;;
  sanity) BEAMS=5; NR=2; TAG=webnlg_b5nr2_sanity1010_loca294k ;;
  *) echo "[error] MODE must be b1nr0 or sanity"; exit 2 ;;
esac

CFG=experiments/configs/_gaussian_es/gpt2_medium_webnlg_loca_specmatch_b64.yaml
declare -A SRC=(
  [42]="LOCA_SPECMATCH_B64_gpt2_medium_webnlg_seed42__20260831-131407__dd0d71__lrgrid_loca_waveft_0830_loca_specmatch_lr1e-3"
  [43]="LOCA_SPECMATCH_B64_gpt2_medium_webnlg_seed43__20260831-151624__dd0d71__3seed_loca_waveft_0831_loca_specmatch_lr1e-3_s43"
  [44]="LOCA_SPECMATCH_B64_gpt2_medium_webnlg_seed44__20260831-151636__dd0d71__3seed_loca_waveft_0831_loca_specmatch_lr1e-3_s44"
)

echo "===== preflight (MODE=$MODE, b$BEAMS/nr$NR) ====="
[ -f "$CFG" ] || { echo "[preflight] missing config: $CFG"; exit 2; }
"$PYTHON_EXEC" -c "import torch,torch_npu;print('[preflight] npu',torch.npu.is_available())" || exit 2

declare -a PIDS=() NAMES=()
i=0
for seed in 42 43 44; do
  adapter="$RESULTS_ROOT/${SRC[$seed]}/final_adapter.pt"
  name="loca_specmatch_lr1e-3_s${seed}"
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
echo "========== LoCA spectrum-matched (294K) WebNLG re-score summary ($TAG) =========="
TAG="$TAG" RESULTS_ROOT="$RESULTS_ROOT" "$PYTHON_EXEC" - <<'PY'
import glob, json, os, statistics as st
tag, root = os.environ["TAG"], os.environ["RESULTS_ROOT"]
rows = {}
for d in sorted(glob.glob(f"{root}/*__{tag}_loca_specmatch_lr1e-3_s*/")):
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
    print("Reference: LoCA-98K greedy (b1/nr0) = 22.957±1.332; spectrum-matched old value b5/nr2 = 19.164±0.381")
PY
echo "[$TAG] finished, fail=$fail"
exit $fail
