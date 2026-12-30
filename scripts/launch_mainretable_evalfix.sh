#!/usr/bin/env bash
# Purpose: after the fix of the multi-reference BLEU/TER computation in eval_runner.py, the WebNLG_FISH96K_s42 check point dropped from 45.64 to 26.67
# (far beyond the 1-point tolerance, with empty_preds=0, which shows that the bug did not only affect empty predictions but systematically changed the BLEU/TER of the whole main table
# through the way variable-length references were padded).
# Conclusion: all entries of the 24K/48K/96K/192K main table (Vanilla/Fisher/RandomUniform x 3 seeds) must be retrained and re-evaluated
# with the fixed eval_runner (the training logic is unchanged, but the historical runs did not use
# --save_adapter, so a re-evaluation alone is impossible and they have to be rerun).
# All runs here use --save_adapter, so that future eval fixes only require re-evaluation.
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
PYTHON_EXEC=${PYTHON_EXEC:-/usr/local/bin/python}
RESULTS_ROOT=${RESULTS_ROOT:-results}
LOG_DIR=$RESULTS_ROOT/_wave_logs
GES=experiments/configs/_gaussian_es
mkdir -p "$LOG_DIR"

"$PYTHON_EXEC" - <<'PY' || exit 2
import datasets, torch, transformers, torch_npu
print("[preflight]", __import__("sys").executable, datasets.__version__, torch.npu.is_available())
PY

TAG="evalfix_main"
CARDS=(0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15)

# 36 core tasks: {van,fish,run} x {24k,48k,96k,192k} x {42,43,44}
JOBS=(
  "van24k_s42|$GES/gpt2_medium_webnlg_vanilla_24k_b64.yaml|42"
  "van24k_s43|$GES/gpt2_medium_webnlg_vanilla_24k_b64.yaml|43"
  "van24k_s44|$GES/gpt2_medium_webnlg_vanilla_24k_b64.yaml|44"
  "fish24k_s42|$GES/gpt2_medium_webnlg_fisher_topk_24k_b64.yaml|42"
  "fish24k_s43|$GES/gpt2_medium_webnlg_fisher_topk_24k_b64.yaml|43"
  "fish24k_s44|$GES/gpt2_medium_webnlg_fisher_topk_24k_b64.yaml|44"
  "run24k_s42|$GES/gpt2_medium_webnlg_random_uniform_24k_b64.yaml|42"
  "run24k_s43|$GES/gpt2_medium_webnlg_random_uniform_24k_b64.yaml|43"
  "run24k_s44|$GES/gpt2_medium_webnlg_random_uniform_24k_b64.yaml|44"
  "van48k_s42|$GES/gpt2_medium_webnlg_vanilla_48k_b64.yaml|42"
  "van48k_s43|$GES/gpt2_medium_webnlg_vanilla_48k_b64.yaml|43"
  "van48k_s44|$GES/gpt2_medium_webnlg_vanilla_48k_b64.yaml|44"
  "fish48k_s42|$GES/gpt2_medium_webnlg_fisher_topk_48k_b64.yaml|42"
  "fish48k_s43|$GES/gpt2_medium_webnlg_fisher_topk_48k_b64.yaml|43"
  "fish48k_s44|$GES/gpt2_medium_webnlg_fisher_topk_48k_b64.yaml|44"
  "run48k_s42|$GES/gpt2_medium_webnlg_random_uniform_48k_b64.yaml|42"
  "run48k_s43|$GES/gpt2_medium_webnlg_random_uniform_48k_b64.yaml|43"
  "run48k_s44|$GES/gpt2_medium_webnlg_random_uniform_48k_b64.yaml|44"
  "van96k_s42|$GES/gpt2_medium_webnlg_vanilla_96k_b64.yaml|42"
  "van96k_s43|$GES/gpt2_medium_webnlg_vanilla_96k_b64.yaml|43"
  "van96k_s44|$GES/gpt2_medium_webnlg_vanilla_96k_b64.yaml|44"
  "fish96k_s42|$GES/gpt2_medium_webnlg_fisher_topk_96k_b64.yaml|42"
  "fish96k_s43|$GES/gpt2_medium_webnlg_fisher_topk_96k_b64.yaml|43"
  "fish96k_s44|$GES/gpt2_medium_webnlg_fisher_topk_96k_b64.yaml|44"
  "run96k_s42|$GES/gpt2_medium_webnlg_random_uniform_96k_b64.yaml|42"
  "run96k_s43|$GES/gpt2_medium_webnlg_random_uniform_96k_b64.yaml|43"
  "run96k_s44|$GES/gpt2_medium_webnlg_random_uniform_96k_b64.yaml|44"
  "van192k_s42|$GES/gpt2_medium_webnlg_vanilla_192k_b64.yaml|42"
  "van192k_s43|$GES/gpt2_medium_webnlg_vanilla_192k_b64.yaml|43"
  "van192k_s44|$GES/gpt2_medium_webnlg_vanilla_192k_b64.yaml|44"
  "fish192k_s42|$GES/gpt2_medium_webnlg_fisher_topk_192k_b64.yaml|42"
  "fish192k_s43|$GES/gpt2_medium_webnlg_fisher_topk_192k_b64.yaml|43"
  "fish192k_s44|$GES/gpt2_medium_webnlg_fisher_topk_192k_b64.yaml|44"
  "run192k_s42|$GES/gpt2_medium_webnlg_random_uniform_192k_b64.yaml|42"
  "run192k_s43|$GES/gpt2_medium_webnlg_random_uniform_192k_b64.yaml|43"
  "run192k_s44|$GES/gpt2_medium_webnlg_random_uniform_192k_b64.yaml|44"
)

n_cards=${#CARDS[@]}
n_jobs=${#JOBS[@]}
n_batches=$(( (n_jobs + n_cards - 1) / n_cards ))
echo "[plan] $n_jobs jobs, $n_cards cards, $n_batches batches"

overall_fail=0
for ((b=0; b<n_batches; b++)); do
  start=$((b * n_cards))
  end=$((start + n_cards))
  [ $end -gt $n_jobs ] && end=$n_jobs
  echo "=== batch $((b+1))/$n_batches: jobs[$start:$end) ==="
  declare -a PIDS=() NAMES=()
  ci=0
  for ((j=start; j<end; j++)); do
    IFS='|' read -r name config seed <<< "${JOBS[$j]}"
    card=${CARDS[$ci]}
    log="$LOG_DIR/${TAG}_${name}_npu${card}.log"
    echo "[launch] $name -> NPU $card  log=$log"
    ASCEND_RT_VISIBLE_DEVICES=$card ACCELERATE_MIXED_PRECISION=no \
      nohup "$PYTHON_EXEC" experiments/run.py \
        --config "$config" --seed "$seed" --results_root "$RESULTS_ROOT" \
        --run_tag "${TAG}_${name}" \
        --num_beams 1 --no_repeat_ngram_size 0 --npu_disable_amp --save_adapter \
        > "$log" 2>&1 &
    PIDS+=("$!"); NAMES+=("$name")
    ci=$((ci+1))
    sleep 20
  done
  for i in "${!PIDS[@]}"; do
    wait "${PIDS[$i]}" && echo "[done] ${NAMES[$i]} OK" || { echo "[done] ${NAMES[$i]} FAILED"; overall_fail=1; }
  done
  unset PIDS NAMES
done

echo "[evalfix_main] all batches finished, fail=$overall_fail"
exit $overall_fail
