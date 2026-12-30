#!/usr/bin/env bash
# ============================================================================
# Unified entry of the additional controlled experiments
#
# Stages:
# smoke          smoke test: 20 steps + 8 evaluated examples for each of the 4 new configs, to verify the pipeline/environment
# webnlg-grid    19 seed-42 candidates (16 cards, two waves): the matched c_attn control
# (grids for WaveFT/Vanilla/VeRA/Fisher) + same-machine reference points
# (lora@5e-4/dora@5e-4/fisher@3e-2/waveft_full@1e-2, which also serve as
# cross-machine reproduction checks) + one edge-extension point each for LoRA/DoRA/Fisher
# webnlg-finals  add seeds 43/44 at the selected lr (seed 42 reuses the grid run)
# e2e-grid       matched-module control on E2E (WaveFT grid + the Vanilla protocol point)
# e2e-finals     same, adding seeds
# roberta-grid   RTE + SST-2 at two budgets (36,864 / 294,912); RUN_LOCA=1 adds LoCA
# roberta-finals add seeds 43/44 at the selected lr
# run            any single point: <name> <lr> [seed] (for edge-extension points)
# re-eval        training-free re-evaluation of finished NLG runs with BLEU=None using the saved final_adapter.pt
#
# Usage examples (from the repository root on the training machine):
#   bash scripts/controlled_experiments/run_rebuttal.sh smoke
#   nohup bash scripts/controlled_experiments/run_rebuttal.sh webnlg-grid \
#     > results/_rebuttal_logs/grid_webnlg.log 2>&1 & disown
#   bash scripts/controlled_experiments/run_rebuttal.sh webnlg-finals \
#     "webnlg_waveft_cattn=5e-3,webnlg_vanilla_cattn=3e-2,webnlg_vera_cattn=1e-3"
#   RUN_LOCA=1 bash scripts/controlled_experiments/run_rebuttal.sh roberta-grid
#   bash scripts/controlled_experiments/run_rebuttal.sh run webnlg_lora_ext 2e-3 42
#   python3 scripts/controlled_experiments/collect_rebuttal.py
#
# Environment variables: CARDS (default 0-15), PYTHON_EXEC, WAVEFT_PYTHON, RESULTS_ROOT, TAG (=REB)
#
# Protocol notes:
# 1) the lr is selected on the same evaluation set as for the grid (the evaluation set of run.py).
#
# 2) every new configuration is a new candidate: never reuse the best lr of an old WaveFT run without a grid.
# 3) the summary only accepts runs tagged __REB_; every lr that was tried (including diverged ones) must be kept for reporting.
# ============================================================================
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT"

PYTHON_EXEC=${PYTHON_EXEC:-/usr/local/bin/python}
# /usr/local/bin/python is the path on the original training machine; other machines fall back to the python in PATH.
# If that python lacks torch_npu, the preflight gives instructions; PYTHON_EXEC= overrides it explicitly.
if [ ! -x "$PYTHON_EXEC" ]; then
  for _cand in "$(command -v python3 2>/dev/null || true)" "$(command -v python 2>/dev/null || true)"; do
    if [ -n "$_cand" ] && [ -x "$_cand" ]; then PYTHON_EXEC="$_cand"; break; fi
  done
fi
WAVEFT_PYTHON=${WAVEFT_PYTHON:-$ROOT/.venv_waveft/bin/python}
# The evaluation dependencies (sacrebleu/rouge_score/pycocoevalcap, etc.) are installed offline in a local directory on the server
# and injected through PYTHONPATH, leaving the base environment untouched (see the header of this script).
EVAL_LIBS=${EVAL_LIBS:-<EVAL_LIBS_DIR>}
if [ -d "$EVAL_LIBS" ]; then
  export PYTHONPATH="${PYTHONPATH:+${PYTHONPATH}:}$EVAL_LIBS"
fi
RESULTS_ROOT=${RESULTS_ROOT:-results}
TAG=${TAG:-REB}
CARDS=(${CARDS:-0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15})
CFG=experiments/configs/_controlled_experiments
GCFG=experiments/configs/_gaussian_es
LOG_DIR=$RESULTS_ROOT/_rebuttal_logs
mkdir -p "$LOG_DIR"

# ---- Registry: name|interpreter|config|lr grid (comma-separated) ----
REGISTRY=(
  "webnlg_waveft_cattn|wave|$CFG/gpt2_webnlg_waveft_c_attn_98k.yaml|1e-3,5e-3,1e-2,3e-2,1e-1"
  "webnlg_vanilla_cattn|main|$CFG/gpt2_webnlg_vanilla_c_attn_98k.yaml|3e-3,1e-2,3e-2,6e-2,1e-1,2e-1"
  "webnlg_vera_cattn|main|$CFG/gpt2_webnlg_vera_c_attn_98k.yaml|1e-3,5e-3,1e-2"
  "webnlg_lora_r1|main|$GCFG/gpt2_medium_webnlg_lora_r1_match98k_b64_10e.yaml|5e-4"
  "webnlg_lora_ext|main|$GCFG/gpt2_medium_webnlg_lora_r1_match98k_b64_10e.yaml|1e-3,2e-3,5e-3,1e-2"
  "webnlg_dora_ext|main|$GCFG/gpt2_medium_webnlg_dora_r1_match98k_b64_10e.yaml|1e-3,2e-3"
  "webnlg_fisher_ext|main|$GCFG/gpt2_medium_webnlg_fisher_topk_98k_b64.yaml|6e-2,1e-1,2e-1,5e-1,1.0"
  # ---- Same-machine reference points: keep the "coverage effect" and "edge extension" comparisons on one machine ----
  # waveft_full@1e-2 / lora_r1@5e-4 / dora@5e-4 / fisher@3e-2 are all main-table protocol points;
  # comparing them with the historical values (38.74/36.29/36.21/30.00) gives the environment drift; fisher_cattn gets a 3-point grid.
  "webnlg_fisher_cattn|main|$GCFG/gpt2_medium_webnlg_fisher_cattn_98k_b64.yaml|3e-3,1e-2,3e-2,6e-2,1e-1"
  "webnlg_waveft_full|wave|$GCFG/gpt2_medium_webnlg_waveft_match98k_b64.yaml|1e-2"
  "webnlg_dora_r1|main|$GCFG/gpt2_medium_webnlg_dora_r1_match98k_b64_10e.yaml|5e-4"
  "webnlg_fisher_r1|main|$GCFG/gpt2_medium_webnlg_fisher_topk_98k_b64.yaml|3e-2"
  "e2e_waveft_cattn|wave|$CFG/gpt2_e2e_waveft_c_attn_98k.yaml|1e-3,5e-3,1e-2,3e-2,1e-1"
  "e2e_vanilla_cattn|main|$CFG/gpt2_e2e_vanilla_c_attn_98k.yaml|1e-2,3e-2,6e-2,1e-1,2e-1"
  "e2e_lora_r1|main|$GCFG/gpt2_medium_e2e_lora_r1_match98k_b64.yaml|5e-4,1e-3,2e-3,5e-3"
  "rte_lora_r1|main|$CFG/roberta_rte_lora_r1_36k.yaml|2e-4,5e-4,1e-3,2e-3,5e-3"
  "rte_lora_r8|main|experiments/configs/roberta_base_rte_lora.yaml|2e-4"
  "rte_vanilla_36k|main|$CFG/roberta_rte_vanilla_36k.yaml|3e-3,1e-2,3e-2"
  "rte_waveft_36k|wave|$CFG/roberta_rte_waveft_36k.yaml|1e-3,5e-3,1e-2"
  "rte_vanilla_294k|main|$CFG/roberta_rte_vanilla_294k.yaml|1e-3,3e-3,1e-2,3e-2"
  "rte_waveft_294k|wave|$CFG/roberta_rte_waveft_294k.yaml|1e-3,5e-3,1e-2"
  "sst2_lora_r1|main|$CFG/roberta_sst2_lora_r1_36k.yaml|2e-4,5e-4,1e-3,2e-3"
  "sst2_lora_r8|main|experiments/configs/roberta_base_sst2_lora.yaml|2e-4"
  "sst2_vanilla_36k|main|$CFG/roberta_sst2_vanilla_36k.yaml|3e-3,1e-2,3e-2"
  "sst2_waveft_36k|wave|$CFG/roberta_sst2_waveft_36k.yaml|5e-4,1e-3,5e-3,1e-2"
  "sst2_vanilla_294k|main|$CFG/roberta_sst2_vanilla_294k.yaml|1e-3,3e-3,1e-2,3e-2"
  "sst2_waveft_294k|wave|$CFG/roberta_sst2_waveft_294k.yaml|1e-3,5e-3,1e-2"
)
if [ "${RUN_LOCA:-0}" = "1" ]; then
  REGISTRY+=(
    "rte_loca_36k|main|$CFG/roberta_rte_loca_36k.yaml|5e-4,1e-3,5e-3,1e-2"
    "rte_loca_294k|main|$CFG/roberta_rte_loca_294k.yaml|5e-4,1e-3,5e-3"
  )
fi

reg_field() {  # reg_field <name> <field>; registry format name|interp|config|lrs
               # field 2=interp (wave/main), 3=config, 4=lr grid
  for spec in "${REGISTRY[@]}"; do
    if [ "${spec%%|*}" = "$1" ]; then
      echo "$spec" | cut -d'|' -f"$2"; return 0; fi
  done
  return 1
}

preflight() {
  echo "===== preflight ====="
  echo "[info] PYTHON_EXEC   : $PYTHON_EXEC"
  echo "[info] WAVEFT_PYTHON : $WAVEFT_PYTHON"
  if ! "$PYTHON_EXEC" -c "import torch,torch_npu" >/dev/null 2>&1; then
    echo "[error] $PYTHON_EXEC lacks torch/torch_npu (the python layout differs from the original training machine)."
    echo "        first run: bash scripts/controlled_experiments/run_rebuttal.sh find-python"
    echo "        once an interpreter with NPU support is found, rerun this script with PYTHON_EXEC=<that python>"
    exit 2
  fi
  "$PYTHON_EXEC" -c "import torch,torch_npu;print('[ok] npu available:',torch.npu.is_available())" || exit 2
  if [ ! -x "$WAVEFT_PYTHON" ]; then
    echo "[error] the WaveFT venv is not available: $WAVEFT_PYTHON (its python link points to the original training machine)"
    echo "        how to rebuild (<PY> is the working interpreter from above; if this machine shares the repository directory with another machine,"
    echo "        put VENV_DIR on a local disk so that the old venv in the repository is not modified):"
    echo "        VENV_DIR=\$HOME/venv_waveft SYS_PYTHON=<PY> bash scripts/setup_waveft_env.sh"
    echo "        then: WAVEFT_PYTHON=\$HOME/venv_waveft/bin/python PYTHON_EXEC=<PY> and rerun this script"
    exit 2; fi
  "$WAVEFT_PYTHON" -c "import peft;assert hasattr(peft,'WaveFTConfig');print('[ok] waveft peft',peft.__version__)" || exit 2
  if ! "$PYTHON_EXEC" -c "import sacrebleu, rouge_score, pycocoevalcap" 2>/dev/null; then
    echo "[error] evaluation dependencies missing (BLEU/ROUGE/CIDEr would be None, which wastes the runs). Offline installation:"
    echo "        $PYTHON_EXEC -m pip install --no-deps --no-index \\"
    echo "          --target $EVAL_LIBS $ROOT/vendor/wheels_rebuttal/*.whl"
    echo "        then rerun this script (the wheels are available in the shared directory)"
    exit 2
  fi
  echo "[ok] eval deps (sacrebleu/rouge_score/pycocoevalcap)"
  local missing=0 spec cfg
  for spec in "${REGISTRY[@]}"; do
    cfg=$(echo "$spec" | cut -d'|' -f3)
    [ -f "$cfg" ] || { echo "[error] missing config: $cfg"; missing=1; }
  done
  [ "$missing" = 0 ] || exit 2
  echo "[ok] ${#CARDS[@]} cards: ${CARDS[*]}; ${#REGISTRY[@]} registry entries"
  echo "===== preflight done ====="
}

decode_flags_of() {  # Decoding protocol by name prefix (as in the main table)
  case "$1" in
    webnlg_*) echo "--num_beams 1 --no_repeat_ngram_size 0" ;;
    e2e_*)    echo "--num_beams 5 --no_repeat_ngram_size 2" ;;
    *)        echo "" ;;
  esac
}

launch_one() { # launch_one <name> <lr> <seed> <card> [extra args...]
  local name="$1" lr="$2" seed="$3" card="$4"; shift 4
  local interp cfg rtag log
  interp=$(reg_field "$name" 2) || { echo "[error] unknown name: $name"; return 1; }
  cfg=$(reg_field "$name" 3)
  [ "$interp" = wave ] && pyexec=$WAVEFT_PYTHON || pyexec=$PYTHON_EXEC
  rtag="${TAG}_${name}_lr${lr}_s${seed}"
  if ls "$RESULTS_ROOT"/*"__${rtag}"/metrics.json >/dev/null 2>&1; then
    echo "[skip] $rtag already has a result"; return 0; fi
  log="$LOG_DIR/${rtag}_npu${card}.log"
  echo "[launch] $rtag -> NPU $card ($pyexec)"
  # shellcheck disable=SC2086
  ASCEND_RT_VISIBLE_DEVICES=$card ACCELERATE_MIXED_PRECISION=no \
    "$pyexec" -u experiments/run.py \
      --config "$cfg" --seed "$seed" --lr "$lr" \
      $(decode_flags_of "$name") \
      --results_root "$RESULTS_ROOT" --run_tag "$rtag" \
      --npu_disable_amp --save_adapter "$@" > "$log" 2>&1 &
  LAUNCH_PIDS+=("$!"); LAUNCH_NAMES+=("$rtag"); LAUNCH_LOGS+=("$log")
  sleep 8
}

wait_all() {
  local fail=0 i
  for i in "${!LAUNCH_PIDS[@]}"; do
    if wait "${LAUNCH_PIDS[$i]}"; then echo "[done] ${LAUNCH_NAMES[$i]} OK"
    else echo "[FAIL] ${LAUNCH_NAMES[$i]} -- see ${LAUNCH_LOGS[$i]}"; fail=1; fi
  done
  echo "finished $(( ${#LAUNCH_PIDS[@]} )) runs; summarize with python3 scripts/controlled_experiments/collect_rebuttal.py"
  return $fail
}

run_grid() {  # run_grid <name prefix...>; launch in waves by the number of cards, to avoid two processes on one card (peak memory ~45GB per run)
  local jobs=() spec name lrs lr
  for spec in "${REGISTRY[@]}"; do
    name=$(echo "$spec" | cut -d'|' -f1)
    local match=0 pref
    for pref in "$@"; do [[ "$name" == "$pref"* ]] && match=1; done
    [ "$match" = 1 ] || continue
    lrs=$(reg_field "$name" 4)
    IFS=',' read -ra LR_ARR <<< "$lrs"
    for lr in "${LR_ARR[@]}"; do jobs+=("$name|$lr"); done
  done
  local total=${#jobs[@]} per=${#CARDS[@]}
  local waves=$(( (total + per - 1) / per ))
  echo "[grid] ${total} seed-42 candidates, ${waves} waves on ${per} cards"
  local i=0 w=0
  while [ "$i" -lt "$total" ]; do
    w=$((w + 1))
    echo "----- wave ${w}/${waves} -----"
    LAUNCH_PIDS=(); LAUNCH_NAMES=(); LAUNCH_LOGS=()
    local k=0 job
    for job in "${jobs[@]:$i:$per}"; do
      name="${job%%|*}"; lr="${job##*|}"
      launch_one "$name" "$lr" 42 "${CARDS[$((k % per))]}"
      k=$((k + 1))
    done
    wait_all || true
    i=$((i + per))
  done
}

run_finals() { # run_finals "name=lr,name=lr"
  LAUNCH_PIDS=(); LAUNCH_NAMES=(); LAUNCH_LOGS=()
  local k=0 item name lr seed
  IFS=',' read -ra ITEMS <<< "$1"
  for item in "${ITEMS[@]}"; do
    name="${item%%=*}"; lr="${item##*=}"
    for seed in 43 44; do
      launch_one "$name" "$lr" "$seed" "${CARDS[$((k % ${#CARDS[@]}))]}"
      k=$((k + 1))
    done
  done
  wait_all
}

cmd="${1:-}"; shift || true
case "$cmd" in
  smoke)
    preflight
    TAG="${TAG}_SMOKE"  # A separate tag for smoke tests, so that they do not occupy the run_tag of the real grid and cause it to be skipped
    LAUNCH_PIDS=(); LAUNCH_NAMES=(); LAUNCH_LOGS=()
    launch_one webnlg_waveft_cattn  5e-3 42 "${CARDS[0]}" --max_steps 20 --max_eval_samples 8
    launch_one webnlg_vanilla_cattn 1e-2 42 "${CARDS[1]}" --max_steps 20 --max_eval_samples 8
    launch_one webnlg_vera_cattn    5e-3 42 "${CARDS[2]}" --max_steps 20 --max_eval_samples 8
    launch_one rte_vanilla_36k      1e-2 42 "${CARDS[3]}" --max_steps 20 --max_eval_samples 8
    wait_all ;;
  webnlg-grid)  preflight; run_grid  webnlg_ ;;
  e2e-grid)     preflight; run_grid  e2e_ ;;
  roberta-grid) preflight; run_grid  rte_ sst2_ ;;
  webnlg-finals)  preflight; run_finals "$1" ;;
  e2e-finals)     preflight; run_finals "$1" ;;
  roberta-finals) preflight; run_finals "$1" ;;
  run)
    preflight
    name="${1:?usage: run <name> <lr> [seed]}"; lr="${2:?lr missing}"
    seed="${3:-42}"
    LAUNCH_PIDS=(); LAUNCH_NAMES=(); LAUNCH_LOGS=()
    launch_one "$name" "$lr" "$seed" "${CARDS[0]}"
    wait_all ;;
  resolve)  # Side-effect-free self-check: print the interpreter/config/lr resolved for every registry entry; run this before launching
    for spec in "${REGISTRY[@]}"; do
      name="${spec%%|*}"
      printf '%-24s interp=%-5s cfg=%s lrs=%s\n' \
        "$name" "$(reg_field "$name" 2)" "$(reg_field "$name" 3)" "$(reg_field "$name" 4)"
    done ;;
  re-eval)  # Training-free re-evaluation of finished NLG runs with BLEU/METEOR=None using the saved final_adapter.pt
            # (requires sacrebleu/rouge_score/pycocoevalcap to be visible in the environment; nltk is the one bundled with it)
    preflight
    # A case branch is not inside a function, so `local` cannot be used. Collect the directories to re-evaluate first, then launch in waves by the number of cards (to avoid two processes on one card)
    reeval_jobs=()
    for d in "$RESULTS_ROOT"/*__${TAG}_*; do
      [ -d "$d" ] || continue
      base="${d##*__${TAG}_}"
      name=$(echo "$base" | sed -E 's/_lr[0-9eE.+-]+_s[0-9]+$//')
      lr=$(echo "$base" | sed -nE 's/.*_lr([0-9eE.+-]+)_s[0-9]+$/\1/p')
      seed=$(echo "$base" | sed -nE 's/.*_s([0-9]+)$/\1/p')
      [ -n "$lr" ] && [ -n "$seed" ] || continue
      case "$name" in webnlg_*|e2e_*) ;; *) continue ;; esac  # Classification uses accuracy and needs no re-evaluation
      [ -f "$d/final_adapter.pt" ] || { echo "[skip] ${base}: no final_adapter.pt"; continue; }
      if [ ! -f "$d/metrics.json" ]; then
        echo "[skip] ${base}: no metrics.json (possibly still running; run re-eval again after it finishes)"; continue; fi
      need=0
      grep -q '"BLEU": null' "$d/metrics.json" 2>/dev/null && need=1
      grep -q '"METEOR": null' "$d/metrics.json" 2>/dev/null && need=1
      [ "$need" = 1 ] || { echo "[skip] ${base}: all metrics present"; continue; }
      reeval_jobs+=("$d|$name|$lr|$seed")
    done
    total=${#reeval_jobs[@]}; per=${#CARDS[@]}
    if [ "$total" -gt 0 ]; then
      waves=$(( (total + per - 1) / per ))
      echo "[reeval] ${total} runs to re-evaluate, ${waves} waves on ${per} cards"
      i=0; w=0
      while [ "$i" -lt "$total" ]; do
        w=$((w + 1)); echo "----- re-eval wave ${w}/${waves} -----"
        LAUNCH_PIDS=(); LAUNCH_NAMES=(); LAUNCH_LOGS=()
        k=0
        for job in "${reeval_jobs[@]:$i:$per}"; do
          d="${job%%|*}"; rest="${job#*|}"; name="${rest%%|*}"; rest="${rest#*|}"
          lr="${rest%%|*}"; seed="${rest##*|}"
          pyexec=$PYTHON_EXEC
          [ "$(reg_field "$name" 2)" = wave ] && pyexec=$WAVEFT_PYTHON
          cfg=$(reg_field "$name" 3) || { echo "[skip] ${name}: not in the registry"; continue; }
          rtag="${TAG}_${name}_lr${lr}_s${seed}"
          log="$LOG_DIR/REEVAL_${name}_lr${lr}_s${seed}.log"
          card=${CARDS[$((k % per))]}
          echo "[reeval] ${name}_lr${lr}_s${seed} -> NPU $card"
          # shellcheck disable=SC2086
          ASCEND_RT_VISIBLE_DEVICES=$card ACCELERATE_MIXED_PRECISION=no \
            "$pyexec" -u experiments/run.py \
              --config "$cfg" --seed "$seed" --lr "$lr" \
              $(decode_flags_of "$name") \
              --results_root "$RESULTS_ROOT" --run_tag "$rtag" \
              --npu_disable_amp --load_adapter_path "$d/final_adapter.pt" --eval_only \
              > "$log" 2>&1 &
          LAUNCH_PIDS+=("$!"); LAUNCH_NAMES+=("${name}_lr${lr}_s${seed}"); LAUNCH_LOGS+=("$log")
          k=$((k + 1)); sleep 8
        done
        wait_all || true
        i=$((i + per))
      done
    else
      echo "[reeval] nothing to re-evaluate"
    fi ;;
  find-python)
    echo "Probing torch_npu support of the available python interpreters:"
    for p in /usr/local/bin/python /usr/bin/python3 /usr/bin/python \
             "$(command -v python3 2>/dev/null || true)" "$(command -v python 2>/dev/null || true)"; do
      [ -n "$p" ] && [ -x "$p" ] || continue
      echo "-- $p"
      "$p" -c "import torch,torch_npu;print('   torch_npu OK, torch',torch.__version__)" 2>&1 | tail -1
    done
    if command -v conda >/dev/null 2>&1; then echo "-- conda envs:"; conda env list; fi
    echo "Also report the first screen of npu-smi info (to confirm the card model; all reported results were obtained on 910B2C)" ;;
  *)
    grep -E "^# (Usage|Stages|   )" "$0" | head -20
    echo "available subcommands: find-python | smoke | webnlg-grid | webnlg-finals SPEC | e2e-grid | e2e-finals SPEC | roberta-grid | roberta-finals SPEC | run NAME LR [SEED]" ;;
esac
