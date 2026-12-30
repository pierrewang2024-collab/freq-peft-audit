#!/bin/bash
set -o pipefail || true
exec </dev/null
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
PYTHON_BIN="${PYTHON_BIN:-python3}"
SEED="${L3_SEED:-42}"
TS=$(date +%Y%m%d-%H%M%S)
LOG_DIR="$ROOT/results/_llama3/$TS"
mkdir -p "$LOG_DIR"
PROGRESS="$LOG_DIR/_progress.txt"
: > "$PROGRESS"
export HF_HOME="${HF_HOME:-$ROOT/.hf_cache}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$ROOT/.hf_cache/datasets}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$ROOT/.hf_cache/hub}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"
export NLTK_DATA="${NLTK_DATA:-$ROOT/.nltk_data:$HOME/nltk_data}"
echo "[llama3] $(date -Iseconds) log_dir=$LOG_DIR" | tee -a "$LOG_DIR/launcher.log"
ALL=("lora" "dora" "vanilla_fourierft" "heufouft_pso" "foura" "adalora" "vera" "heufouft_ga_sa" "heufouft_cs" "random_uniform")
NPUS=(0 1 2 3 4 5 6 7 8 9)
declare -A PIDS
trap 'for p in "${!PIDS[@]}"; do kill -TERM "$p" 2>/dev/null; done; sleep 3; for p in "${!PIDS[@]}"; do kill -KILL "$p" 2>/dev/null; done; exit 130' INT TERM
run_one() {
    local method="$1"; local npu="$2"
    local cfg="$ROOT/experiments/configs/_llama3/llama3_8b_alpaca_${method}_llama3.yaml"
    local log="$LOG_DIR/llama3_alpaca_${method}_npu${npu}.log"
    if [ ! -f "$cfg" ]; then echo "[skip] $method"; return; fi
    echo "[launch] $method npu=$npu"
    (
        export ASCEND_RT_VISIBLE_DEVICES="$npu"
        export CUDA_VISIBLE_DEVICES="$npu"
        "$PYTHON_BIN" experiments/run.py --config "$cfg" --seed "$SEED" --run_tag "llama3" >"$log" 2>&1
        rc=$?
        echo "$(date -Iseconds)  rc=$rc  npu=$npu  $method" >> "$PROGRESS"
    ) &
    PIDS[$!]="llama3_${method}@npu${npu}"
}
for i in "${!ALL[@]}"; do run_one "${ALL[$i]}" "${NPUS[$i]}"; sleep 3; done
echo "[llama3] launched ${#ALL[@]} runs" | tee -a "$LOG_DIR/launcher.log"
wait
echo "[llama3] ALL DONE $(date -Iseconds)" | tee -a "$LOG_DIR/launcher.log"
tail -15 "$PROGRESS" | tee -a "$LOG_DIR/launcher.log"
