#!/usr/bin/env bash
# Start vLLM model servers one at a time and wait until each one answers.
#
# One server:
#   bash scripts/vllm_start.sh GPU PORT MEM_FRAC HF_REPO [vllm serve flags...]
#   e.g. bash scripts/vllm_start.sh 1 8001 0.20 Qwen/Qwen2.5-7B-Instruct --served-model-name qwen/qwen2.5-7b-instruct
#
# The 5 small models (low-memory settings, GPUs 1 and 2):
#   bash scripts/vllm_start.sh small
#
# Or load the function into your shell and call start() yourself:
#   source scripts/vllm_start.sh
#   start 0 8008 0.70 nvidia/Llama-3_1-Nemotron-51B-Instruct --served-model-name nvidia/llama-3.1-nemotron-51b-instruct --trust-remote-code --quantization fp8
#
# Every server gets --max-model-len 8192 --enable-prefix-caching and logs to
# ~/storage/graphplanner/logs/vllm_<port>.log. A port that is already up is skipped.
# Stop one server:  pkill -f "vllm serve .*--port 8001( |$)"

export HF_HOME=~/storage/graphplanner/hf_cache
export VLLM_CACHE_ROOT=~/storage/graphplanner/vllm_cache
export TMPDIR=~/storage/graphplanner/tmp
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export VLLM_USE_FLASHINFER_SAMPLER=0
VLLM_BIN=${VLLM_BIN:-~/storage/envs/vllm/bin/vllm}
VLLM_LOG_DIR=${VLLM_LOG_DIR:-~/storage/graphplanner/logs}
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "$HF_HOME" "$VLLM_CACHE_ROOT" "$TMPDIR" "$VLLM_LOG_DIR"

start() {  # GPU PORT MEM_FRAC HF_REPO [vllm serve flags...]
  if [ $# -lt 4 ]; then echo "usage: start GPU PORT MEM_FRAC HF_REPO [flags...]"; return 2; fi
  local gpu=$1 port=$2 frac=$3; shift 3
  if curl -sf "localhost:$port/v1/models" > /dev/null; then
    echo "   :$port already up, skipped"; return 0
  fi
  if pgrep -f "vllm serve .*--port $port( |$)" > /dev/null; then
    echo "!! a server on :$port is still starting or stuck; stop it first: pkill -f \"vllm serve .*--port $port( |\$)\""
    return 1
  fi
  echo ">> starting :$port  GPU $gpu  mem $frac  $1   (log: $VLLM_LOG_DIR/vllm_$port.log)"
  CUDA_VISIBLE_DEVICES=$gpu nohup "$VLLM_BIN" serve "$@" --port "$port" --gpu-memory-utilization "$frac" \
    --max-model-len 8192 --enable-prefix-caching > "$VLLM_LOG_DIR/vllm_$port.log" 2>&1 &
  local pid=$! t0=$SECONDS
  until curl -sf "localhost:$port/v1/models" > /dev/null; do
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "!! :$port crashed; last lines of the log:"; tail -n 15 "$VLLM_LOG_DIR/vllm_$port.log"; return 1
    fi
    sleep 5
  done
  echo "   :$port up after $((SECONDS - t0)) s  ($(grep -o 'GPU KV cache size: [0-9,]* tokens' "$VLLM_LOG_DIR/vllm_$port.log" | tail -1))"
}

start_small() {  # the 5 small models; stops at the first failure
  start 1 8001 0.20 Qwen/Qwen2.5-7B-Instruct --served-model-name qwen/qwen2.5-7b-instruct &&
  start 1 8003 0.28 google/gemma-2-9b-it --served-model-name google/gemma-2-9b-it &&
  start 1 8005 0.20 mistralai/Mistral-7B-Instruct-v0.3 --served-model-name mistralai/mistral-7b-instruct-v0.3 &&
  start 2 8002 0.28 google/codegemma-7b-it --served-model-name google/codegemma-7b google/gemma-3-27b-it &&
  start 2 8004 0.22 nvidia/Llama3-ChatQA-1.5-8B --served-model-name nvidia/llama3-chatqa-1.5-8b \
        --chat-template "$REPO_DIR/scripts/chatqa_template.jinja"
}

# Run directly (not sourced): "small" or one server's arguments.
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  case "${1:-}" in
    small) start_small ;;
    ""|-h|--help) sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//' ;;
    *) start "$@" ;;
  esac
fi
