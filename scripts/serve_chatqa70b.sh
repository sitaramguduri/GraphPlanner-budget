#!/usr/bin/env bash
# Start / stop / check ChatQA-1.5-70B (:8009) split over several GPUs (pipeline parallel), for when no
# single GPU has room for it. Same settings as the other serve_*.sh scripts (FP8 weights, ChatQA chat
# template, PyTorch sampler: this machine can't compile FlashInfer kernels).
#
#   bash scripts/serve_chatqa70b.sh            # stop any old/stuck :8009, start, wait until ready
#   bash scripts/serve_chatqa70b.sh status
#   bash scripts/serve_chatqa70b.sh stop
#
# Default layout (2026-11-22): GPUs 2,3, 0.44 of each (vLLM takes the SAME share on every GPU, so the GPU
# with the least free memory sets it; GPU 2 has ~45.8 GiB free, GPU 3 is empty), layers 40/40, at most 32
# requests at a time, vLLM's default 8192 tokens per forward pass. (GPUs 1,2,3 did not work: GPU 1 has
# only ~25.9 GiB free -> share 0.27 -> too little KV cache.) Override: GPUS FRAC PARTITION MAX_SEQS BATCH_TOKENS
set -uo pipefail

STORAGE="${STORAGE:-$HOME/storage/graphplanner}"
VLLM="${VLLM:-$HOME/storage/envs/vllm/bin/vllm}"
GPUS="${GPUS:-2,3}"
FRAC="${FRAC:-0.44}"
PARTITION="${PARTITION:-40,40}"
MAX_SEQS="${MAX_SEQS:-32}"
BATCH_TOKENS="${BATCH_TOKENS:-8192}"   # tokens per forward pass (vLLM default)
PORT=8009
CHATQA_TEMPLATE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/chatqa_template.jinja"
NPP=$(echo "$GPUS" | tr ',' '\n' | wc -l)

export HF_HOME="$STORAGE/hf_cache"
export VLLM_CACHE_ROOT="$STORAGE/vllm_cache"
export TMPDIR="$STORAGE/tmp"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export VLLM_USE_FLASHINFER_SAMPLER=0            # FlashInfer's sampler needs nvcc (not installed)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LOG="$STORAGE/logs/vllm_${PORT}.log"
mkdir -p "$HF_HOME" "$VLLM_CACHE_ROOT" "$TMPDIR" "$STORAGE/logs"

is_up() { curl -sf -m 3 "http://localhost:$PORT/health" > /dev/null; }
stop() {
  if pkill -f "vllm serve .*--port $PORT( |$)"; then
    echo "Stopping :$PORT ..."; sleep 15
    pkill -9 -f "vllm serve .*--port $PORT( |$)" 2>/dev/null
  fi
}

case "${1:-start}" in
  stop) stop; nvidia-smi --query-gpu=index,memory.used --format=csv; exit 0 ;;
  status) if is_up; then echo "UP    :$PORT  ChatQA-70B"; else echo "DOWN  :$PORT  ChatQA-70B"; fi; exit 0 ;;
  start) ;;
  *) echo "usage: $0 [start|status|stop]"; exit 1 ;;
esac

stop                                             # an old or stuck server holds GPU memory
[ -f "$LOG" ] && mv "$LOG" "$LOG.$(date +%Y%m%d_%H%M%S)"   # keep the previous log
echo ">> Starting ChatQA-70B on :$PORT  GPUs $GPUS (pipeline $NPP, layers $PARTITION)  mem $FRAC each  log: $LOG"
CUDA_VISIBLE_DEVICES="$GPUS" VLLM_PP_LAYER_PARTITION="$PARTITION" nohup "$VLLM" serve nvidia/Llama3-ChatQA-1.5-70B \
  --served-model-name nvidia/llama3-chatqa-1.5-70b --port "$PORT" \
  --quantization fp8 --max-model-len 8192 --pipeline-parallel-size "$NPP" \
  --gpu-memory-utilization "$FRAC" --max-num-seqs "$MAX_SEQS" --max-num-batched-tokens "$BATCH_TOKENS" --enable-prefix-caching \
  --chat-template "$CHATQA_TEMPLATE" > "$LOG" 2>&1 &
pid=$!

waited=0
until is_up; do
  if ! kill -0 "$pid" 2>/dev/null || grep -aq " ERROR " "$LOG"; then
    echo; echo "!! ChatQA-70B failed during startup. Errors:"
    tr '\r' '\n' < "$LOG" | grep -a -E "Error|ERROR" | tail -6 | cut -c1-250
    kill "$pid" 2>/dev/null
    exit 1
  fi
  printf "\r   %4ds  %s\033[K" "$waited" "$(tail -c 2000 "$LOG" | tr '\r' '\n' | grep -av '^\s*$' | tail -1 | cut -c1-110)"
  sleep 10; waited=$((waited + 10))
done
echo; echo "   ready after ${waited}s"
nvidia-smi --query-gpu=index,memory.used --format=csv
