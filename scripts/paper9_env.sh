# Source this in every shell that runs experiments on the full 9-model "paper" pool:
#   source scripts/paper9_env.sh
# The pool = all 9 of the paper's Phase-2 training models (Table 7):
#   8001 Qwen2.5-7B, 8002 CodeGemma-7B, 8003 Gemma-2-9B, 8004 ChatQA-1.5-8B, 8005 Mistral-7B  (GPUs 1, 2)
#   8006 LLaMA-3.1-8B, 8007 Nemotron-Super-49B (GPU 7)
#   8008 Nemotron-51B (GPU 0; needs scripts/vllm_patch_nemotron51b.py)
#   8009 ChatQA-1.5-70B (FP8, pipeline-parallel over GPUs 0,1,2)
# Sets PAPER9 for --llm_file. Undo with: unset LOCAL_LLM_ENDPOINTS PAPER9
export LOCAL_LLM_ENDPOINTS='{
  "qwen/qwen2.5-7b-instruct": "http://localhost:8001/v1",
  "google/codegemma-7b": "http://localhost:8002/v1",
  "google/gemma-2-9b-it": "http://localhost:8003/v1",
  "nvidia/llama3-chatqa-1.5-8b": "http://localhost:8004/v1",
  "mistralai/mistral-7b-instruct-v0.3": "http://localhost:8005/v1",
  "meta/llama-3.1-8b-instruct": "http://localhost:8006/v1",
  "nvidia/llama-3.3-nemotron-super-49b-v1": "http://localhost:8007/v1",
  "nvidia/llama-3.1-nemotron-51b-instruct": "http://localhost:8008/v1",
  "nvidia/llama3-chatqa-1.5-70b": "http://localhost:8009/v1"
}'
export PAPER9="config/llm_descriptions_paper9.json"
echo "LOCAL_LLM_ENDPOINTS set for the 9-model paper pool; config: \$PAPER9"
