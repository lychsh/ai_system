export VLLM_ENGINE_ITERATION_TIMEOUT_S=36000
export VLLM_RPC_TIMEOUT=36000000
vllm serve /root/.cache/modelscope/hub/models/Qwen/Qwen3-4B --served-model-name qwen --enforce-eager