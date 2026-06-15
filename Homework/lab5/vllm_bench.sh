export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
vllm bench serve \
      --backend openai-chat \
      --model /root/.cache/modelscope/hub/models/Qwen/Qwen3-4B \
      --served-model-name qwen \
      --endpoint /v1/chat/completions \
      --host 127.0.0.1 --port 8000 \
      --dataset-name random \
      --random-input-len 256 \
      --random-output-len 32 \
      --num-prompts 2 \
      --max-concurrency 1