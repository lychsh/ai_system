import torch
import pickle
from torch.profiler import profile, record_function, ProfilerActivity
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig


MODEL_PATH = "/media/public/models/huggingface/Qwen/Qwen2-0.5B-Instruct"   # 修改为你的模型路径

def run_llm(batch_size: int, prompt_len: int, max_new_tokens: int = 32):
    """
    加载 Qwen 模型并运行一次推理，同时收集 profiler 数据。
    参数：
    batch_size    
    prompt_len    
    (int): 并行推理的样本数量
    (int): 输入 prompt 截断后的 token 数量
    max_new_tokens(int): 最多生成的新 token 数
    返回：
    prof.events() : profiler 收集到的所有事件列表
    """
    # 1. 加载模型和 tokenizer
    config = AutoConfig.from_pretrained(MODEL_PATH)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        dtype=torch.bfloat16,
        config=config,
    ).eval().cuda()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, padding_side="left")
    tokenizer.pad_token = tokenizer.eos_token

    # 2. 构造输入
    # 以下 prompt 较长，用于保证截断后仍有足够 token
    raw_prompt = (
        "A breathtaking scene from Genshin Impact: a lone traveler stands atop "
        "the high cliffs of Liyue, overlooking the glowing city below at twilight. "
        "Lanterns float into the sky, casting a warm golden light across the clouds. "
        "The wind gently rustles through the traveler's cloak as they prepare to "
        "glide down, sword at their side, guided by destiny and the stars. "
    ) * 10

    tokens = tokenizer.encode(raw_prompt)[:prompt_len]
    prompt = tokenizer.decode(tokens)
    prompts = [prompt] * batch_size
    inputs = tokenizer(
        prompts,
        add_special_tokens=False,
        padding=True,
        truncation=True,
        return_tensors="pt",
    )

    input_ids = inputs["input_ids"].cuda()
    attention_mask = inputs["attention_mask"].cuda()

    # 3. 预热（避免首次运行的 CUDA 初始化开销计入统计）
    with torch.no_grad():
        _ = model.generate(
            input_ids, attention_mask=attention_mask,
            max_new_tokens=4, do_sample=False
        )
    torch.cuda.synchronize()

    # 创建 CUDA 事件用于精确计时
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)

    # 4. 带 profiler 的正式推理
    # 记录开始事件
    start_event.record()
    
    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        with_stack=True,
        profile_memory=True,
        experimental_config=torch._C._profiler._ExperimentalConfig(verbose=True),
    ) as prof:
        with torch.no_grad():
            output = model.generate(
                input_ids, attention_mask=attention_mask,
                max_new_tokens=max_new_tokens, do_sample=False
    )
    
    # 记录结束事件并同步
    end_event.record()
    torch.cuda.synchronize()

    # 计算耗时（毫秒）
    elapsed_ms = start_event.elapsed_time(end_event)
    print(f"推理耗时：{elapsed_ms:.2f} ms")
    elapsed_s = elapsed_ms / 1000.0
            
    # 5. 保存 profiler 事件，供后续分析使用
    prof.export_chrome_trace("trace.json")
    save_path = f"./profile_bs{batch_size}_len{prompt_len}.pkl"
    with open(save_path, "wb") as f:
        pickle.dump(prof.profiler.function_events, f)
    print(f"[✓] Profiler 数据已保存至 {save_path}")

    # 6. 解码输出（可选，用于验证正确性）
    out_str = tokenizer.batch_decode(
        output[:, input_ids.size(1):], skip_special_tokens=True
    )
    print(f"[样本输出] {out_str[0][:80]} ...")
    
    return prof.events()

if __name__ == "__main__":
    # 示例：batch_size=1，prompt_len=128
    # events = run_llm(batch_size=1, prompt_len=128, max_new_tokens=32)

    # print(f"共 {len(events)} 个事件\n")
    # for i, event in enumerate(events[:10]):
    #     print(f"--- Event {i} ---")
    #     print(f"  名称 (name)  : {event.name}")
    #     print(f"  CPU 耗时(us) : {event.cpu_time_total}")
    #     print(f"  CUDA 耗时(us): {event.cuda_time_total}")
    #     print(f"  调用栈 (stack):\n    " + "\n    ".join(event.stack[:5]))
    #     print()
    
    for bs, pl in [(1,64),(1, 128),(1,256),(1,512),(1,1024),(4,256),(8,256)]:
        run_llm(batch_size=bs, prompt_len=pl)
