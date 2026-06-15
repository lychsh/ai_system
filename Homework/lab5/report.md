# 大语言模型推理服务部署实验报告

## 1. 部署过程

### 实验环境(基于FlagOS生态)
- GPU: BI-V150 x 1 卡 
- 推理引擎: vLLM 0.13.0 
- 算子库: FlagGems 5.0.2
- vllm插件：vllm-plugin-FL 0.0.0
- vllm 0.13.0+cu102
- triton 3.1.0+corex.4.4.0

### 部署流程简述：
1. 下载`Qwen3-4B`模型：`modelscope download --model Qwen/Qwen3-4B`。
2. 安装编译依赖`scikit-build-core==0.11`、`pybind11`、`ninja`、`cmake`。
3. 可编辑模式安装`FlagGems`：
   - 克隆`FlagGems`仓库： `git clone https://gitcode.com/flagos-ai/FlagGems.git`
   - 安装： `pip3 install --no-build-isolation -e .`。
4. 安装`vllm-plugin-FL`:
   - 克隆仓库：`git clone https://gitcode.com/flagos-ai/FlagGems.git`
   - 切换到与`vLLM 0.13.0`兼容的提交: `git checkout f11a0f4707aecae245ec81289329b208ede5b06d`;
   - 安装：`pip3 install --no-build-isolation -e . --no-deps`。
5. 启动服务(`run_serve.sh`)：
   ```bash
   export VLLM_ENGINE_ITERATION_TIMEOUT_S=36000
   export VLLM_RPC_TIMEOUT=36000000
   vllm serve /root/.cache/modelscope/hub/models/Qwen/Qwen3-4B --served-model-name qwen --enforce-eager
   ```

服务成功启动的日志截图如下：

<img src="figures/部署结果.png" alt="服务启动成功日志截图" width="400" />


## 2. 服务验证

### 2.1 client.py 测试

使用 `client.py` 脚本测试单次推理。结果如下：

<img src="figures/client.png" alt="client运行截图" width="400" />

#### 2.1.1 修改`temperature`参数
修改`temperature`参数为0.01（低确定性）和1.2（高随机性），分别运行3次，查看输出结果：
- `temperature= 0.01`
```text
⏳ Note: The 1st run may take ~8 mins for kernel compilation, subsequent runs will take only seconds.
<think>
Okay, the user wants a short introduction to large language models. Let me start by defining what they are. They're AI systems that process and generate human-like text. I should mention their key features like training on vast data, understanding context, and generating coherent responses.

I need to highlight their applications—like answering questions, writing, coding, etc. Also, maybe touch on their importance in NLP and how they differ from smaller models. Oh, and don't forget to note that they're developed by companies like Google, Meta, and OpenAI. Keep it concise but informative. Make sure the language is clear and not too technical. Avoid jargon so it's accessible. Check if I'm covering the main points: definition, capabilities, uses, and significance. Yeah, that should do it.
</think>

Large language models (LLMs) are advanced artificial intelligence systems designed to understand and generate human-like text. Trained on massive amounts of data, they can perform tasks such as answering questions, writing essays, coding, creating stories, and engaging in conversations. These models excel at recognizing patterns, context, and nuances in language, making them powerful tools for natural language processing (NLP). Developed by companies like Google, Meta, and OpenAI, LLMs have revolutionized fields like customer service, content creation, and research by enabling machines to mimic human creativity and reasoning. Their ability to adapt to diverse tasks makes them a cornerstone of modern AI technology.
```
```text
⏳ Note: The 1st run may take ~8 mins for kernel compilation, subsequent runs will take only seconds.
<think>
Okay, the user wants a short introduction to large language models. Let me start by defining what they are. They're AI systems that process and generate human-like text. I should mention their key features like training on vast data, understanding context, and generating coherent responses.

I need to highlight their applications—like answering questions, writing, coding, etc. Also, maybe touch on their importance in NLP and how they differ from traditional models. Oh, and don't forget to mention the scale, like billions of parameters. Keep it concise but informative. Avoid jargon so it's accessible. Make sure the flow is logical: definition, capabilities, uses, significance. Check for clarity and brevity. Alright, that should cover it.
</think>

Large language models (LLMs) are advanced artificial intelligence systems designed to understand and generate human-like text. Trained on massive amounts of data, they can perform tasks such as answering questions, writing essays, coding, creating stories, and engaging in conversations. These models excel at recognizing patterns, context, and nuances in language, making them powerful tools in natural language processing (NLP). Their ability to generate coherent and contextually relevant responses has revolutionized fields like customer service, content creation, and research, while also raising discussions about ethics, bias, and the future of human-AI collaboration.
```
```text
⏳ Note: The 1st run may take ~8 mins for kernel compilation, subsequent runs will take only seconds.
<think>
Okay, the user wants a short introduction to large language models. Let me start by defining what they are. They're AI systems that process and generate human-like text. I should mention their key features like training on vast data, understanding context, and generating coherent responses.

I need to highlight their applications—like answering questions, writing, coding, etc. Also, maybe touch on their importance in NLP and how they differ from smaller models. Oh, and don't forget to mention the underlying technologies like neural networks and transformer architecture. Keep it concise but informative. Make sure it's easy to understand without too much jargon. Let me check if I'm covering the main points: definition, capabilities, uses, and significance. Yeah, that should do it.
</think>

Large language models (LLMs) are advanced artificial intelligence systems designed to understand and generate human-like text. Trained on massive amounts of data, they can perform tasks such as answering questions, writing essays, coding, creating stories, and more. These models use deep learning techniques, particularly transformer architectures, to process context and patterns in language, enabling them to produce coherent and contextually relevant responses. LLMs have revolutionized natural language processing (NLP) and are widely used in fields like customer service, content creation, and research. Their ability to adapt to diverse tasks makes them a cornerstone of modern AI technology.
```
**发现**：`temperature` 接近0时输出高度确定，多次运行结果几乎一致。


- `temperature= 1.2`
```text
⏳ Note: The 1st run may take ~8 mins for kernel compilation, subsequent runs will take only seconds.
<think>
Okay, the user wants a short introduction to large language models. Let me start by defining what they are. I should mention that they're AI systems based on deep learning, right? They process and generate human-like text.

Hmm, need to explain their main functions: answering questions, writing, translating, etc. Maybe give examples like chatbots or content creation tools. Oh, and talk about their training on vast data. That's important because it's how they learn to understand context and patterns.

Also, mention their applications across various fields like healthcare, finance, education. But keep it concise. Don't go into too much technical detail. Maybe touch on their impact on industries and society. Wait, the user asked for a short intro, so I should avoid getting too deep into specifics.

Check if there's anything else. Should I mention the difference between them and traditional models? Maybe not necessary for a short intro. Focus on key points: definition, capabilities, training, applications. Keep it clear and easy to understand. Alright, let me put that together in a smooth paragraph.
</think>

Large language models (LLMs) are advanced artificial intelligence systems designed to understand and generate human-like text. Powered by deep learning, they process vast amounts of data to recognize patterns, contexts, and relationships in language. These models can perform tasks such as answering questions, writing essays, coding, translating languages, and even engaging in conversations. Trained on diverse datasets, LLMs excel at generating coherent and contextually relevant responses, making them valuable tools in fields like education, healthcare, technology, and creative industries. Their ability to adapt to different tasks and domains has revolutionized how we interact with information and automate complex processes.
```
```text
⏳ Note: The 1st run may take ~8 mins for kernel compilation, subsequent runs will take only seconds.
<think>
Okay, the user asked for a short introduction to large language models. Let me start by recalling what I know about them. LLMs are a type of AI model that's trained on a massive amount of text data. They can generate human-like text, answer questions, and perform various tasks.

I need to make sure the introduction is concise but covers the key points. First, define what LLMs are. Then mention their training process, maybe using deep learning techniques like transformers. Explain their applications, such as answering questions, writing, coding, etc. Also, highlight their ability to understand and generate contextually relevant responses.

Wait, should I mention the size? Like, they're "large" because they have billions of parameters. That's important. Also, the transformer architecture is crucial since it's based on self-attention mechanisms. Maybe include how they process sequential data effectively.

Don't forget to note that they're widely used in various industries now. But keep it brief. Avoid technical jargon so it's accessible. Check if there's anything else. Oh, maybe touch on their potential and limitations. But since it's a short intro, perhaps just focus on the main aspects without diving into negatives.

Let me structure this: Start with a definition, explain training, architecture, applications, and current impact. Keep each part short. Make sure it flows well and is easy to understand.
</think>

Large language models (LLMs) are advanced artificial intelligence systems designed to understand and generate human-like text. Trained on vast amounts of textual data, they use deep learning techniques, particularly transformer architectures, to process and generate coherent, context-aware responses. These models excel at tasks like answering questions, writing essays, coding, summarizing text, and even creative writing. Their ability to grasp nuanced context and patterns makes them powerful tools across industries, from customer service to research. While still evolving, LLMs represent a significant leap in AI capabilities, reshaping how we interact with technology.
```
```text
⏳ Note: The 1st run may take ~8 mins for kernel compilation, subsequent runs will take only seconds.
<think>
Okay, the user wants a short introduction to large language models. Let me start by defining what they are. I should mention that they're AI systems based on deep learning, specifically using transformer architectures.

I need to explain their main purpose: understanding and generating human-like text. Applications like answering questions, writing, translating, etc., come to mind. Maybe list some examples like chatbots or content creation tools.

Also, important to note their scale—trained on vast amounts of data, which allows them to handle complex tasks. But I should balance that with a mention of challenges, like ethical concerns or limitations in specific domains.

Keep it concise but cover key points: architecture, training data, applications, capabilities, and potential issues. Avoid jargon so it's accessible. Make sure the flow is logical from definition to uses to considerations.
</think>

Large language models (LLMs) are advanced artificial intelligence systems designed to understand and generate human-like text. Based on deep learning and transformer architectures, they process vast amounts of data to recognize patterns, context, and meaning in language. These models can perform tasks such as answering questions, writing essays, coding, translating languages, and creating creative content. Trained on extensive textual datasets, LLMs excel at generating coherent and contextually relevant responses, making them powerful tools for productivity, communication, and innovation. However, they also raise considerations around ethics, bias, and the need for responsible use.
```
**发现**：较高`temperature`时输出多样性明显增加，措辞更丰富。


#### 2.1.1 修改`enable_thinking`参数
- `enable_thinking =True`
```text
⏳ Note: The 1st run may take ~8 mins for kernel compilation, subsequent runs will take only seconds.
<think>
Okay, the user wants a short introduction to large language models. Let me start by defining what they are. I should mention that they're AI systems based on deep learning, specifically transformer architecture. Need to explain their purpose: processing and generating human-like text.

I should highlight their applications, like answering questions, writing, coding, etc. Also, mention their scale—trained on vast amounts of data. Maybe touch on how they're used in various industries. But keep it concise since the user asked for a short intro. Avoid technical jargon but still be accurate. Make sure to note that they're powerful tools but have limitations, like not being perfect. Alright, structure that into a few clear sentences.
</think>

Large language models (LLMs) are advanced artificial intelligence systems designed to understand and generate human-like text. Based on deep learning and transformer architecture, they process vast amounts of data to recognize patterns, answer questions, write stories, code, or engage in conversations. These models are trained on extensive datasets, enabling them to perform tasks across diverse fields, from creative writing to scientific research. While highly capable, they rely on context and may not always provide perfect or unbiased responses. LLMs represent a significant leap in AI, offering powerful tools for communication, problem-solving, and innovation.
```

- `enable_thinking =False`
```text
⏳ Note: The 1st run may take ~8 mins for kernel compilation, subsequent runs will take only seconds.
Large language models (LLMs) are advanced artificial intelligence systems designed to understand and generate human-like text. They are trained on vast amounts of text data from the internet, books, articles, and other sources, allowing them to recognize patterns, context, and meaning in language. LLMs can perform a wide range of tasks, such as answering questions, writing essays, coding, translating languages, and even engaging in conversations. These models are typically based on deep learning techniques, using neural networks with many layers to process and generate text. Their ability to handle complex and nuanced language makes them powerful tools in fields like education, business, healthcare, and more.
```

**发现**：`enable_thinking=True`会输出模型内部的“思考”过程（类似`CoT`），`False` 则直接给出最终答案。


### 2.2 chat.py 多轮对话测试

运行`chat.py`，与模型进行多轮对话，验证上下文记忆能力。

<img src="figures/chat.png" alt="chat运行截图" width="400" />

模型正确记住了用户在第一轮中提到的生病情况，表明对话上下文被有效维护。

## 3. 思考题解答

### 3.1 为什么必须开启 `--enforce-eager`？去掉该参数会发生什么？

去掉`--enforce-eager`后，`vLLM`试图启用编译优化路径，使用`torch.compile（Inductor 后端）`配合`CUDA Graph`来加速推理。日志中可以看到：

- compilation_config 中 mode: <CompilationMode.VLLM_COMPILE: 3>，cudagraph_mode: <CUDAGraphMode.FULL_AND_PIECEWISE: (2, 1)>，说明`vLLM`会尝试对模型进行图编译并捕获`CUDA Graph`。
- 引擎初始化时调用`_dummy_run`执行一次前向传播来`profile`显存，此时触发了`torch._dynamo`编译。

**错误日志关键信息**：
```commandline
torch._dynamo.exc.Unsupported: non-function or method super: <built-in function _disabled_torch_function_impl>
...
File "/usr/local/lib/python3.10/site-packages/vllm/model_executor/parameter.py", line 126, in __torch_function__
    return super().__torch_function__(func, types, args, kwargs)
```
`vLLM` 的自定义参数类重写了`__torch_function__`，而`torch.compile`目前无法正确处理这种动态派发机制（尤其是涉及 super() 调用内置函数时），最终抛出 RuntimeError: Engine core initialization failed。
开启`--enforce-eager`会强制`vLLM`使用`纯 Eager`模式：禁用`torch.compile`、禁用`CUDA Graph`，所有算子按动态图方式逐条执行，牺牲部分性能换取了稳定性。


### 3.2 首次启动与再次启动的差异，以及第一次请求慢、之后变快的原因

- **首次启动**：首次启动耗时较长，因为`FlagGems`中的`Triton`算子需要针对实际输入`shape`进行**JIT 编译**。例如，`silu_and_mul`、`rms_norm` 等内核在第一次执行时会触发`Triton`编译并缓存。
- **再次启动**：编译结果被缓存，服务启动时直接加载缓存的二进制内核，耗时大幅缩短（仅模型加载和 KV cache 分配）。
- **第一次请求慢**：即使服务已启动，第一个请求仍可能触发特定`shape`的编译（如`prompt`长度 256、输出 128）。后续相同或相似`shape`的请求直接复用缓存，因此变快。服务端日志中 `Prefix cache hit rate: 76.2%`，表明`KV`缓存也起到了加速作用。


## 4. 性能测试与分析

使用 `vllm bench serve` 对服务进行压测。分别扫描输出长度和输入长度，记录`TTFT`、`TPOT`、`Output token throughput`等指标。

### 4.1 扫描输出长度（固定输入长度 256）

| 输出长度 (tokens) | Mean TTFT (ms) | Mean TPOT (ms) | Mean ITL (ms) | Output tok/s |
|------------------|----------------|----------------|---------------|-------------|
| 32               | 126.04         | 99.25          | 96.14         | 9.99        |
| 128              | 128.59         | 99.00          | 98.23         | 10.08       |
| 256              | 128.34         | 98.20          | 97.82         | 10.17       |

**分析**：
- **TTFT** 基本稳定在126-129ms，不随输出长度增加而增长。符合预期：`TTFT`主要取决于`Prefill`阶段处理输入`prompt`的时间，与生成`token`数无关。
- **TPOT** 保持在98-100ms 左右，几乎不变，说明解码每个`token`的解码成本固定。
- **吞吐量** 维持在约10 tok/s，变化不大。总耗时随输出长度线性增长，但单位时间生成`token`数稳定。
- **ITL**：`token`间延迟比较稳定。

### 4.2 扫描输入长度（固定输出长度 128）

| 输入长度 (tokens) | Mean TTFT (ms) | Mean TPOT (ms) | Mean ITL (ms) | Output tok/s |
|------------------|----------------|----------------|---------------|--------------|
| 128              | 125.17         | 97.90          | 97.13         | 10.19        |
| 256              | 128.59         | 99.00          | 98.23         | 10.08        |
| 512              | 132.00         | 98.16          | 97.39         | 10.16        |
| 1024             | 139.99         | 97.61          | 96.85         | 10.21        |

**分析**：
- **TTFT 随输入长度增加而上升**：输入长度增加，`Prefill`阶段需要对更多`prompt tokens`进行并行计算，计算量增大，延迟增加。但增幅相对平缓，表明`Prefill`实现了较好的并行化。
- **TPOT 基本不变**：解码每个`token`的解码成本固定，符合预期。
- **吞吐量** 保持在10 tok/s附近，没有因为输入变长而下降。
- **ITL**：`token`间延迟比较稳定。


## 5. 实验总结

通过本次实验，我进一步理解了`vLLM`推理服务的分层架构（引擎 → 平台适配层 → 算子库 → 硬件），并掌握了在国产天数智芯加速卡上部署`Qwen3-4B`的完整流程,经过实验，我有了以下体会：

1. **FlagOS生态的价值**：通过`vllm-plugin-FL`和`FlagGems`，`vLLM`能够在不修改原生接口的情况下适配国产芯片，提供了很好的迁移性。
2. **Triton JIT编译机制**：首次运行慢、后续快的原因，以及 `--enforce-eager` 避免`CUDA Graph`兼容性问题的必要性，都是实际工程中必须面对的权衡。
3. **性能调优思路**：通过调整 `temperature`、`enable_thinking` 可以改变输出的确定性和推理链；通过扫描输入/输出长度，可以区分`Prefill`和`Decoding`阶段的性能特征。
4. **国产化现状**：本实验中的栈（天数芯卡 + vLLM 0.13.0 + FlagGems）可完成单请求推理，但高并发、多卡并行等高级特性仍不稳定。（实验环境只提供了单卡环境，并未针对并行等参数调整）
