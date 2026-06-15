# 大语言模型推理性能分析实验报告

## 一、模型结构简述

### 1.计算流程
实验以**Qwen2-0.5B-Instruct**为分析对象。该模型采用与Llama2类似的Decoder-only Transformer架构，
单个Decoder Layer的计算流程如下：
1.  **输入**：Prefill阶段是prompt经过嵌入层得到，Decoding阶段是上一层的隐藏状态`hidden_states`（形状为`[batch_size, seq_len, hidden_dim]`）。
2.  **注意力前归一化RMSNorm**：对输入进行均方根归一化，稳定训练和推理。
3.  **自注意力机制 (Self-Attention)**：
    *   **QKV线性投影**：通过三个权重矩阵`W_q`、`W_k`、`W_v`分别计算查询`Q`、键`K`和值`V`。
    *   **位置编码RoPE**：对`Q`和`K`应用旋转位置编码，注入序列的位置信息。
    *   **KV缓存更新**：将当前步的`K`和`V`追加到`KV Cache`中（Prefill阶段将整个prompt_len的`K`,`V`首次写入`KV Cache`）。
    *   **注意力计算 (Attention)**：执行缩放点积注意力`Softmax(Q*K^T / sqrt(d_k)) * V`。采用分组查询注意力（GQA），利用`KV Cache`读取历史`K`/`V`。
    *   **输出投影**：将多头注意力输出拼接并通过`W_o`矩阵投影。
    *   **残差连接**：将注意力输出与输入相加。
4.  **前馈网络 (FFN)**：
    *   **FFN前归一化RMSNorm**：对注意力输出再次进行归一化。
    *   **FFN计算**：包含线性升维、SwiGLU激活函数和线性降维。
    *   **残差连接**：将 FFN 输出与其输入相加。
5.  **输出**：经处理后的隐藏状态，传递至下一个 Decoder 层。

### 2. 计算分段方案及其理由

Decoder Layer计算可划分为以下8个关键阶段：

| 阶段 (Stage) | 包含的计算                                          | 理由                                               |
| :--- |:-----------------------------------------------|:-------------------------------------------------|
| **RMSNorm** | `rms_norm`阶段的算子。                               | 在注意力和FFN外部计算，是模型常规的归一化开销。                        |
| **RoPE** | 栈包含`apply_rotary_emb`的算子。                      | 位置编码是注意力前的一个独立的步骤，可以通过调用栈关键词区分                   |
| **Attn_proj** | `Q/K/V`和`Output`的线性投影层。                        | 均为注意力模块中的linear层，计算模式一致。                         |
| **Attntion** | `scaled_dot_product_attention`或`softmax`等核心计算。 | 注意力的核心计算部分，复杂度为 $O(n^2)$，是潜在的性能瓶颈。               |
| **kv_cache** | KV Cache 的`cat`或`update`操作。                    | 关键的内存（访存）操作，在解码阶段可能成为瓶颈。                         |
| **FFN_proj** | FFN 模块中的`gate_proj`,`up_proj`,`down_proj`线性层。  | 均为前馈网络中的linear层，计算模式一致。                          |
| **FFN_act** | FFN 模块中的`silu`激活和`*`门控运算。                      | 逐元素运算，与矩阵乘法（FFN_proj）的瓶颈特征截然不同（访存密集型 vs. 计算密集型）。 |
| **residual_add** | 注意力输出和FFN输出后的残差加法。                             | 简单的逐元素操作，代表残差连接的开销。                              |

此分段方案能有效分离计算密集型的大型矩阵乘法（`Attn_proj`,`FFN_proj`）、注意力机制的序列交互（`Attntion`）
和访存密集型操作（`kv_cache`,`RMSNorm`,`residual_add`,`FFN_act`），有助于精确定位性能瓶颈。

## 二、 Profiler 数据分析

### 实验结果汇总表

下表展示了在不同`batch_size`和`prompt_len`组合下，各阶段操作的 CUDA 耗时（单位：毫秒）。

| Batch Size | Prompt Len | Total (ms) | RMSNorm | Attn_proj | RoPE | Attntion | FFN_proj | FFN_act | residual_add | kv_cache |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | 64 | 142.74 | 23.63 | 16.08 | 21.36 | 8.04 | 57.27 | 4.63 | 5.14 | 6.57 |
| 1 | 128 | 147.03 | 23.71 | 16.07 | 21.32 | 12.13 | 57.32 | 4.68 | 5.15 | 6.66 |
| 1 | 256 | 149.50 | 23.87 | 16.25 | 21.42 | 10.08 | 60.99 | 4.84 | 5.22 | 6.83 |
| 1 | 512 | 155.86 | 23.98 | 17.24 | 21.49 | 10.53 | 64.80 | 5.30 | 5.30 | 7.23 |
| 1 | 1024 | 168.36 | 24.18 | 19.16 | 21.69 | 11.22 | 73.09 | 5.89 | 5.44 | 7.70 |
| 4 | 256 | 247.14 | 26.53 | 51.19 | 24.33 | 10.09 | 107.18 | 14.01 | 5.70 | 8.10 |
| 8 | 256 | 317.73 | 28.57 | 67.79 | 28.65 | 10.31 | 158.19 | 8.18 | 6.11 | 9.93 |

## 三、 统计图

### 固定 batch_size=1，不同 prompt_len 下的耗时占比

下图展示了batch_size=1时，不同prompt_len下的耗时百分比堆叠柱状图和总耗时变化趋势。

<img src="performance_by_batch_size.png" alt="固定batch_size=1, 不同prompt_len的性能分析" style="width:40%; max-width:900px; display:block; margin:20px 0;">

### 固定 prompt_len=256，不同 batch_size 下的耗时占比

下图展示了prompt_len=256时，不同batch_size下的耗时百分比堆叠柱状图和总耗时变化趋势。

<img src="performance_by_prompt_len.png" alt="固定prompt_len=256, 不同batch_size的性能分析" style="width:40%; max-width:900px; display:block; margin:20px 0;">

## 四、 瓶颈分析

#### 随`prompt_len`增大，哪些阶段耗时增长最明显？
*   预期结果：`Attntion`阶段应该是耗时增长最明显的阶段。自注意力机制的核心是计算`Q`和`K`的矩阵乘法，其计算和时间复杂度为 $O(n^2)$（其中 $n$ 为序列长度），因此对序列长度高度敏感。

从表格和`batch_size=1`的图表可以观察到，当`prompt_len`从 64 增长到 1024 时：
- **耗时增长最明显的阶段**：`FFN_proj`阶段。原因如下：
  - `Attention`阶段使用了`flash_attention`算子。FlashAttention通过将输入分块并在每个块上执行注意力操作，从而减少对高带宽内存（HBM）的读写操作，从$O(n^2)$
 大小降低到线性。因此实验结果与预期不同。
  - `FFN_proj`和`Attn_proj`等线性层。因为它们的计算量在固定`batch_size`下与 $n$ 呈线性关系，`FFN_proj`阶段的计算量更大。
  - `RMSNorm`,`residual_add`,`kv_cache`等访存密集型操作的耗时仅有较小增长，符合其 $O(n)$ 的计算特性。

#### 随`batch_size`增大，哪些阶段耗时几乎不变，哪些呈线性增长？

对比`prompt_len=256`时，`batch_size`从 1 增加到 8 的数据：
*   **耗时几乎不变**：`Attntion`阶段。在固定序列长度下，单次注意力的计算量是固定的，增加`batch_size`只是并行做多个独立的注意力计算，总耗时变化很小。
*   **呈线性增长**：`FFN_proj`和`Attn_proj`。矩阵乘法（GEMM）的计算量与`batch_size`成正比，当`batch_size`从 1 增加到 8，耗时呈线性增长。

#### 瓶颈推理

**在不使用`flash attention`算子时，`Decoder Layer`的核心瓶颈是`Attention`阶段注意力计算，
本实验最大的时间开销来自Decoding阶段中大量、未充分优化的、访存密集型的矩阵乘法（`FFN_proj`和`Attn_proj`），核心瓶颈是访存**

## 五、思考题

#### 1. Prefill阶段和Decoding阶段区分

可以通过分析`torch.profiler`事件中算子的调用次数和单次耗时来区分：

1.  **根据`aten::scaled_dot_product_attention`或等价算子的调用次数区分**：
    *   **Prefill 阶段只发生一次**。它处理整个输入`prompt`（一次计算所有 token 的注意力）。因此，在整个profiler中，第一次出现且输入张量维度`seq_len`等于`prompt_len`的注意力算子，属于Prefill阶段。
    *   **Decoding 阶段发生`max_new_tokens`次**。后续所有`seq_len`维度为 1的注意力算子调用，都属于 Decoding 阶段。

2.  **根据单次耗时大小区分**：
    *   Prefill阶段的注意力算子是计算密集型的，处理长序列，其单次`cuda_time`会显著高于Decoding阶段的任何一个步骤。
    *   Decoding阶段的单步计算是访存密集型的，处理单个token，耗时非常短但会被调用多次。

### 2. 利用更细粒度的GPU硬件指标进一步优化算法


1.  **增大`batch_size`可提升GPU利用率**
    *   Roofline模型用Arithmetic Intensity（算术强度FLOP/Byte）来定义算子是计算密集型还是访存密集型。
    *   Decoding阶段的`Attention`和`FFN`，计算一系列维度为`[batch_size, 1, hidden_dim]`的矩阵乘法。当`batch_size=1`时，每次计算从HBM读取的参数量（Bytes）巨大，而进行的计算量（FLOPs）相对很小，导致**算术强度极低**。此时，算子的性能完全被硬件的HBM带宽（Roofline模型中的斜坡部分）所桎梏，GPU的众多计算核心处于空闲等待数据的“挨饿”状态。
    *   所以，增大`batch_size`，可以将多个独立的计算合并为同一个矩阵乘法操作。在不显著增加参数量读取（Bytes）的情况下，大幅增加了总计算量（FLOPs），**显著提高了算术强度**。这在Roofline模型上触及更高的算力天花板，从而提升GPU的整体利用率。

2.  **矩阵乘法算子的L2 Cache Miss率较高的优化手段**

    高L2 Cache Miss率意味着计算核心大部分时间需从高延迟的HBM读取数据。针对大模型推理中的矩阵乘法，可采用以下优化手段：
    1.  **Kernel Fusion（算子融合）**：将多个连续的、访存密集的细粒度算子融合成一个 CUDA kernel。这样，中间结果可以停留在寄存器或共享内存/L1 Cache 中，无需反复写回HBM，从而大幅降低对HBM的访问次数，降低Cache Miss率。
    2.  **Flash Attention**：为Attention计算的访存问题设计，通过分块（Tiling）和重计算（Recomputation）技术，避免了在HBM和SRAM之间搬运完整的、巨大的注意力矩阵（$QK^T$），将访存复杂度从 $O(n^2)$ 降至 $O(n)$。
    3.  **量化**：使用INT8或INT4权重代替BF16/FP16。这不仅减少了模型文件的体积，而且在执行矩阵乘法时，从HBM搬运到Cache的数据量按比特数比例下降。同样的一次Cache Line读取能包含更多有效数据，有效降低Cache Miss和缓解带宽瓶颈。