# Triton 算子实验

## 实验目的

1. 了解昇腾（Ascend）NPU 软件栈的整体结构，理解其与 NVIDIA CUDA 栈的对应关系。
2. 掌握使用 `torch_npu` 在 Ascend NPU 上运行 PyTorch 程序的基本方法。
3. 学习 Triton 编程模型，理解 `@triton.jit` 装饰器、程序块（program block）、掩码加载/存储等概念。
4. 动手编写并运行三个典型 Triton 算子：向量加法、Softmax、矩阵乘法。
5. 体会 Triton 源码级跨硬件可移植性——同一份 `@triton.jit` 内核可以在 Ascend 和 NVIDIA GPU 上运行。

## 环境配置

本实验提供的标准运行环境如下：

| 组件          | 版本                                           |
| ------------- | ---------------------------------------------- |
| 硬件          | Ascend 910C（1 卡 2 Die，暴露为 2 个逻辑 NPU） |
| CPU 架构      | aarch64（鲲鹏）                                |
| CANN          | 8.3.RC2                                        |
| PyTorch       | 2.8.0（CPU build）                             |
| torch_npu     | 2.8.0                                          |
| Triton-Ascend | 3.2.0                                          |
| Python        | 3.11                                           |

备注：如果自己有卡，也可以使用自己的 NVIDIA 显卡或计算卡完成本实验。实验中所有 Triton 算子的源码在两种硬件上是完全相同的。仅环境配置步骤有所不同。如果想直接写 CUDA，也可以用 CUDA 在 N 卡上完成本实验。

如果可以，强烈建议在实验平台的 Ascend NPU 上和 N 卡上都试一试！

### 实验平台

如果使用实验平台，实验平台已预装 CANN、PyTorch 和 `torch_npu`，但似乎还有点问题，需要完成以下修复步骤。

实验环境默认配置了代理，但该代理似乎是用不了的。如果真的用不了，那么就需要在每次打开终端时执行以下命令清除代理。或者写进 `~/.bashrc` 里。

```bash
export http_proxy=""
export https_proxy=""
```

环境中预装了 torch 和 torch-npu 但是可能没有预装 triton 。需要安装一下 `triton-ascend`。因为没配置代理，所以临时指定一下源。

```bash
pip uninstall triton -y
pip uninstall triton-ascend -y
pip install triton-ascend -i https://mirrors.aliyun.com/pypi/simple/
```

每次打开新终端时，需要执行以下命令使 NPU 相关环境变量生效。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

最后直接用提供的代码验证环境。

```bash
python 00_check_env.py
```

如果输出 `All checks passed`，则环境配置成功了，可以开始实验。

### NVIDIA

如果使用 NVIDIA GPU，请按以下步骤安装依赖。

前往 https://developer.nvidia.com/cuda-downloads 下载并安装与你的 GPU 驱动兼容的 CUDA 版本（推荐 CUDA 12.x）。安装完成后验证：

```bash
nvcc --version
nvidia-smi
```

然后安装 CUDA 版本的 pytorch，参考 https://pytorch.org/get-started/locally/ 选择对应的安装命令，比如：

```bash
pip install torch torchvision torchaudio -i https://download.pytorch.org/whl/cu121
```

然后安装 triton

```bash
pip install triton
```

如果是 N 卡，那么把代码框架中所有 `"npu"` 替换为 `"cuda"`，将 `torch.npu` 替换为 `torch.cuda` 就行了，还有就是把 `torch_npu` 删了就行。可以先按照这个原则改一下 `00_check_env.py` ，然后测试环境配置。

## 实验内容

### NPU Hello

Ascend NPU 是华为推出的面向 AI 计算的专用处理器，广泛应用于国内 AI 训练与推理场景。PyTorch 通过 `torch_npu` 扩展包支持 Ascend NPU，其设备 API 与 CUDA 高度对称——绝大多数情况下，只需将代码中的 `cuda` 替换为 `npu` 即可完成迁移。

Triton 同样支持在 Ascend NPU 上运行，由华为维护的 `triton-ascend` 后端负责将 Triton kernel 编译为 NPU 可执行的指令。其编程模型与 CUDA 后端完全一致，本实验后续的 Triton kernel 代码无需为 NPU 做任何修改，只需确保环境中安装了正确版本的 `triton-ascend` 即可。

本脚本演示如何将一段 CUDA 风格的 PyTorch 代码迁移到 NPU。打开文件，找到 `matmul_on_device` 函数中的 `TODO` 块，你只需将 4 处 `"cuda"` 改为 `"npu"`、将 `torch.cuda` 改为 `torch.npu`，其余逻辑完全相同。如果你用的是 N 卡，那么忽略这一小节就行，直接做向量加法。

完成后运行：

```bash
python 01_torch_npu_hello.py
```

若输出包含矩阵乘法耗时以及 "Output shape and dtype correct."，那么本小节的任务完成。

### 向量加法

Triton 是一种面向 GPU 的高性能计算编程语言，由 OpenAI 开发。

与 CUDA 以线程为最小并行单元不同，Triton 以程序实例（program instance）为单元。每个程序实例负责处理一段连续的数据块，块内的向量化操作由编译器自动完成，开发者无需手动管理线程束细节。

启动 kernel 时，GPU 会并发执行多个程序实例，每个实例通过 `tl.program_id(axis=0)` 获取自己的唯一编号（类比 CUDA 的 `blockIdx.x`），进而确定自己负责的数据范围。

当数据总量不能被块大小整除时，最后一个实例会出现越界偏移，Triton 通过向 `tl.load` / `tl.store` 传入布尔掩码（mask）来屏蔽越界访问，这是 Triton 编程中处理边界的标准做法。

我们首先使用 Triton 实现一个向量加法。我们已经搭好了框架，你需要在 `add_kernel` 函数的 `TODO` 块中完成以下步骤：

1. 通过 `tl.program_id(axis=0)` 获取当前程序实例在第 0 轴上的编号（类比 CUDA 的 `blockIdx.x`），作为当前程序块的 ID。
2. 计算本实例负责的元素偏移量向量。起始偏移为 `pid * BLOCK_SIZE`，加上 `tl.arange(0, BLOCK_SIZE)`（即 `[0, 1, ..., BLOCK_SIZE-1]`）就能生成长度为 `BLOCK_SIZE` 的块内偏移量，从而得到每个元素的全局地址 `offsets`。
3. 构建布尔掩码：对偏移量向量逐元素判断 ，只需要写 `mask = offset < n_elements` 就可以由上面的 `offset` 偏移向量得到布尔掩码向量。以防止当数组长度不是 `BLOCK_SIZE` 整数倍时，最后一个程序实例访问越界内存。
4. 使用 `tl.load(ptr + offsets, mask=mask)` 分别从全局内存中加载 `x` 和 `y` 的对应元素，掩码保护越界通道是不会被读取的。
5. 计算 `x + y`，并使用 `tl.store(ptr + offsets, value, mask=mask)` 将结果写回 `output` 的对应位置。

完成后运行：

```bash
python 02_vector_add_triton.py
```

若输出 PASS 且最大绝对误差为 `0.00e+00`，那么本节任务完成。

### Softmax

Softmax 是深度学习中最常用的激活函数之一，通常用于多分类问题的输出层。其作用是将一个实数向量转换为概率分布——输出的每个元素均为正数，且所有元素之和为 1。其公式为：
$$
\text{softmax}(x_i) = \frac{e^{x_i}}{\sum_{j} e^{x_j}}
$$


但是如果直接按照这个公式计算的话，当输入向量中存在较大的值时，$e^{x_i}$ 会产生浮点溢出（`inf`）。在计算机中，为了避免指数值过大导致的溢出问题，通常会对输入向量做一个归一化处理。具体来说，我们会先计算输入向量中的最大值，然后将每个元素减去这个最大值，将所有元素平移到小于等于 0 的范围。这样可以保证指数值不会过大，从而避免溢出问题。
$$
\text{softmax}(x_i) = \frac{e^{x_i - m}}{\sum_{j} e^{x_j - m}}, m=\text{max}\ x_i
$$


本节任务是，需要对一个形状为 $M \times N$ 的矩阵，对每一行独立地计算数值稳定的 Softmax，并与 `torch_npu` 的库实现进行性能对比。

我们在 Triton 上，可以令每个程序实例负责矩阵的一行。对于第 `row_idx` 行，程序实例需依次完成以下的步骤。

第一步：从全局内存加载一行数据。

- 当前程序实例处理第 `row_idx = tl.program_id(0)` 行，该行起始地址为 `input_ptr + row_idx * input_row_stride`

- 用 `tl.arange(0, BLOCK_SIZE)` 生成列偏移量 `col_offsets`，并构建掩码屏蔽越界列（`col >= n_cols`）

- 用输入参数的 `input_ptr` 、上述计算的起始地址和偏移量，计算 `input_ptrs`，加载时传入 `other=-float("inf")`，使 mask 为 False 的位置 被填充为 other ，从而在后续求最大值时被自然忽略：
  ```
  row = tl.load(input_ptrs, mask=mask, other=-float("inf"))
  ```

  第二步：计算数值稳定的 Softmax 并写回

- 用 `tl.max(row, axis=0)` 求行最大值，然后将每个元素减去它，以防止指数溢出
- 用 `tl.exp(...)` 逐元素求指数，再用 `tl.sum(..., axis=0)` 求和，相除得到 Softmax 输出
- 最后将结果用 `tl.store` 写回 `output_ptr + row_idx * output_row_stride`，同样施加掩码

完成后，运行：

```bash
python 03_softmax_compare.py
```

脚本将输出各输入规模下 Triton kernel 与 `torch_npu` 库实现的性能对比表。

### Triton 矩阵乘法

矩阵乘法是计算密集型算子的典型代表，也是深度学习中最核心的操作之一。在 GPU、NPU 等加速设备上跑矩阵惩罚，一般都是要分块。那么为什么要分块？

对于 C = A @ B（A 形状为 M×K，B 为 K×N），朴素实现需要对 C 的每个元素遍历整个 K 维，访存量极大。GPU/NPU 的全局内存访问延迟远高于寄存器，因此性能瓶颈往往在访存而非计算。

分块的思路是：把输出矩阵 C 切成若干 BLOCK_M × BLOCK_N 的小块，每个程序实例只负责其中一块。计算这一块时，沿 K 维以步长 BLOCK_K 循环，每次取 A 的一个 BLOCK_M × BLOCK_K 瓦片和 B 的一个 BLOCK_K × BLOCK_N 瓦片，在寄存器中完成小矩阵乘并累加，直到 K 维走完。每块数据从全局内存只需加载一次，显著降低了访存压力。

框架代码已经完成了程序实例的定位和指针初始化：

```python
pid_m = tl.program_id(0)      # 该实例负责 C 的第 pid_m 行块
pid_n = tl.program_id(1)      # 该实例负责 C 的第 pid_n 列块

offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)   # 行偏移向量
offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)   # 列偏移向量
offs_k = tl.arange(0, BLOCK_K)                      # K 维偏移向量

a_ptrs = a_ptr + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn)
```

`a_ptrs` 是一个 BLOCK_M × BLOCK_K 的指针矩阵，指向 A 当前瓦片的每个元素；`b_ptrs` 同理。

每次循环结束后，这两组指针会沿 K 维向右/向下移动一步。

你需要在 `YOUR CODE HERE` 区域补全中间的循环体，以及最开始的累加器初始化。

第一处：初始化累加器

声明一个形状为 `(BLOCK_M, BLOCK_N)` 的全零 float32 张量。它常驻寄存器，贯穿整个 K 维循环，最终才一次性写回全局内存。

API参考：`tl.zeros(shape, dtype=tl.float32)`

第二处：K 维循环体

在 `for k in range(0, tl.cdiv(K, BLOCK_K)):` 内需要完成四件事：

- 构建 `a_mask` 和 `b_mask`，处理 K 不能被 BLOCK_K 整除时的边界，越界位置填 `other=0.0`（填零不影响累加结果）
- 用 `tl.load` 分别加载当前步的 A、B 瓦片
- 用 `tl.dot(a, b)` 完成瓦片矩阵乘并累加到 `acc`
- 将 `a_ptrs` 和 `b_ptrs` 分别沿 K 维前进一个 BLOCK_K 步长

完成后运行：

```bash
python 04_matmul_compare.py
```

脚本将输出不同规模下 Triton 与 `torch.matmul`（调用 CANN 库，相当于 NVIDIA 平台上的 cuBLAS）的性能对比。本节的实现是朴素分块版本，性能与厂商库可能存在差距——这正是后续性能调优实验的起点。

后续可以思考以下几个调优方向：

- 块大小选择。BLOCK_M、BLOCK_N、BLOCK_K 的组合直接影响寄存器占用和访存效率。块太小会导致每次 `tl.dot` 的计算量不足，块太大会导致寄存器溢出到片外内存。可以针对不同的输入形状（如 M、N、K 各自的大小和整除关系）选择不同的分块组合，文件末尾的 Try-it-yourself 部分已经给出了几个建议值供对比。
- 程序实例的排列顺序。默认的 `(pid_m, pid_n)` 线性排列不一定是访存最友好的顺序。对大矩阵而言，将相邻程序实例安排在 L2 缓存覆盖范围内（例如 Z 形或分组排列）可以提高 A、B 瓦片的复用率。
- 流水线预取。在当前循环步计算的同时，提前发起下一步的全局内存加载，隐藏访存延迟。Triton 的 `tl.prefetch` 或软件流水线机制可以实现这一点。
- 数据类型：如果计算任务对精度要求低（比如 AI），将输入切换为 float16 可以在支持半精度矩阵单元的硬件上获得显著加速，Ascend 的 Cube Core 对 float16 有专门优化。

### Add + RMSNorm 算子融合

深度学习模型的推理与训练性能瓶颈往往不在算术计算，而在显存带宽（HBM bandwidth）。以 Transformer 架构为例，一次前向传播中存在大量形如"读取张量 → 做一个简单操作 → 写回 → 再读取 → 做另一个操作 → 写回"的流程。每一次读写都要走一趟 HBM，而 HBM 的带宽远低于片上计算单元的吞吐量。

算子融合（Operator Fusion）的思路是：将多个逻辑上独立但数据依赖紧密的算子合并为单一 Kernel，让中间结果留在寄存器或片上缓存中，完全省掉中间的 HBM 读写。这是高性能推理框架（如 FlashAttention、vLLM、TensorRT-LLM）中最核心的优化手段之一。

RMSNorm 与残差连接是现代大型语言模型（如 LLaMA 系列）的核心组件，几乎在每个 Transformer 层都成对出现，形式固定，是算子融合的经典目标。

逐算子执行时，完成一次残差加法 + RMSNorm，需要对同一份数据进行三次 HBM 读、两次 HBM 写；融合后只需一次读、一次写，在带宽受限场景下可带来显著加速。

本节实现的融合 Kernel 完成以下两步计算。

第一步：in-place 更新残差流
$$
r_i \leftarrow x_i + r_i
$$
其中 $x$ 为当前子层的输出，$r$ 为贯穿整个网络的残差流。更新后的 $r$ 既作为下一层残差的起点，也是归一化的输入。

第二步：对更新后的残差做 RMSNorm

首先计算该行的均方根。
$$
\text{RMS}(r) = \sqrt{\frac{1}{N} \sum_{i=1}^{N} r_i^2 + \epsilon}
$$
其中 $\epsilon$ 是防止除零的小常数（通常可以取 $10^{-6}$），$N$ 是归一化维度的长度。

然后用可学习的缩放参数 $w$（形状为 [N]）逐元素加权输出：
$$
y_i = \frac{r_i}{\text{RMS}(r)} \cdot w_i
$$
两步计算中，更新后的 $r$ 始终留在寄存器内，不落回显存，这正是融合的关键所在。

实验要求如下：

| 要求         | 说明                                                         |
| ------------ | ------------------------------------------------------------ |
| 支持数据类型 | float32（必须）；bfloat16（可选）                            |
| 输入形状     | 任意 [M, N]，N 常见取值 4096 / 8192，但需支持任意值          |
| 正确性       | 与 PyTorch 逐步计算结果最大绝对误差 $< 2\times10^{-5}$（float32） |
| 融合程度     | 单次 Kernel 完成加法与归一化                                 |
| 边界处理     | 当 N 不是 BLOCK_SIZE 整数倍时，用 mask 保护越界访问          |
| RMS 计算     | 使用 `tl.rsqrt` 而非先求平方根再取倒数                       |

如果要实现 bfloat16，需要注意，bfloat16 的精度远低于 float32，直接在 bfloat16 下累加 $\sum r_i^2$ 会有显著误差。所以需要在 Kernel 内部加载后立即用 `tl.cast(x, tl.float32)` 提升为 float32 进行累加，写回前再转换回 bfloat16。

你需要实现下面的接口函数：

```python
def fused_add_rms_norm(x: torch.Tensor, residual: torch.Tensor,
                       weight: torch.Tensor, eps: float = 1e-6
                       ) -> tuple[torch.Tensor, torch.Tensor]:
    """
    参数：
        x        : shape [M, N]，当前子层输出
        residual : shape [M, N]，残差流（将被 in-place 更新）
        weight   : shape [N]，RMSNorm 可学习缩放参数
        eps      : 防止除零的小常数
    返回：
        y        : shape [M, N]，RMSNorm 输出，送入下一个子层
        residual : shape [M, N]，更新后的残差流，供更后面的层使用
    """
```

Kernel 本身的签名、BLOCK_SIZE 选择以及 grid 计算均由你自己决定。每个程序实例负责矩阵的一行，是自然的划分方式。

最后你需要自己编写测试代码验证正确性，将 `fused_add_rms_norm` 的输出与以下 PyTorch 参考实现进行比对：

```python
def reference_fused_add_rms_norm(x, residual, weight, eps=1e-6):
    residual = x + residual
    rms = torch.sqrt((residual ** 2).mean(dim=-1, keepdim=True) + eps)
    y = (residual / rms) * weight
    return y, residual
```

分别对 $y$ 和更新后的 `residual` 用 `torch.max(torch.abs(...))` 计算最大绝对误差。建议至少覆盖以下测试用例：

| 用例   | M    | N    | 说明                          |
| ------ | ---- | ---- | ----------------------------- |
| 基本   | 16   | 4096 | 标准 LLaMA 维度               |
| 大 N   | 4    | 8192 | 较宽的隐层                    |
| 不对齐 | 8    | 1000 | N 不是 2 的幂，触发 mask 路径 |
| 单行   | 1    | 4096 | 边界情况                      |

参考前几节的做法，用循环多次测量取平均，输出 Triton kernel 与逐算子 PyTorch 实现的耗时对比。性能对比不作为评分标准，但实验报告中需要贴出结果并简要分析。

## 思考题

请在实验报告中回答以下问题。

1. 在 `02_vector_add_triton.py` 中，若去掉 `mask = offsets < n_elements` 这一行，并在 `tl.load` 和 `tl.store` 中不传入 `mask` 参数，会发生什么？在什么情况下不会出现问题，在什么情况下一定会出现问题？

2. 在 `03_softmax_compare.py` 的性能对比表中，Triton 实现在某些输入规模下可以接近甚至超过 `torch_npu`（CANN 库实现）。请从内存访问模式的角度解释：为什么一个简短的 Triton 内核有机会与高度优化的厂商库竞争？Triton 的 Softmax 相对 PyTorch 逐算子实现有何内存访问上的优势？

3. 在 `04_matmul_compare.py` 中，矩阵乘法的分块大小 `BLOCK_M`、`BLOCK_N`、`BLOCK_K` 对性能有显著影响。`BLOCK_K` 增大时性能先提升后趋于平稳，请解释：(1) 为什么增大 `BLOCK_K` 初期会带来提升？(2) 为什么超过某个阈值后继续增大 `BLOCK_K` 不再有收益？

4. （选做）算子融合一节中 Kernel 对 `residual` 做了 in-place 更新，即写回的地址与读取的地址相同。请思考：在 Triton 的编程模型下，同一个程序实例内先读后写同一块内存是否安全？如果将 grid 从"每行一个程序实例"改为"每行多个程序实例共同处理"，in-place 更新会引入什么新的问题，应如何解决？

## 提交内容

请提交补全完成后的三份代码：

```
02_vector_add_triton.py
03_softmax_compare.py
04_matmul_compare.py
```

以及自己实现的 Add + RMSNorm 算子融合代码。

（如果用 CUDA 完成实验，就提交相同功能的 cu 文件）

然后提交一个实验报告（PDF 格式），简述实验环境、实验过程等内容，给每个脚本运行结果截图贴上，解答三个思考题。最后写一点儿实验总结，比如可以谈谈对 Triton 编程模型 、 Ascend NPU 软件栈的理解与体会。

把所有的内容打个包，交 obe 上。

