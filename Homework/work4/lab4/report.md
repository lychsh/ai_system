# 实验报告：`Triton`算子实验

## 一、实验环境

Current environment:
- GPU: NVIDIA GeForce RTX 4090 (24GB)
- CUDA Version: 13.0
- PyTorch: 2.5.1+cu124
- Triton: 3.1.0
- Python: 3.12.3
- OS: Linux (x86_64)


## 二、实验内容

### 实验 00-01：环境验证与第一个`Triton`程序

#### 实验过程
- 运行`00_check_env.py`，验证环境配置；
- 运行`01_torch_npu_hello.py`。

#### 输出结果
- `00_check_env.py`输出`All checks passed`,环境正确；
- `01_torch_npu_hello.py`输出正确：

<img src="figures/00_output.png" alt="实验00输出" width="500"/>

<img src="figures/01_output.png" alt="实验01输出" width="500"/>

实验完成。

---

### 实验 02：向量加法（Vector Add）

#### 实现过程
本实验完成一个最基础的`Triton`内核——逐元素向量加法。内核`add_kernel`实现了以下步骤：

1. **获取程序 ID**：获取当前 program 沿轴 0 的索引。
```python
pid = tl.program_id(axis=0)
```
2. **计算元素偏移**：计算该 program 负责的元素索引向量。
```python
offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
```
3. **构建掩码**：处理末尾块可能不足`BLOCK_SIZE`的情况。
```python
mask = offsets < n_elements
```
4. **加载数据**：从全局内存读取输入向量。
```python
x_vals = tl.load(x_ptr + offsets, mask=mask)
y_vals = tl.load(y_ptr + offsets, mask=mask)
```
5. **计算并存储**：执行向量加法并写回全局内存。
```python
output_vals = x_vals + y_vals
tl.store(output_ptr + offsets, output_vals, mask=mask)
```

实验中设置总元素数`n_elements`为98,432（非`BLOCK_SIZE=1024`的整数倍），以验证掩码逻辑。

#### 实验结果
实验输出如下：

<img src="figures/02_output.png" alt="实验02输出" width="500"/>

- **正确性**：对比 PyTorch 的`x + y`与`Triton`内核输出，输出`PASS`，计算正确。
- **观察**：
  - 将`BLOCK_SIZE`从 1024 改为 512 后首次运行会有短暂停顿，这是`Triton`因编译期常量变化触发的 **JIT 重编译**。
  - 连续运行同一脚本两次，第二次运行时间明显缩短，因为编译内核被缓存于`~/.triton/cache/`。

---

### 实验 03：Softmax 实现与性能对比

#### 实现过程
本实验对一个形状为`M×N`的矩阵编写一个按行计算 softmax 的`Triton`内核，并与`torch`库的`torch.softmax`做性能对比。

**内核设计**：每个 program 处理一行，行内并行度由`BLOCK_SIZE`保证（取不小于列数的最小 2 的幂）。为了防止指数溢出，
采用`softmax(x) = exp(x - max) / sum(exp(x - max))`，`max`为行内最大值。

内核实现主要步骤如下：
1. 加载行数据，越界列用`other=-float("inf")`掩蔽，后续`softmax`运算自然忽略它们。
```python
    row = tl.load(input_row_ptrs, mask=mask, other=-float("inf"))
```
2. 计算数值稳定的`softmax`：
```python
    row_max = tl.max(row, axis=0)
    exp_row = tl.exp(row - row_max)
    exp_sum = tl.sum(exp_row, axis=0)
    softmax_output = exp_row / exp_sum
```
3. 用`tl.store`存储到`output_ptr + row_idx * output_row_stride + col_offsets`中。

#### 实验结果
通过benchmark循环多次测量取平均，得到实验结果如下：
1.使用torch.float32:

<img src="figures/03_performance_float32.png" alt="实验03性能对比" width="700"/>

2.使用torch.float16:

<img src="figures/03_performance_float16.png" alt="实验03性能对比" width="700"/>

从实验结果可得出：
- **正确性**：各组数据在允许误差下，`Triton`输出与`torch.softmax`相同，计算正确。
- **性能对比**：几十行 Python 写成的`Triton`softmax 即可获得与torch库算子相当的性能，
              充分体现`Triton`的**生产力优势**。
- **观察**：
  - 随着行宽增大，`Triton`的并行效率提升；
  - 在float16下带宽压力减小，性能进一步提升。小矩阵不明显，大矩阵下有效减小带宽压力，提升明显。

---

### 实验 04：矩阵乘法（Matmul）与优化

本实验从基础分块矩阵乘法出发，逐步引入三项优化：**流水线预取**、**程序实例分组执行顺序**以及**块大小调优**，分析它们对性能的影响。

#### 4.1 基础实现
##### 实现过程
矩阵乘法是典型的`计算密集型`算子，性能瓶颈受限于访存，通过分块可以显著降低访存压力。
基础内核采用简单的输出分块（输出矩阵C->若干`BLOCK_M×BLOCK_N`小块）、在K维上归约循环：

- `launcher`使用二维网格`grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))`,每个程序实例处理一个`(pid_m, pid_n)`小块。
- `matmul kernel`: 构造行、列偏移向量和K维偏移向量，找到小块指针；循环沿K维每次移动一步（块），执行小块的矩阵乘法并累加到累加器(`acc`)中，
                   最后将累加结果保存到输出矩阵。主要代码如下：
```python
acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
for k in range(0, K, BLOCK_K):
    a_block = tl.load(a_ptrs, mask=mask_a, other=0.0)
    b_block = tl.load(b_ptrs, mask=mask_b, other=0.0)
    acc += tl.dot(a_block, b_block)

    a_ptrs += BLOCK_K * stride_ak
    b_ptrs += BLOCK_K * stride_bk
```

##### 实验结果
实验输出如下：
1. torch.float32:

<img src="figures/04_base_correctness_float32.png" alt="基础matmul正确性" width="500"/>

2. torch.float16:

<img src="figures/04_base_correctness_float16.png" alt="基础matmul正确性" width="500"/>


- **正确性**：允许误差下，`matmul kernel`与`torch.matmul`结果相同，计算正确。
- **性能对比**：手动实现的`matmul kernel`距离`torch.matmul`仍有差距。对小矩阵乘法，带宽压力小，差距明显；对大矩阵乘法，性能瓶颈主要是带宽，差距较小。
- **精度影响**：输入矩阵切换为float16，大矩阵乘法获得显著加速，小矩阵乘法加速有限。

#### 4.2 优化一：软件流水线预取（Prefetch）
##### 实验过程
**优化方式**：在 K 循环中，将下一迭代所需的数据加载与当前迭代的`tl.dot`计算重叠，实现如下：
1. **初始化**：加载当前程序实例负责的`第0块`数据，并构造`第1块`的指针
2. **循环**： 
      - 执行当前块的`tl.dot`,累加到累加器`acc`；
      - 同时发出下一块的`prefetch`指令，使数据搬运与矩阵乘计算并行。

##### 实验结果
输出显示：
```commandline
AttributeError: module 'triton.language' has no attribute 'prefetch'
```
查找后发现，Triton的prefetch功能是通过编译器自动优化实现的。[Triton's Prefetching and Asynchronous Operations](https://deepwiki.com/triton-lang/triton/4.5-prefetching-and-asynchronous-operations)。

#### 4.3 优化二：分组执行顺序
##### 实验过程
程序实例默认的排列顺序可能导致部分块在`cache`反复加载驱逐，造成访存浪费。因此考虑使用相邻块分组执行的顺序，将相
邻程序实例安排在L2缓存覆盖范围内，以提高小块的复用率，优化如下：
1. grid使用`grid = (num_groups_m, num_groups_n, programs_per_group)`：将相邻的`GROUP_SIZE`个块分为一组，确保先执行组内的程序实例。
2.`grouped matmul kernel`:
   - 获取行、列组偏移和组内ID：
    ```python
       group_m = tl.program_id(2)         # Group ID in M direction
       group_n = tl.program_id(1)         # Group ID in N direction
       intra_group_id = tl.program_id(0)  # ID within group
    ```
     - 通过`num_groups_m`和`num_groups_n`计算`pid_m`和`pid_n`，其他步骤与基础`matmul kernel`一致。

##### 实验结果
通过`benchmark_triton_order`比较`matmul_triton_grouped`与基础的`matmul_triton`性能结果如下：

<img src="figures/04_grouping.png" alt="分组顺序性能对比" width="600"/>

分组执行顺序并没有提升，额外的计算消耗反而使计算效率有所降低。与AI battle猜测是由于程序实例的并行执行不能保证执行顺序按照grid顺序，分组执行没有实际生效。
考虑到小矩阵乘法，实际是一次加载更多的block数据到缓存/寄存器中，性能持平或略有提升，大矩阵乘法则略微降低。

#### 4.4 优化三：块大小调优
##### 实验过程
**优化方式**：调用`benchmark_triton_block_configs`，遍历多组矩阵规模和不同的`(BLOCK_M, BLOCK_N, BLOCK_K)`组合，测量执行时间，考察块大小对性能影响。

##### 实验结果
结果如下：

<img src="figures/04_block_tuning.png" alt="块大小调优" width="600"/>

从实验结果可以看出：
- 增大`BLOCK_K`能提高每次迭代的计算量，增加算术强度，减少循环开销，但过大会增加寄存器压力，导致部分矩阵片外存储，增加访存开销。
- `BLOCK_M`和`BLOCK_N`决定了输出块大小，适当增大可提升并行度，但受限于`cache`内存。

---

### 实验 05：融合算子——残差加法 + RMSNorm

#### 实现过程
在`Transformer`等模型中，残差连接后紧跟`RMSNorm`是常见模式。分开执行会增加带宽开销。融合算子将中间结果保留在寄存器或者缓存中，能有效降低HBM带宽开销。
本实验尝试`residual add`和`RMSNorm`的算子融合。实现`fused_add_rmsnorm_kernel`算子内核步骤如下：
1. 加载输入`x`和`residual`的当前行。
2. 计算更新后的残差值`r = x + residual`（数据为float16时先提升为float32保证计算精度,计算后再转回float16）。
3. 计算`sum(r^2)`，除以 N 得到均方值，再求`inv_rms = rsqrt(mean_sq + eps)`。
4. 归一化并应用可学习权重`weight`：`r * inv_rms * weight_vals`。
5. 将更新后的`residual`和最终输出写回内存。

所有中间张量（`r`,`r^2`, 求和结果）均保持在寄存器或`cache`上缓存，避免冗余HBM访存。

#### 实验结果

<img src="figures/05_performance.png" alt="融合算子性能" width="600"/>

- **正确性**：与PyTorch分步实现的参考输出对比，在运行误差下，计算正确。

- **性能**：融合算子有效去除了中间HBM读写，在带宽敏感的场景下取得加速。

---

## 三、思考题

### 思考题 1
**问题**：在`02_vector_add_triton.py`中，若去掉`mask = offsets < n_elements`这一行，并在`tl.load`和`tl.store`中不传入`mask`参数，
会发生什么？在什么情况下不会出现问题，在什么情况下一定会出现问题？

**回答**：
- **会发生什么**：去掉掩码后，`tl.load`和`tl.store`会访问所有`pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)`计算出的地址。
- **一定出现问题**：当总元素数`n_elements`不是`BLOCK_SIZE`的整数倍时，最后一个 program 的偏移量会超出实际分配的张量边界，造成越界访问。
- **不会出现问题**：当总元素数`n_elements`是`BLOCK_SIZE`的整数倍时，则不会造成越界访问。

### 思考题 2
**问题**：在`03_softmax_compare.py`的性能对比表中，Triton 实现在某些输入规模下可以接近甚至超过`torch_npu`（CANN 库实现）。请从内存访问模式的角度解释：
为什么一个简短的 Triton 内核有机会与高度优化的厂商库竞争？Triton的Softmax相对PyTorch逐算子实现有何内存访问上的优势？

**回答**：
- **竞争的可能性**：`Softmax`属于`内存密集型`算子，性能瓶颈主要在显存带宽而非计算单元。因此，即便CANN库对计算做了深度优化，如果内存访问效率相近，
Triton内核没有额外框架开销，也能拥有竞争的可能。
- **内存访问优势**：`PyTorch`的`softmax`通常分解为 x.max、x - max、exp等多个独立算子,中间结果需要写回HBM再被下一个算子读取，而Triton内核通过
`算子融合`将所有中间变量保持在寄存器或`cahce`上缓存,显著降低了HBM带宽占用.

### 思考题 3
**问题**：在`04_matmul_compare.py`中，矩阵乘法的分块大小`BLOCK_M`、`BLOCK_N`、`BLOCK_K`对性能有显著影响。`BLOCK_K`增大时性能先提升后趋于平稳，
请解释：（1）为什么增大`BLOCK_K`初期会带来提升？（2）为什么超过某个阈值后继续增大`BLOCK_K`不再有收益？

**回答**：
- **初期提升的原因**: 矩阵乘法内核的每次`K`循环迭代加载A、B矩阵的`BLOCK_M × BLOCK_K`小块，增大`BLOCK_K`使得单次迭代完成更多乘加运算，减少访存开销，同时总循环次数减少，控制开销减少。
- **后续趋于平稳**：超过一定阈值后，瓶颈从访存转向寄存器压力。暂存的中间数据增多，超出寄存器内存时，部分变量暂存到内存或者HBM中，反而增加延迟。

### 思考题 4
**问题**： 算子融合一节中`Kernel`对`residual`做了`in-place`更新，即写回的地址与读取的地址相同。请思考：在Triton的编程模型下，同一个程序实例内先读后写同一块内存是否安全？
如果将grid从“每行一个程序实例”改为“每行多个程序实例共同处理”，`in-place`更新会引入什么新的问题，应如何解决？

**回答**： 
- **安全问题**：同一个program实例内部的指令按顺序执行，先读后写同一块内存不存在数据竞争，`in-place`更新是安全的。
- **解决方法**：每行多个program实例共同处理，`in‑place`更新会引入数据一致性问题。需要进行跨program的通信，通过全局同步或原子操作合并。

---

## 四、实验总结

通过本次实验，我对**`Triton`编程模型**和**Ascend NPU软件栈**有了以下几点深刻体会：

1. **`Triton`的生产力**：`Triton`允许开发者用Python编写高性能GPU/NPU内核，大大降低了算子开发门槛。

2. **性能调优的关键**：通过矩阵乘的优化实验，我理解了块大小选择、软件流水线预取、分组顺序等策略对实际性能的影响。`Triton`为算子开发提供高层抽象，但仍需理解底层特性进一步优化。

3. **融合算子的价值**：在内存受限的推理场景中，将多个操作融合为一个内核可以大幅减少HBM访问，提升能效。

总之，`Triton`为AI开发者提供了高效、灵活的自定义算子开发路径，既保留了Python的开发效率，又通过JIT编译和自动调优实现了接近硬件的性能。

