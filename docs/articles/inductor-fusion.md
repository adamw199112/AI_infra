---
view: article
order: 80
title: TorchInductor 如何把三个算子变成一个循环？
description: 从算子依赖推导逐点融合的数组读写量，在 CPU 上编译真实代码，核对单输出、双输出和训练时的差异。
section: inductor
level: 实战
minutes: 16
---

> 先读 [第 79 课 · AOTAutograd 要给反向图留下什么？](./aot-autograd.md) 和 [第 19 课 · GPU 访存优化](./memory-access.md)

同一个表达式 `y = relu(x * 2 + 1)`，在计算图里依次出现乘法、加法和 ReLU。运行时需要创建几条数组？如果调用者还要取回乘法结果，会不会让整个融合失效？先算清楚每种方案的读写量，再到生成代码里找证据。

## 从张量节点走到循环

```mermaid
graph LR
    A[张量计算图] --> B[确定迭代范围与索引]
    B --> C[分析数据依赖]
    C --> D[安排循环与缓冲区]
    D --> E[生成并调用 CPU 内核]
```

TorchInductor 接到一张图后，可以把支持的张量运算转成带索引的计算，分析哪些值需要保留、哪些循环可以放到一起执行。在本课的一维连续数组上，每个位置只依赖相同位置的输入。无需等待完整的乘法结果，便能继续计算这个位置的加法和 ReLU。

假设三个操作各自遍历整条数组，流程如下。这里的伪代码只展示逻辑读写。

```text
遍历 i，写入 u[i] = x[i] * 2
遍历 i，写入 v[i] = u[i] + 1
遍历 i，写入 y[i] = max(v[i], 0)
```

若把同一位置的计算放在一轮循环内，u 和 v 可以成为临时值。即使需要返回 u，也可以在当前循环内多写一次，随后继续使用手上的乘积算出 y。

```text
遍历 i
    t = x[i] * 2
    若需要第二个输出，写入 u[i] = t
    写入 y[i] = max(t + 1, 0)
```

实际后端可能使用向量指令一次处理多个位置，也可能使用外部库。`fullgraph=True` 要求 Dynamo 成功捕获完整的函数图，不能据此判断生成了几段机器代码。

## 实验 · 哪些中间值必须写回

一条长度为 262,144 的 FP32 数组占 $262144\times4=1048576$ 字节，恰好 1 MiB。先只算前向推理。规定每个切分点让上游把整条数组写回，下游再完整读一次。忽略标量常数、分配器和循环控制开销。

初始账目只有读取 x、写入 y。乘法之后和加法之后各可设置一个切分点。若额外返回 u，需要把 u 写到数组里，但之前已经写过时直接复用。下面程序把每次读和写列出来。

```python
from itertools import product

def traffic(cut_mul, cut_add, extra, n=262144):
    reads, writes = ["x"], ["y"]
    if cut_mul:
        reads.append("u")
    if cut_mul or extra:
        writes.append("u")
    if cut_add:
        writes.append("v")
        reads.append("v")
    size = (len(reads) + len(writes)) * n * 4
    return reads, writes, size

for mul, add in product((False, True), repeat=2):
    for extra in (False, True):
        reads, writes, size = traffic(mul, add, extra)
        print(mul, add, extra, reads, writes, size / 2**20)
assert traffic(False, False, False)[2] == 2 * 2**20
assert traffic(False, False, True)[2] == 3 * 2**20
assert traffic(False, True, True)[2] == 5 * 2**20
assert traffic(True, True, True)[2] == 6 * 2**20
```

|切分位置|只返回 y|返回 y 和 u|为什么会有差异|
|---|---:|---:|---|
|都不切|2 MiB|3 MiB|多写 u，直接用局部乘积继续算|
|只在乘法后|4 MiB|4 MiB|u 已写回并会被读取|
|只在加法后|4 MiB|5 MiB|已写回 v，仍需额外写 u|
|两处都切|6 MiB|6 MiB|两条中间数组已经存在|

在[算子融合与访存实验](../labs/fusion.md)中，保持只返回 y，轮流打开两个切分点。再让调用方取回 u，观察哪个切分点会改变额外输出的成本。这里的切分是教学假设，浏览器没有真的运行 PyTorch 或改写后端调度策略。

## 在 CPU 上生成可读的 C++

[完整编译程序](https://github.com/adamw199112/AI_infra/blob/main/examples/compiler/inductor.py)使用 PyTorch 2.8.0+cpu，在 Linux x86-64、Python 3.12、G++ 14.2.0、支持 AVX-512 的 CPU 上运行。需要可用的 C++ 编译工具链和可写的编译缓存目录。可复用前面课程的 PyTorch CPU 环境，或在仓库根目录创建独立环境。

```bash
python3.12 -m venv .venv-compiler
source .venv-compiler/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy==1.26.4
g++ --version
```

如果已经运行上一课的联合日志命令，可以直接检查 `inductor.log`。若只想看生成代码，在新进程中执行下列命令，首次编译可能需要一点时间。

```bash
TORCHINDUCTOR_CACHE_DIR="$(mktemp -d)" TORCHINDUCTOR_COMPILE_THREADS=1 \
  OMP_NUM_THREADS=1 TORCH_LOGS=output_code \
  python3 examples/compiler/inductor.py 2> inductor.log
grep -E 'AOT ID|cpp_fused|loadu\(|\.store\(|empty_strided_cpu\(' inductor.log
```

程序把输入形状固定，调用 `torch.compile(pointwise, backend="inductor", fullgraph=True, dynamic=False)`。它依次测试推理和训练，每种情形又分别测试单输出和双输出。标准输出如下。

```text
inference outputs=1 n=262144 PASS
inference outputs=2 n=262144 PASS
training outputs=1 n=262144 forward+VJP PASS
training outputs=2 n=262144 forward+VJP PASS
```

输入值取四分之一的整数倍，覆盖 ReLU 的两侧和折点。程序逐项核对编译前向与即时执行的结果。训练时在编译函数外调用 `torch.autograd.grad`，使用非均匀的上游梯度，并额外对照上一课的解析公式。这组输入可以用零容差检查。涉及近似函数或归约顺序改变时，应重新选择误差标准。

## 三处证据说明发生了什么

**第一处是包装函数。** 本次单输出推理对应 `0_inference`。在 `def call(args)` 中看到一次 `empty_strided_cpu` 分配输出，然后调用一次 `cpp_fused_add_mul_relu_0`。名称只提供线索，还要展开函数体。

**第二处是循环。** 本机生成的 C++ 从索引 0 走到 262,144 之前，每次跨 16 个 FP32 元素。循环中只从输入数组读入一个向量，随后出现以下几行。这里省略了常数构造和地址转换。

```cpp
auto tmp3 = tmp0 * tmp2;
auto tmp6 = tmp3 + tmp5;
auto tmp7 = at::vec::clamp_min(tmp6, decltype(tmp6)(0));
```

其中 `tmp0` 来自 `loadu`，`tmp2` 和 `tmp5` 分别代表 2 和 1。紧接着只有 `tmp7.store` 写入结果数组。没有单独遍历 u 和 v 的循环。按这个向量宽度共迭代 16,384 次，每次逻辑读写各 64 字节，对应表中 2 MiB。

**第三处是返回值。** 本次双输出推理对应 `1_inference`。包装函数分配两个 FP32 输出。仍是同一段循环，出现 `tmp3.store` 和 `tmp7.store` 两条写操作，分别保存乘积与最终结果。包装函数按 `(buf1, buf0)` 的顺序交给调用者，保持 Python 约定的 `(y, u)`。只看缓冲区编号很容易把两个输出弄反。

## 为什么训练会多出一条布尔数组

在本次训练前向的 `2_forward` 段，除了 FP32 的 y，包装函数还分配了长度为 262,144 的 `torch.bool` 数组。对应循环把结果与零比较，再写出掩码。结合上一课的 AOT 图可以确认，这正是反向使用的 `le`。双输出训练前向还会返回 u。

按这次生成代码估算，单输出训练前向的逻辑读写量为 $2+0.25=2.25$ MiB。双输出训练前向为 3.25 MiB。这两项都没有计入反向内核和调用者后续读取输出的流量。浏览器的表格只覆盖推理前向。

生成的名称、向量宽度、掩码策略和内核数量可能随软件及硬件变化。逻辑数组读写量也无法直接换算为 DRAM 流量。缓存、写分配、向量尾部和寄存器溢出都可能改变实际访问。若要判断收益，先在相同线程数下预热并单独测量稳定运行时间，再配合硬件计数器核对流量。本课只验证数值与生成代码结构。

## 自测

**基础题** 若只在加法后切分，同时需要返回 u，为什么比完全分开少 1 MiB？

::: details 查看推导
两种方案都会写回 u 和 v，但前一种计算 v 时能直接用局部乘积，无需再从 u 数组读取 1 MiB。总计读取 x 和 v，写回 u、v、y。
:::

**进阶题** 日志里搜索到一个名字含有 `fused` 的函数，能否据此宣布中间数组全部消失？

::: details 查看解法
还要看执行路径上的实际调用、输出缓冲区和循环体。多个输出可能共享一个循环，训练时也可能为反向额外保存数据。应逐个核对输出指针的类型、写入位置和后续消费者。
:::

## 代码与延伸阅读

- [本课的 Python 练习](https://github.com/adamw199112/AI_infra/blob/main/examples/lessons/80_inductor_fusion.py) · 只需 Python 3.10 或更高版本
- [PyTorch 2.8 编译器概览](https://docs.pytorch.org/docs/2.8/torch.compiler.html)
- [torch.compile 参数和后端说明](https://docs.pytorch.org/docs/2.8/generated/torch.compile.html)
- [PyTorch 编译问题定位与分层检查](https://docs.pytorch.org/docs/2.8/torch.compiler_troubleshooting.html)
