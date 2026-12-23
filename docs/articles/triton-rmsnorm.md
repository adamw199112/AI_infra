---
view: article
order: 23
title: 手写 RMSNorm 与残差融合算子
description: 在同一个程序内完成残差相加与行归一化，用字节账本解释融合的收益和代价。
section: triton
level: 进阶
minutes: 18
---

> 先读 [第 22 课 · 手写高性能 Softmax](./triton-softmax.md) 和 [第 9 课 · Transformer](./transformer.md)

一层 Transformer 产生了新输出 X，旁路还保留着残差 R。下一层需要归一化后的结果。如果只为了归一化而把 X + R 写回一次，下一个内核又完整读一遍，能不能把中间结果留在片上？

## 先确定算子契约

```mermaid
graph LR
    A[合并残差] --> B[平方求均值] --> C[求倒数平方根] --> D[逐列缩放]
```

设 $z=x+r$，一行有 $D$ 个有效元素，学习得到的权重 $w$ 沿行共享。RMSNorm 计算每行的均方根尺度，不减去该行均值。本课的归一化稳定项放在根号内。

$$
y_j=z_j w_j\left(\frac{1}{D}\sum_{k=1}^{D} z_k^2 + \epsilon\right)^{-1/2}
$$

和 LayerNorm 对比，给同一行每个元素加常数通常会改变 RMSNorm 的结果。只做正比例放大，在稳定项可忽略时，输出则近似不变。稳定项还能让全零行有明确定义。实际部署要从模型配置读出准确的 epsilon。

## 算一笔中间张量的账

以 M 行、D 列的矩阵为例，只计算主数组的逻辑读写，分别忽略两条路径共有的权重读取。拆开的加法要读 X、R，写 Z。第二步读 Z，写 Y。融合后读 X、R，写 Y，理想情况下每个元素少一次中间写和一次中间读。

若后面还需要未归一化的残差，融合程序仍要输出 Z。此时只能省下一次读取，而且必须核对前向之后还有哪些消费者。共享存储与原地修改还可能使反向计算读到已经被覆盖的变量。

## 实验 · 把常见的除数错误量化

三列有效输入被补到四列。尾部零不会改变平方和，却可能让分母误用 4。

```python
from math import sqrt, isclose
x, r, w = [2.,3.,-1.], [1.,1.,1.], [1.,1.,1.]
z = [a+b for a,b in zip(x,r)]
def norm(divisor):
    scale = 1/sqrt(sum(v*v for v in z)/divisor+1e-5)
    return [v*scale*t for v,t in zip(z,w)]
y, wrong = norm(3), norm(4)
print(y, wrong, wrong[0]/y[0])
assert isclose(sum(v*v for v in y)/3, 1, abs_tol=2e-6)
assert wrong[0] > y[0]
```

有效向量为 3、4、0，平方和为 25。错误结果整体放大约 1.155 倍。若只测典型的 4,096 列输入，这个问题可能一直藏着。再将 w 换成非常数向量，检查权重按列索引。此时输出均方一般不会等于 1。

## 选择累加精度和计时基线

在 FP16 中先平方再转换可能已经溢出。先在 FP32 做残差加法和平方，再执行行归约。与框架比较时确认它有没有先把 Z 舍入成 FP16。给出两个基线，分别使用高精度等价表达式和生产框架中实际采用的实现。前者检查误差，后者回答是否值得替换。

对短行和长行分别记录时间中位数与分位区间。若融合后寄存器增加，可用行宽减半做控制实验。示例只比较输出 Y，省略了额外残差输出、训练反向和任意步长布局。

## 读代码并复现

```py
@triton.jit
def rms_kernel(X, R, W, Out, cols, eps, BLOCK: tl.constexpr):
    j = tl.arange(0, BLOCK)
    pos = tl.program_id(0) * cols + j
    keep = j < cols
    x = tl.load(X + pos, mask=keep, other=0.).to(tl.float32)
    r = tl.load(R + pos, mask=keep, other=0.).to(tl.float32)
    w = tl.load(W + j, mask=keep, other=0.).to(tl.float32)
    z = x + r
    inv = 1.0 / tl.sqrt(tl.sum(z * z, axis=0) / cols + eps)
    tl.store(Out + pos, z * inv * w, mask=keep)
```

示例基线保留 FP32 中间结果。实际计时包含 PyTorch 参考表达式的临时分配，Triton 使用预分配输出。这个对比用于判断整段替换的效果，不能单独归因于某一次显存读写。

[完整程序与 PyTorch 对照](https://github.com/adamw199112/AI_infra/blob/main/examples/gpu/kernels.py) 包含输入构造、误差断言和可选计时。在仓库根目录运行，环境配置见 [examples](https://github.com/adamw199112/AI_infra/tree/main/examples)。第一条命令只检查计算，第二条命令需要兼容的 NVIDIA GPU。

```bash
TRITON_INTERPRET=1 python examples/gpu/kernels.py rms
python examples/gpu/kernels.py rms --bench
```

**配套练习** 打开 [Triton Puzzles 笔记本](https://github.com/adamw199112/Triton-Puzzles/blob/main/Triton-Puzzles.ipynb)，第 5 题关注逐元素融合，第 7 题把累加对象换成平方值，再处理非整块尾部。

[打开Roofline 可视化，逐项对照结果 →](../labs/roofline.md)

## 自测

**基础题** 全零行、非零权重和正 epsilon 会得到什么？

::: details 查看推导
缩放系数有限，零乘有限数仍为零。若 epsilon 也为零，归一化将涉及除零。
:::

**进阶题** 2,048 × 4,096 的 FP16 中间结果，少一次写和一次读，逻辑流量减少多少？

::: details 查看解法
共 8,388,608 个元素，每个元素少 4 字节，共 32 MiB。若 Z 还需保存，仅省下约 16 MiB 的逻辑读取。
:::

## 代码与延伸阅读

- [本课的 Python 练习](https://github.com/adamw199112/AI_infra/blob/main/examples/lessons/23_triton_rmsnorm.py) · 只需 Python 3.10 或更高版本
- [RMSNorm 论文](https://arxiv.org/abs/1910.07467)
- [PyTorch RMSNorm](https://docs.pytorch.org/docs/stable/generated/torch.nn.RMSNorm.html)
