---
view: article
order: 22
title: 手写高性能 Softmax
description: 把一整行的最大值、指数、归约与归一化融合进同一个 Triton 程序。
section: triton
level: 进阶
minutes: 18
---

> 先读 [第 21 课 · Triton 入门，用 Python 写第一个 GPU 算子](./triton-intro.md) 和 [第 6 课 · 计算强度](./roofline.md)

把一组很大的 logits 直接取指数，最先遇到的瓶颈可能是数值溢出。把它拆成很多稳定的张量操作，又可能给显存增加不必要的读写。我们从一行有限实数开始，同时解决这两个问题。

## 最大值只改变共同尺度

```mermaid
graph LR
    A[加载一行] --> B[减最大值] --> C[指数求和] --> D[除以分母]
```

对于一行 $x$，令 $m=\max_j x_j$，把分子和分母同时乘上 $e^{-m}$。结果保持不变，每个指数都不超过 1，并且至少有一项等于 1。

$$
p_i=\frac{\exp(x_i-m)}{\sum_j\exp(x_j-m)}
$$

以 1000、1001、999 为例，原始数值在常用浮点类型里容易溢出。平移后变成 −1、0、−2。指数项约为 0.368、1、0.135。概率最大的位置和原输入最大的位置一致，归一化后总和接近 1。

## 融合具体省去哪些读写

若先把减去最大值的结果写回，再读出来做指数，再写回并读取做求和与除法，每一步都可能留下和输入等大的临时数组。把同一行放在一个程序中，让最大值、分母和指数留在片上，理想的主数组流量只剩一次读和一次写。编译器溢出、缓存命中和硬件实现会影响实际字节数。框架自带的 softmax 通常也做了融合。

选择不小于列数的最小二次幂作为块宽。最后一列之外填负无穷，它既不影响有限最大值，取指数后也不会给分母贡献额外质量。不能为了对齐直接补零。

## 实验 · 让错误填充值暴露出来

把三个负数补成四个数，分别用负无穷和 0。归一化时纳入第四个位置，返回时只取前三个。

```python
from math import exp, isclose
def padded(xs, pad):
    row = xs + [pad]
    z = [exp(x-max(row)) for x in row]
    return [v/sum(z) for v in z[:-1]]
a = padded([-4,-3,-5], -float("inf"))
b = padded([-4,-3,-5], 0.)
print(a, sum(a), sum(b))
assert isclose(sum(a),1.) and sum(b)<.1
assert a == padded([1000,1001,999], -float("inf"))
```

补零后真实三项加起来不足 0.1，错误只出现在没有整齐填满的行。测试时选 63、64、65 列，加入全负行和单个很大的正数。对每行同时检查概率非负、总和、逐点误差和最大值位置。

## 一行过长怎么办

短行适合一次处理，长行中保留所有指数会让单个程序占用过多资源。可以逐块维护全局最大值与相对分母，遇到更大的最大值就重缩放旧分母。若要输出每个概率，通常还要重读原行。后续在线归一化一课会推导这个更新式。这里的内核限定每行至少一个有限输入，没有定义全遮蔽行的策略。

## 读代码并复现

```py
@triton.jit
def softmax_kernel(X, Out, cols, BLOCK: tl.constexpr):
    j = tl.arange(0, BLOCK)
    pos = tl.program_id(0) * cols + j
    x = tl.load(X + pos, mask=j < cols, other=-float("inf")).to(tl.float32)
    z = tl.exp(x - tl.max(x, axis=0))
    tl.store(Out + pos, z / tl.sum(z, axis=0), mask=j < cols)
```

每个实例处理一整行。位置通过行号乘 cols 得到，指数和分母在 FP32 中求值，最后存入 FP16 输出。解释器测试输入为 7 × 63，特意留出一列无效位置。

[完整程序与 PyTorch 对照](https://github.com/adamw199112/AI_infra/blob/main/examples/gpu/kernels.py) 包含输入构造、误差断言和可选计时。在仓库根目录运行，环境配置见 [examples](https://github.com/adamw199112/AI_infra/tree/main/examples)。第一条命令只检查计算，第二条命令需要兼容的 NVIDIA GPU。

```bash
TRITON_INTERPRET=1 python examples/gpu/kernels.py softmax
python examples/gpu/kernels.py softmax --bench
```

**配套练习** 打开 [Triton Puzzles 笔记本](https://github.com/adamw199112/Triton-Puzzles/blob/main/Triton-Puzzles.ipynb)，第 7 题练习跨块求和，第 8 题尝试用有限空间处理超过一个块的 Softmax。

## 自测

**基础题** 输入每项同时加 100，数学结果应如何变化？

::: details 查看推导
所有项与行最大值的差不变，所以数学结果不变。有限精度中要注意加法可能丢失原来很小的差异。
:::

**进阶题** 为什么不能根据少了几次读写直接宣布提速倍数？

::: details 查看解法
指数开销、归约同步、实际缓存流量和线程利用率都会变化。应对同样的数据类型和形状，分别测原始分步实现、框架算子与融合实现。
:::

## 代码与延伸阅读

- [本课的 Python 练习](https://github.com/adamw199112/AI_infra/blob/main/examples/lessons/22_triton_softmax.py) · 只需 Python 3.10 或更高版本
- [Triton 融合 Softmax 教程](https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html)
