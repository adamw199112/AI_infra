---
view: article
order: 28
title: 用 Triton 手写简化版 FlashAttention
description: 实现单头因果前向内核，用非整除输入检查边界，并设计精度与性能对照。
section: attention
level: 挑战
minutes: 18
---

> 先读 [第 24 课 · 手写 Triton 矩阵乘法](./triton-gemm.md) 和 [第 27 课 · 图解 FlashAttention 的核心原理](./flash-attention.md)

上一课只跟踪一行。现在让一个 program 同时负责 32 行查询，并把 35 个位置切成两块。最后三行既会碰到矩阵边界，又要满足因果约束。怎样保证它们不会读到未初始化的值？

## 写清输入和输出

```mermaid
graph LR
    A[生成行索引] --> B[计算分数块] --> C[按因果掩码更新] --> D[核对参考值]
```

本实现接收连续的二维 FP16 张量 Q、K、V，形状都为 $N\times D$，只做一个头的前向，不含批次、偏置、dropout 和 KV 增量解码。教学输入的 D 为 32，设备计时用 64。Q 的行偏移决定输出块，K、V 在循环里按列块读取。计算分数时转置 K 的当前块。

行号 i、键号 j 都是绝对位置。无效键的加载填零只是为了安全访问，分数还要二次遮蔽，否则零分数的指数仍为 1。用 `j < n` 排除尾块填充，用 `j <= i` 排除未来。对这个从位置 0 开始的方形因果问题，第一轮每个有效查询至少能看到键 0。

## 实验 · 用常数分数检测掩码

把所有 Q、K 设为零，V 的第 j 行第一个分量为 j 加 1。正确输出就是从第 1 个数到当前位置的均值。用长度 35 和块宽 32 检查换块附近的结果。

```python
n, width = 35, 32
out = []
for i in range(n):
    u, l = 0., 0
    for k in range(0,n,width):
        for j in range(k,k+width):
            if j < n and j <= i:
                u += j+1
                l += 1
    out.append(u/l)
print(out[0],out[31],out[32],out[-1])
assert out == [(i+2)/2 for i in range(n)]
```

四个位置的结果应为 1、16.5、17、18。若在第二块使用局部列号比较，第一行可能看到第 33 个值。如果最后一块只获准读取合法列，却把补零的位置计入分母，最后几行会系统性偏小。

## 把正确性和性能分开验证

配套脚本用随机输入与显式 PyTorch 因果注意力对照。QK 和 PV 使用块点积，分母和未归一化输出在 FP32 中累加，PV 之前将局部权重降为 FP16。数学等价不保证逐位相同。对接近零的输出看绝对误差，同时使用相对容差。先填 NaN 再执行，也可以揭露漏写。

在 Linux x86-64、Python 3.12、PyTorch 2.8.0+cpu、Triton 3.4.0、NumPy 1.26.4 的解释器环境中，随机种子 7，单独运行 flash、输入形状 35 × 32 时，测得最大绝对误差为 0.0009765625。全套顺序运行时，参考检查的最大绝对误差为 0.00048828125。此前的算子消耗了随机数，所以单项与全套的输入会不同。

设备上先确认误差满足容差。再记录长序列的中位耗时、波动区间和峰值显存。脚本的 PyTorch 基线会显式创建分数矩阵，做上线决策还需加入同形状的内置 SDPA。这里没有跳过完全位于未来的块，可进一步把循环上界限制到当前查询块末端，验证结果不变后再测收益。

## 读代码并复现

```py
@triton.jit
def flash_kernel(Q, K, V, Out, n, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    i = tl.program_id(0) * BM + tl.arange(0, BM)
    d = tl.arange(0, D)
    q = tl.load(Q + i[:, None]*D + d[None, :], mask=i[:, None] < n, other=0.)
    m = tl.full((BM,), -float("inf"), tl.float32)
    l = tl.zeros((BM,), tl.float32)
    u = tl.zeros((BM, D), tl.float32)
    for start in range(0, n, BN):
        j = start + tl.arange(0, BN)
        pos = j[:, None]*D + d[None, :]
        k = tl.load(K + pos, mask=j[:, None] < n, other=0.)
        v = tl.load(V + pos, mask=j[:, None] < n, other=0.)
        s = tl.dot(q, tl.trans(k)) * (1.0 / tl.sqrt(float(D)))
        s = tl.where((j[None, :] < n) & (j[None, :] <= i[:, None]), s, -float("inf"))
        new_m = tl.maximum(m, tl.max(s, axis=1))
        alpha = tl.exp(m - new_m)
        p = tl.exp(s - new_m[:, None])
        l = l * alpha + tl.sum(p, axis=1)
        u = u * alpha[:, None] + tl.dot(p.to(tl.float16), v)
        m = new_m
    tl.store(Out + i[:, None]*D + d[None, :], u/l[:, None], mask=i[:, None] < n)
```

内核中 i 和 j 都是向量，增加一个维度后广播为二维因果掩码。每一行只有一个最大值和一个分母，更新 u 时把缩放系数扩成列向量。最后一次 store 负责过滤越界行。

[完整程序与 PyTorch 对照](https://github.com/adamw199112/AI_infra/blob/main/examples/gpu/kernels.py) 包含输入构造、误差断言和可选计时。在仓库根目录运行，环境配置见 [examples](https://github.com/adamw199112/AI_infra/tree/main/examples)。第一条命令只检查计算，第二条命令需要兼容的 NVIDIA GPU。

```bash
TRITON_INTERPRET=1 python examples/gpu/kernels.py flash
python examples/gpu/kernels.py flash --bench
```

**配套练习** 打开 [Triton Puzzles 笔记本](https://github.com/adamw199112/Triton-Puzzles/blob/main/Triton-Puzzles.ipynb)，对照第 9 题，先找出标量版的三个状态，再把分子升级为二维块。

[打开FlashAttention 动画，逐项对照结果 →](../labs/flash.md)

## 自测

**基础题** 只要加载 K 和 V 时越界补零，就能删掉分数遮蔽吗？

::: details 查看推导
不能。被补零的键仍有零点积，取指数后会给分母分走权重。需要在求最大值和求和前把无效分数屏蔽。
:::

**进阶题** 若改成任意稀疏掩码，第一块全部无效怎么办？

::: details 查看解法
逐行维护是否见过有效项，空块保留旧状态，首次有效更新从零贡献开始。避免在无效行计算负无穷减负无穷，并为整行没有有效键的情况约定输出。
:::

## 代码与延伸阅读

- [本课的 Python 练习](https://github.com/adamw199112/AI_infra/blob/main/examples/lessons/28_triton_flash.py) · 只需 Python 3.10 或更高版本
- [Triton 官方 Fused Attention](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html)
