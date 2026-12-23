---
view: article
order: 24
title: 手写 Triton 矩阵乘法
description: 从二维程序编号、K 轴分块与掩码写回，走到基于输入尺寸的自动调优。
section: triton
level: 挑战
minutes: 18
---

> 先读 [第 8 课 · 矩阵乘法](./gemm.md) 和 [第 21 课 · Triton 入门，用 Python 写第一个 GPU 算子](./triton-intro.md)

矩阵 A 的形状是 33 × 37，B 是 37 × 35。若程序一次计算 32 × 32 个输出，最右下角只有 3 个有效元素。这样的输入比整齐的 1,024 阶方阵更能验证实现。

## 从输出块反推输入地址

```mermaid
graph LR
    A[领取输出块] --> B[加载 A 和 B] --> C[沿 K 累加] --> D[写回 C]
```

令 $A$ 为 $M\times K$，$B$ 为 $K\times N$。程序编号 $(p,q)$ 覆盖 C 的一片行和一片列。每个实例独占这片输出，遍历 K 轴并把局部乘积累加到 FP32 块中。只在归约结束后写回一次。

行主序下，A 的地址为 $iK+t$，B 的地址为 $tN+j$。把行向量扩成列、列向量扩成行，借助广播构成二维偏移表。每步检查 A 的行与 K，检查 B 的 K 与列。越界位置统一补零。最终输出只检查行和列，不能用 K 轴掩码代替。

## 复用让一块数据做更多工作

一轮装入 $B_M B_K+B_K B_N$ 个元素，完成 $2B_M B_N B_K$ 次浮点运算。放大输出块，A 中的每个元素可以服务更多列，B 中的每个元素能服务更多行。同时累加器需要 $B_M B_N$ 个位置，过大的块可能导致驻留下降。改变 K 深度则影响循环次数、流水线和片上缓冲。

## 实验 · 验证所有尾块

用更小的整数矩阵，M、N、K 三个维度都不整除块大小。检查每个输出元素是否和朴素算法相同。

```python
M,N,K,T = 3,5,7,2
a = [[i+t for t in range(K)] for i in range(M)]
b = [[t-j for j in range(N)] for t in range(K)]
c = [[0]*N for _ in range(M)]
for r in range(0,M,T):
    for s in range(0,N,T):
        for k in range(0,K,T):
            for i in range(r,min(M,r+T)):
                for j in range(s,min(N,s+T)):
                    c[i][j] += sum(a[i][t]*b[t][j] for t in range(k,min(K,k+T)))
ref = [[sum(x*y for x,y in zip(row,col)) for col in zip(*b)] for row in a]
assert c == ref
print(c[0][0], c[-1][-1])
```

左上角为 91，右下角为 −7。将 T 改为 1、4、8，结果保持不变。再到分块动画里固定矩阵，观察改变输出块与 K 深度时，局部和更新次数、总乘加次数有什么差异。

## 如何读 Autotune 的选择

配套程序为 GPU 准备 32 × 32、64 × 64 和 128 × 64 三种输出块，K 深度均为 32。为每个 M、N、K 组合选择候选配置，并打印最终选择。启动网格必须根据当前候选的块形状重新计算，避免用第一种配置的网格跑所有候选。

首次搜索会重复执行内核。这里每次都完整覆盖输出，所以候选之间没有累积污染。若使用原子加到已有结果，调优时要重置目标缓冲。固定一个配置跑稳态对比之后，再决定自动搜索在动态形状服务中是否划算。

## 读代码并复现

```py
@triton.jit
def gemm_kernel(A, B, Out, M, N, K, BM: tl.constexpr, BN: tl.constexpr,
                BK: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.float32)
    for k in range(0, tl.cdiv(K, BK)):
        t = k * BK + tl.arange(0, BK)
        a = tl.load(A + rows[:, None] * K + t[None, :],
                    mask=(rows[:, None] < M) & (t[None, :] < K), other=0.)
        b = tl.load(B + t[:, None] * N + cols[None, :],
                    mask=(t[:, None] < K) & (cols[None, :] < N), other=0.)
        acc = tl.dot(a, b, acc)
    tl.store(Out + rows[:, None] * N + cols[None, :], acc,
             mask=(rows[:, None] < M) & (cols[None, :] < N))
```

解释器使用固定的 32 × 32 × 32 配置，验证非整除输入。设备计时使用更大的 1,025 × 769 输出和 513 的归约长度。和框架矩阵乘法对比时，要记录输入类型、累加类型以及是否允许降低归约精度。

[完整程序与 PyTorch 对照](https://github.com/adamw199112/AI_infra/blob/main/examples/gpu/kernels.py) 包含输入构造、误差断言和可选计时。在仓库根目录运行，环境配置见 [examples](https://github.com/adamw199112/AI_infra/tree/main/examples)。第一条命令只检查计算，第二条命令需要兼容的 NVIDIA GPU。

```bash
TRITON_INTERPRET=1 python examples/gpu/kernels.py gemm
python examples/gpu/kernels.py gemm --bench
```

**配套练习** 打开 [Triton Puzzles 笔记本](https://github.com/adamw199112/Triton-Puzzles/blob/main/Triton-Puzzles.ipynb)，第 11 题加入批次维，逐张检查矩阵首地址，之后再做第 12 题的量化矩阵乘法。

[打开GEMM 分块动画，逐项对照结果 →](../labs/tiles.md)

## 自测

**基础题** 原始 33 × 35 的输出用 32 × 32 块要启动多少个实例？

::: details 查看推导
行方向 2 个，列方向 2 个，共 4 个。K 长度 37 需要每个实例执行两轮加载与点积。
:::

**进阶题** 把 K 分给多个程序来并行归约，为何不能沿用普通 store？

::: details 查看解法
多个程序会写同一输出位置，后写入的部分和覆盖前一个。可以先写独立暂存区再归约，或设计正确初始化的原子累加路径，并评估额外流量。
:::

## 代码与延伸阅读

- [本课的 Python 练习](https://github.com/adamw199112/AI_infra/blob/main/examples/lessons/24_triton_gemm.py) · 只需 Python 3.10 或更高版本
- [Triton 矩阵乘法教程](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html)
