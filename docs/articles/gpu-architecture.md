---
view: article
order: 4
title: 图解 NVIDIA GPU 架构
description: 沿着 Grid、Block 和 Warp 的执行顺序，认识 SM 与 Tensor Core。
section: gpu
minutes: 7
---

启动一个含 10,000 个线程的 GPU 程序，需要多少个核心？仅凭这个数字无法回答。程序指定要做多少份工作，硬件决定每一刻让哪些工作运行。先把软件和硬件的层次分清楚。

## 从线程到 Warp

CUDA 把一次内核启动的所有线程组织成一个 **Grid**。网格包含多个 **Block**，每个线程块又包含若干线程。常见的向量运算只用一维下标，图像和矩阵也可以用二维或三维下标。

在 NVIDIA GPU 上，线程块内的线程按线性编号分成多个 Warp，每个 Warp 有 32 条线程通道。一个块不足 32 的尾部仍占一个 Warp。不同线程块的尾部不会拼成一个 Warp。

```mermaid
graph LR
    A[Grid 网格] --> B[Block 线程块]
    B --> C[Warp 线程束]
    C --> D[32 条通道]
```

当同一 Warp 内的线程走向不同分支时，硬件可能需要分别执行两条路径，并在每条路径上只启用部分通道。这种分支发散会降低有效利用率。不同 Warp 选择不同分支则不构成同一个 Warp 内的发散。

## SM 里有哪些部件

SM 是流式多处理器。通常一个线程块在同一 SM 上完成，多个块能否同时驻留，取决于寄存器数量、共享内存容量和架构限制。

| 部件 | 承担的任务 |
| --- | --- |
| Warp 调度器 | 从就绪的 Warp 里挑选可以发射的指令 |
| CUDA Core 等算术单元 | 执行常见的标量操作 |
| Tensor Core | 高吞吐执行受支持的矩阵乘加 |
| 寄存器与共享内存 | 保存线程局部变量或供同一块的线程交换数据 |

当一个 Warp 等待显存返回数据，调度器可以发射另一个就绪 Warp 的指令。这能隐藏一部分等待。若所有 Warp 都在等数据，单纯增加线程就未必有用。

打开 [GPU 架构交互图](../labs/architecture.md)，先点 SM，再依次点计算和存储模块。想一想，一条矩阵乘加指令的输入从哪里来。

## 实验：算一算空通道

```python
from math import ceil
n = 10_000
for block in (100, 128, 256):
    blocks = ceil(n / block)
    warps = blocks * ceil(block / 32)
    lanes = warps * 32
    print(block, blocks, warps, lanes - n)
    assert lanes - n == {100: 2800, 128: 112, 256: 240}[block]
```

每块 100 个线程时，100 个块需要 400 个 Warp，合计 12,800 个通道，空出 2,800 个。每块 128 个线程时，79 个块一共分配 10,112 个通道。每块 256 个线程时，40 个块共分配 10,240 个通道。这里只数一次覆盖所分配的通道，无法据此确定同时驻留的 Warp 数，更不能直接推断耗时。

## 自测

假设某个 SM 有 64 KiB 共享内存，每个线程块申请 24 KiB，只看这项资源能同时放几个块？

::: details 展开答案
最多两个块，剩下的 16 KiB 不足以再放一个块。寄存器、线程数和硬件的块数上限可能继续降低这个上界。
:::

## 继续阅读

- [NVIDIA CUDA 编程模型](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html)
- [NVIDIA Nsight Compute 分析指南](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)
