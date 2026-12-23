---
view: article
order: 19
title: GPU 访存优化实战
description: 用同一组地址推导全局内存合并访问和共享内存 Bank Conflict，拆解转置的填充技巧。
section: cuda
level: 进阶
minutes: 12
---

> 先读 [第 5 课 · GPU 存储](./gpu-memory.md) 和 [第 18 课 · 深入理解 Warp 调度与 Occupancy](./warp-occupancy.md)

转置一个行主序矩阵，读取一整行很自然，写回却要跨行。若把数据先搬到共享内存，写回就能连续了。为什么很多实现还会把共享数组声明成 32 行、33 列？

## 一个 Warp 的访问覆盖几个扇区

```mermaid
graph LR
    A[线程地址] --> B[扇区集合] --> C[共享内存重排] --> D[连续写回]
```

先假定一次指令有 32 个有效线程，每线程读取一个 4 字节浮点数。以 32 字节为扇区单位，线程 $i$ 的字下标为 $o+is$，扇区编号是 $\lfloor (o+is)/8\rfloor$。将所有编号去重就得到这条访问覆盖的扇区数。

对齐连续读正好覆盖 4 个扇区。起点向后错一个浮点数，最后一个线程会进入第 5 个扇区。读出的有效数据仍为 128 字节，按扇区计算的使用率降至 80%。相邻 Warp 有机会命中已经获取的扇区，不能据此断定整个程序就慢了 20%。

## 同样的地址换到共享内存

假定 32 个 Bank，连续的 32 位字依次落入相邻 Bank。读取下标 $j$ 时访问的 Bank 是 $j\bmod32$。多个线程同时读同一字可以广播。不同字映射到同一 Bank 才是这里讨论的冲突。

行主序共享数组中，读第 0 列时，线程 $i$ 的下标为 $i$ 乘行宽。行宽为 32 时，所有线程都落在 Bank 0。行宽改成 33 后，Bank 编号恰好等于线程号。每行多加的一个元素改变了行间距，无需参与计算。

## 实验 · 同时计算两张地址表

以下程序按不同字去重，额外放入广播场景。每行结果依次是步长、全局扇区数和共享内存中同一 Bank 需处理的最多不同字数。

```python
from collections import defaultdict
def analyze(step, offset=0):
    words = {offset + i*step for i in range(32)}
    banks = defaultdict(set)
    for j in words:
        banks[j%32].add(j)
    return len({j//8 for j in words}), max(map(len,banks.values()))
for s in [0,1,2,8,32,33]:
    print(s, *analyze(s))
assert analyze(1,1) == (5,1)
assert analyze(32) == (32,32)
assert analyze(33) == (32,1)
assert analyze(0) == (1,1)
```

步长 33 消除了这里的共享内存冲突，但全局读取仍然跨 32 个扇区。两个存储层次需要分别设计。以下是方阵转置的核心片段，要求输入输出缓冲区独立，块大小为 32 × 8，两个网格维度都按 32 向上取整。

```cpp
__global__ void transpose(const float* x, float* y, int n) {
  __shared__ float tile[32][33];
  int t = threadIdx.x, u = threadIdx.y;
  int col = blockIdx.x*32+t, row = blockIdx.y*32+u;
  for (int j=0;j<32;j+=8)
    if (col<n && row+j<n) tile[u+j][t] = x[(row+j)*n+col];
  __syncthreads();
  col = blockIdx.y*32+t;
  row = blockIdx.x*32+u;
  for (int j=0;j<32;j+=8)
    if (col<n && row+j<n) y[(row+j)*n+col] = tile[t][u+j];
}
```

## 检查边缘块与填充成本

每个线程搬四个值。写回交换块坐标和块内行列，越界条件也跟着交换。所以需要写回的值一定已经加载。不能因线程在读阶段越界而提前返回，所有线程都必须到达块级屏障。

固定同一输入与线程布局，依次比较直接转置、共享数组宽度 32 和宽度 33。先对照 CPU 结果，再采集全局访问扇区、共享内存冲突和执行时间。每块额外 128 字节在资源临界点也可能减少驻留块数。例子用 32 位下标，处理超大矩阵时应改用宽整数进行地址计算。

[打开GPU 访存模拟器，逐项对照结果 →](../labs/access.md)

## 自测

**基础题** 步长 2 且对齐时，覆盖几个扇区？

::: details 查看推导
读下标 0、2 到 62，共覆盖 8 个扇区。32 个不同字分布在 16 个 Bank，产生两路冲突。
:::

**进阶题** 行宽变为 34，读一列会发生什么？

::: details 查看解法
34 对 32 取余为 2，因此 Bank 编号每次前进 2，访问 16 个 Bank，每个处理两个不同字。此模型下冲突度与行宽和 32 的最大公因数有关。
:::

## 代码与延伸阅读

- [本课的 Python 练习](https://github.com/adamw199112/AI_infra/blob/main/examples/lessons/19_memory_access.py) · 只需 Python 3.10 或更高版本
- [NVIDIA 合并访存与共享内存指南](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#memory-optimizations)
