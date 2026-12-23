---
view: article
order: 18
title: 深入理解 Warp 调度与 Occupancy
description: 从资源上限推导驻留 Warp 数，区分等待、分支发散和实际发射。
section: cuda
level: 进阶
minutes: 11
---

> 先读 [第 17 课 · 从零编写第一个 CUDA Kernel](./cuda-vector-add.md)

把寄存器数压低，工具上显示的 Occupancy 从一半升到满格，程序却变慢了。要解释这个现象，需要分清同一时刻有多少工作放得下、多少工作准备好了、多少工作真的发出了指令。

## 一个 Warp 等待时谁能运行

```mermaid
graph LR
    A[资源准入] --> B[驻留 Warp] --> C[就绪选择] --> D[发射指令]
```

在 NVIDIA GPU 上，一个 Warp 有 32 个线程。块内线性编号相邻的线程组成 Warp，最后不足 32 个线程也占用一个 Warp 的位置。线程块被分配给一个 SM 后，其寄存器、共享内存等资源限制了同时驻留的块数。

一条依赖显存加载结果的加法必须等待数据就绪。调度器可以选择其他就绪 Warp 发射指令，或者利用同一 Warp 中无依赖的工作。若全部 Warp 同时等待相同的依赖链，即使驻留率很高，仍可能出现空闲的发射时隙。

## 把上限分开算

设每块线程数为 $T$，每线程使用 $r$ 个寄存器，每块使用 $s$ 字节共享内存。先由 $w=\lceil T/32\rceil$ 得到每块 Warp 数，再分别按寄存器、共享内存、线程数、Warp 数与硬件块上限计算可容纳的完整块数，取其中最小值。理论 Occupancy 等于驻留块数乘 $w$ 再除以 SM 的最大 Warp 数。

真实芯片还存在分配粒度、分区和每块上限。下面只做资源账本练习。假定某个教学 SM 有 65,536 个寄存器、96 KiB 共享内存、64 个 Warp 槽位和最多 16 个块，线程上限为 2,048。

## 实验 · 找出限制项切换的位置

固定 256 个线程和每块 16 KiB 共享内存，仅切换每线程寄存器数。

```python
def occupancy(reg):
    t, w = 256, 8
    limits = dict(reg=65536//(t*reg), smem=96//16,
                  warps=64//w, threads=2048//t, blocks=16)
    active = min(limits.values())
    return active*w/64, [k for k,v in limits.items() if v==active]
for r in [64, 48, 40, 32]:
    print(r, occupancy(r))
assert occupancy(64) == (0.5, ["reg"])
assert occupancy(32) == (0.75, ["smem"])
```

四档上限分别为 50%、62.5%、75%、75%。从 40 降到 32 已无法多放进一个块。若通过编译选项强制限制寄存器，溢出的变量可能引入本地内存读写。检查编译报告和实际执行时间，决定是否值得。

## 分支发散消耗什么

同一 Warp 的奇偶线程走两段不同的长路径时，硬件可能分别执行各条路径并屏蔽不参与的线程。若路径代价相同且串行执行，每段都只有约一半线程贡献结果。短条件可能被编译器转为谓词指令。把条件改为按整个 Warp 分组，比较活跃线程比例，同时检查重排是否破坏合并访存。

## 怎样验证一个调度假设

用上一课的向量加法执行 `nvcc -O3 -Xptxas=-v examples/gpu/vector_add.cu -o vector_add`。先看寄存器和溢出报告，再看程序通过运行时 API 打印的每个 SM 理论驻留块数。分别以 128、256、512 线程重编译，保留问题规模和边界检查。

打开模拟器，将 Warp 槽位从 4 改为 8。关注空闲时隙和最后几个块退出时的变化。仿真只有一个发射口和固定读延迟，真实延迟和分区调度更复杂。最终要结合 Nsight Compute 中的 Active、Eligible 和 Issued Warps 验证。

[打开GPU 线程调度模拟器，逐项对照结果 →](../labs/warps.md)

## 自测

**基础题** 一个 96 线程的块占几个 Warp？97 呢？

::: details 查看推导
分别占 3 个和 4 个。最后一个 Warp 只有一个有效线程时依然消耗调度资源。
:::

**进阶题** 驻留率相同，为什么两个内核的速度仍可能相差数倍？

::: details 查看解法
其中一个可能有独立指令、连续地址和较高缓存命中率，另一个可能反复等待指针追踪。对比就绪 Warp、停顿原因、内存事务和完成同一任务的耗时。
:::

## 代码与延伸阅读

- [本课的 Python 练习](https://github.com/adamw199112/AI_infra/blob/main/examples/lessons/18_warp_occupancy.py) · 只需 Python 3.10 或更高版本
- [CUDA 最佳实践中的执行配置](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#occupancy)
- [Nsight Compute 性能指标](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)
