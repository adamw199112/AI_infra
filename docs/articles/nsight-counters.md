---
view: article
order: 66
title: 怎样用 Nsight Compute 检验转置的访存假设？
description: 预测三种内核的写入扇区和共享内存冲突，解释为什么整张矩阵的扇区数均值可能小于 4，再用 Nsight Compute 逐项核对。
section: profiling
level: 挑战
minutes: 15
---

> 先读 [第 19 课 · GPU 访存](./memory-access.md)、[第 62 课 · 分块转置](./tiled-transpose.md) 和 [第 65 课 · 关键路径](./nsight-timeline.md)

一个完整 Warp 把 32 个 FP32 值写入对齐的连续地址，覆盖 4 个 32 B 扇区。若整次内核的全局写入平均只有 3.91 个扇区，是程序漏了数据，还是得到了比完全合并更高的效率？

先给出一个可反驳的预测，再决定采集哪一组计数器。这里使用第 62 课的三种转置内核。以下数字来自地址推导，设备实测值留给你记录。

## 把两次改动分开看

```mermaid
graph LR
    A[朴素转置] --> B[借助共享内存]
    B --> C[核对全局写扇区]
    B --> D[共享行宽加一]
    D --> E[核对共享内存读冲突]
    C --> F[关闭分析器复测]
    E --> F
```

输入矩阵高 1,000、宽 1,024，按行连续存放，输出行宽为 1,000 个 FP32 值。先在[转置访存实验](../labs/transpose.md)里选「左上角完整块」。只观察第一个 Warp 的第一次写回。

|内核|相邻线程的输出地址相距|全局写覆盖扇区|共享内存读时一个 Bank 最多服务的不同字数|
|---|---:|---:|---:|
|`transpose_naive`|4,000 B|32|未使用|
|`transpose_tile32`|4 B|4|32|
|`transpose_tile33`|4 B|4|1|

从朴素改成分块，线程交换了写回任务，目标地址变得连续。分块后又出现了新问题，线程 $i$ 读取共享数组第 $i$ 行的同一列，32 个不同的字都落到同一个 Bank 上。每行多留一个字让这 32 次访问分散开。每个线程块多用 $32\times4=128$ B 共享内存。两种分块写出的地址完全相同。

## 让最后八行解释平均值

把输入块切换到「左下角尾块」。1,000 行可以放下 31 个完整的 32 行块，还剩 8 行。在分块版本中，一个输出行的最后一次写回只剩 8 个有效线程，刚好覆盖一个对齐扇区。

采用简化口径，每条至少有一个有效线程的 Warp 标量写指令算一次请求。只计算目标矩阵的全局写。每个输出行有 31 次完整写和 1 次尾写，覆盖 $31\times4+1=125$ 个扇区。跨 1,024 行，平均值为

$$
\frac{1024\times125}{1024\times32}=3.90625
$$

尾写也用满了自己的一个扇区。这个均值变小反映了参与写入的线程变少。朴素版按输入行分工，输入行宽恰好是 32 的倍数，有效的写指令都有 32 个线程参与。

```python
def stores(height, width):
    # Aligned FP32 rows, width divisible by 32, height divisible by 8.
    assert width % 32 == height % 8 == 0
    naive_requests = height * (width // 32)
    naive_sectors = 32 * naive_requests
    full, tail = divmod(height, 32)
    tiled_requests = width * (full + int(tail > 0))
    tiled_sectors = width * (4 * full + tail // 8)
    return (naive_requests, naive_sectors), (tiled_requests, tiled_sectors)

for h in (1000, 1024):
    for requests, sectors in stores(h, 1024):
        print(h, requests, sectors, sectors / requests)
assert stores(1000, 1024)[1] == (32768, 128000)
assert stores(1024, 1024)[1] == (32768, 131072)
```

|输入高度|写法|理论请求数|理论扇区数|每请求扇区数|
|---:|---|---:|---:|---:|
|1,000|朴素|32,000|1,024,000|32|
|1,000|两种分块|32,768|128,000|3.90625|
|1,024|朴素|32,768|1,048,576|32|
|1,024|两种分块|32,768|131,072|4|

要单独检验尾块假设，可以对照高度 1,024 的输入。若把高度改成 1,001，输出行首不再总能对齐扇区，脚本中的整除条件也会拒绝该输入。此时要按每行真实地址枚举覆盖的扇区。

## 锁定同名内核的第六次启动

在有 GPU、CUDA Toolkit、Nsight Compute 且获准使用性能计数器的环境里，先按第 62 课确认正确性。记录 GPU 型号、驱动、工具版本和编译选项。在空白输出目录使用不同报告名，以下命令从仓库根目录执行。

```bash
nvcc -O3 -lineinfo examples/gpu/transpose.cu -o transpose
./transpose 1000 1024
ncu --version
ncu --list-sections
for kernel in transpose_naive transpose_tile32 transpose_tile33
do
  ncu --kernel-name-base function --kernel-name "$kernel" \
      --launch-skip 5 --launch-count 1 \
      --section MemoryWorkloadAnalysis --section LaunchStats \
      -o "trans_1000_$kernel" ./transpose 1000 1024
done
```

默认全局过滤模式下，`--launch-skip` 只数名称等过滤条件匹配的启动。跳过 5 次预热后采集 1 次，每份报告对应一个版本。可用图形界面打开 `.ncu-rep`。若当前版本缺少某个分析区，按 `--list-sections` 的结果选择内存分析区，或在界面展开相应表格。没有计数器权限时可完成上面的地址实验。

## 看哪一行，怎样判断假设是否成立

1. **核对启动参数。** 在 Launch Statistics 看线程块是否为 32 × 8，网格是否为 32 × 32。检查两个分块版本的静态共享内存用量。源代码中共享数组分别占 4,096 与 4,224 B，硬件分配时还可能按粒度取整。
2. **查全局写。** 在 Memory Workload Analysis 的 L1/TEX 表里找全局存储操作（Global Store），把 Requests、Sectors 和 Sectors/Req 一起抄下。读取、写入与 L2、DRAM 的统计口径要分开。比较朴素与分块，再检查两种分块的写入是否相近。
3. **查共享内存读。** 在共享内存表找 Load 的 Bank Conflicts 和 Wavefronts。比较两种行宽下的读请求。地址模型给出同一 Bank 上的不同字数，硬件计数器可能累计整次内核的额外操作，不能把前者的 32 直接填到后者。
4. **若结果偏离预测，先定位到指令。** 查看 Source 视图中的 SASS，检查是否有向量化、不同的谓词掩码或新增访存指令。确认分母对应实际请求，再解释差异。

## 留下可复核的性能记录

每次改动只替换一个因素，记录形状、正确性、无分析器耗时、写入请求和扇区、共享内存冲突，以及实测整步耗时。可以把下表复制到实验记录中，每个形状各填一张。

|版本|校验结果|无探针平均 µs|写请求 / 扇区|共享读冲突|整步 µs|
|---|---|---|---|---|---|
|朴素|待测|待测|待测|无共享数组|待测|
|分块 32|待测|待测|待测|待测|待测|
|填充 33|待测|待测|待测|待测|待测|

每次转置逻辑上读写各一次，合计 $2\times1000\times1024\times4=8{,}192{,}000$ B。把它除以无探针单次秒数得到有效字节率。若套用第 65 课的假设值 40 µs，得到 204.8 GB/s。缓存命中、合并访问和写回会使实际 DRAM 流量与这个逻辑字节数不同。

Nsight Compute 为采集多组计数器可能重放内核，改变缓存状态或串行化执行。性能结论要回到关闭分析器后的独立复测。单流样例只能填单个算子的记录，整步一栏需要回到包含真实依赖的应用，暂时没有就注明未测。

## 自测

**基础题** 分块 32 与填充 33 的全局写扇区数接近，能否据此判定填充没用？

::: details 查看推导
两版写回地址相同，扇区数接近符合预期。填充针对共享内存读取。还要比较共享读冲突、无探针运行时间和关键路径。
:::

**进阶题** 只看 3.91 和 4 这两个平均值，能判断哪次内核的写带宽更高吗？

::: details 查看推导
两次运行的元素数和活跃线程数不同。此例两种形状的分块写都恰好用满所覆盖的扇区。要比较有效带宽，还需要逻辑字节数和无分析器计时。
:::

## 代码与延伸阅读

- [第 66 课 Python 练习](https://github.com/adamw199112/AI_infra/blob/main/examples/lessons/66_nsight_counters.py)
- [Nsight Compute CLI](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html) · 按内核名筛选和跳过启动。
- [Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html) · 查找 `Sectors/Req`、`Bank Conflicts` 和 `Replay`。
- [CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html) · 有效带宽、矩阵转置与共享内存。
