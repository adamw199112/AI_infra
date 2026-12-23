---
view: article
order: 20
title: 用 Nsight Systems 和 Compute 定位瓶颈
description: 先沿时间线找到关键路径，再用算子指标验证带宽、计算或调度假设。
section: cuda
level: 进阶
minutes: 13
---

> 先读 [第 17 课 · 从零编写第一个 CUDA Kernel](./cuda-vector-add.md) 和 [第 19 课 · GPU 访存优化实战](./memory-access.md)

任务每步 20 ms，GPU 上最显眼的矩阵乘只占 3 ms。把这次乘法加速两倍就值得吗？先查它与其他工作是否重叠，再估算端到端上限。这是选择剖析工具之前最划算的一步。

## Systems 先回答时间花在哪里

```mermaid
graph LR
    A[选稳定窗口] --> B[系统时间线] --> C[内核计数器] --> D[无探针复测]
```

Nsight Systems 把主机线程、CUDA API、设备流和传输画在同一条时间轴上。选一段已经预热的工作，按请求号或迭代边界缩放。把主机提交和设备开始时间配对，区分晚提交、已提交但排队、执行很慢三种不同的情形。

在已安装对应工具的 NVIDIA 环境中，沿用第 17 课的程序。建议保留行号映射，避免用改变优化行为的设备调试编译来测性能。

```bash
nvcc -O3 -lineinfo examples/gpu/vector_add.cu -o vector_add
nsys profile --trace=cuda,osrt --sample=none -o add_trace ./vector_add
nsys stats --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum add_trace.nsys-rep
```

示例中分配与拷贝发生在循环外，内核在同一条流上排列。第一轮可能包含额外初始化。双击时间线中间的一次启动，沿关联关系回到主机调用。主机函数很快返回只说明操作已经提交，设备工作还可能没有完成。

## 实验 · 区间并集比时长总和更可靠

以下构造数据来自假想的两条流。窗口为 0 到 20 ms，区间右边界不计入。先排序并合并重叠区间，求至少一项设备活动存在的时长。

```python
events = [(1,6), (4,8), (10,14), (14,18)]
merged = []
for start,end in sorted(events):
    if merged and start <= merged[-1][1]:
        merged[-1][1] = max(merged[-1][1], end)
    else:
        merged.append([start,end])
total = sum(b-a for a,b in events)
busy = sum(b-a for a,b in merged)
print(merged, total, busy, 20-busy)
assert (total,busy) == (17,15)
```

设备活动的时长总和为 17 ms，覆盖窗口为 15 ms。再追踪 0 到 1、8 到 10、18 到 20 ms 的空档。它们可能来自数据准备、同步或业务节奏。区间被覆盖也不能说明算力已经饱和，还需要检查该段实际在执行的工作。

## Compute 再解释为什么慢

只截取一个代表性内核。该例只有向量加法，跳过前五次，采集下一次。若系统限制性能计数器访问，请使用已获授权的分析环境。不要为了一个教学实验更改共享机器的权限。

```bash
ncu --launch-skip 5 --launch-count 1 \
  --section SpeedOfLight --section MemoryWorkloadAnalysis \
  --section Occupancy -o add_kernel ./vector_add
```

|观测|待验证的解释|下一次实验|
|---|---|---|
|内存吞吐占比高，计算占比低|每字节运算少|减少中间写回，保持算术结果|
|扇区数偏多|地址跨步或未对齐|固定尺寸，只改地址布局|
|理论驻留高，就绪 Warp 少|等待依赖|查调度统计和长记分牌停顿|

采集多个指标可能触发多次重放，缓存状态也可能改变。最终报告要回到无探针环境，使用 CUDA Event 测设备区间，并同步后测完整请求。写清输入、版本、预热、重复次数和误差。若优化只缩短内核而用户等待没变，回到时间线找仍未缩短的路径。

[打开Roofline 可视化，逐项对照结果 →](../labs/roofline.md)

## 自测

**基础题** 示例的设备活动覆盖率是多少？

::: details 查看推导
15 / 20 等于 75%。它衡量窗口中存在已记录活动的比例，不能替代 SM 利用率。
:::

**进阶题** 开头的 3 ms 乘法完全位于关键路径，加速两倍后最多改善多少？

::: details 查看解法
其耗时降至 1.5 ms，整步从 20 ms 降至 18.5 ms，耗时降低 7.5%，加速比约 1.081。若与其他工作重叠，收益还会更低。
:::

## 代码与延伸阅读

- [本课的 Python 练习](https://github.com/adamw199112/AI_infra/blob/main/examples/lessons/20_nsight.py) · 只需 Python 3.10 或更高版本
- [Nsight Systems 使用指南](https://docs.nvidia.com/nsight-systems/UserGuide/index.html)
- [Nsight Compute 命令行](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html)
