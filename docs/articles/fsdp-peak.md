---
view: article
order: 72
title: FSDP 常驻状态只有 2 GiB，峰值为什么会到 3.5 GiB？
description: 逐组列出分片常驻、完整工作参数和预取占用，在同一份显存预算下筛选 FSDP2 的参数分组粒度。
section: fsdp
level: 挑战
minutes: 14
---

> 先读 [第 71 课 · FSDP2 怎样用一片权重完成整层计算？](./fsdp-lifecycle.md) 和 [第 67 课 · DDP 梯度桶怎样让通信与计算重叠？](./gradient-buckets.md)

一个八层模型按四个进程分片，每卡需要为模型状态预留 2 GiB。假设连同激活等其他开销，一共只允许使用 3,840 MiB。把相邻两层合在一起收集，能否同时预取下一组？若把每组加大到四层，结论会改变吗？

## 先列清哪些张量同时在场

```mermaid
graph LR
    A[常驻分片] --> B[加上当前组完整参数]
    B --> C[检查是否预取下一组]
    C --> D[加上其他开销]
    D --> E[逐组取最大值]
```

沿用上一课的分片方式，换成一组便于手算的教学尺寸。模型有 8 个等大层，每层 $2^{26}$ 个参数，所有层均可均匀切分。以每个进程独占一张卡为例，只看**前向期间**的一段时间。这里没有使用上一课小模型的实际内存数据。

|项目|本课假设|
|---|---|
|原始参数分片|FP32，每个参数 4 字节|
|梯度分片|按 FP32 预留，每个参数 4 字节|
|Adam 一阶矩与二阶矩|各为 FP32，合计每个参数 8 字节|
|收集后的工作参数|BF16，每个参数 2 字节，额外计入当前完整组|
|其他内存|统一假设每卡 1,024 MiB，涵盖本例预留的激活和其他开销|

前三项合计每个参数 16 字节。第 36 课也用了 16 字节，但当时将低精度权重、低精度梯度和 FP32 主权重分别计入。这里持久保存的 FP32 参数直接供优化器更新，另计的是当前计算需要的完整 BF16 工作参数。不能再加一份 FP32 主权重。

梯度预算也有时间条件。调用 `zero_grad(set_to_none=True)` 后，实际前向可能没有分配这份梯度。Adam 的矩通常在首次更新时才创建。这里为三项都预留空间，便于跨配置比较。打包和解包缓冲、对齐、分配器碎片及额外通信内存没有单独建模，因此结果也不能当作真实峰值的上界。

## 分片组大小和每组层数分别改变什么

令 D 为共同分片的进程数，可取 2、4、8。令 g 为一次收集的层数，可取 1、2、4、8。按 $1\ \mathrm{MiB}=2^{20}$ 字节换算，每卡常驻预算 S 和每个完整工作组 W 分别为

$$
S=\frac{8\times2^{26}\times16}{D\times2^{20}}
=\frac{8192}{D}\ \mathrm{MiB}
$$

$$
W=\frac{g\times2^{26}\times2}{2^{20}}
=128g\ \mathrm{MiB}
$$

完整工作组要供本卡执行整层计算，因此 W 不随 D 缩小。若 D=4、g=2，当前组的完整 BF16 参数是 256 MiB。即使其中四分之一的数据可以由本地分片提供，程序也要为完整的工作表示留出空间。

在理想均匀分片下，收集这一组时每个进程需从其他进程得到约 $256\times3/4=192$ MiB 的参数内容。这里 192 MiB 回答有多少内容来自远端，256 MiB 回答需要存放多大的完整参数。实际链路收发还取决于集合通信算法和拓扑。

## 实验 · 沿前向顺序计算峰值

每组前向结束后都重分片，上一组的完整参数已释放。关闭预取时只计算当前组。打开预取时假设当前组和紧邻的下一组同时完整驻留。最后一组没有下一组。用列表保留每一步的总量，避免给首尾都加上不存在的临时副本。

```python
def forward_mib(world, layers, prefetch):
    assert world in (2, 4, 8) and layers in (1, 2, 4, 8)
    params = 2**26
    resident = 8 * params * 16 // world // 2**20
    work = layers * params * 2 // 2**20
    totals = []
    for start in range(0, 8, layers):
        ahead = work if prefetch and start + layers < 8 else 0
        totals.append(resident + 1024 + work + ahead)
    return resident, work, totals

base, full, steps = forward_mib(4, 2, True)
print(base, full, steps)
assert (base, full, steps) == (2048, 256, [3584, 3584, 3584, 3328])
for world in (2, 4, 8):
    for layers in (1, 2, 4, 8):
        peaks = [max(forward_mib(world, layers, flag)[2])
                 for flag in (False, True)]
        print(world, layers, peaks)
        assert peaks[1] - peaks[0] == (128 * layers if layers < 8 else 0)
```

默认四卡、每组两层、预取一组。第 1–2 层执行时还为第 3–4 层准备完整工作参数，每卡按 $2048+1024+256+256=3584$ MiB 计。前面三组的预算相同。执行到第 7–8 层时少了 256 MiB，回到 3,328 MiB。

固定 D=4，将不同粒度的结果并排比较。所有容量列的单位都是 MiB。

|每组层数|前向收集次数|一个完整组|无预取峰值|预取一组峰值|
|---:|---:|---:|---:|---:|
|1|8|128|3,200|3,328|
|2|4|256|3,328|3,584|
|4|2|512|3,584|4,096|
|8|1|1,024|4,096|4,096|

每组八层时整次前向只有一组，开关预取不会改变结果。若固定每组两层并预取，改用 2、4、8 个分片进程，对应预算分别为 5,632、3,584、2,560 MiB。翻倍的是分片进程数，只有常驻项随之减半。

[打开 FSDP 显存实验，先检查最后一组，再切换每组层数 →](../labs/shards.md)

## 同一预算下，哪两组实验最值得比较

回到开头的 3,840 MiB 限额。四卡、每组两层且预取可以进入下一轮实测，每组四层同时预取则超出 256 MiB。可以把「两层加预取」和「四层无预取」放在一起比较。两者估算峰值都是 3,584 MiB，但工作安排不同。

- 两层一组要发起四次前向参数收集，单次较小，有机会趁当前组计算时准备下一组。
- 四层一组只发起两次前向收集，启动开销可能更少，但当前组开算前必须拿齐更大的参数集合。

两种安排每个进程在这次前向都需要从远端取得约 768 MiB 的参数内容。决定暴露等待的因素还包括通信启动时机、计算时长和资源争用。若实际层大小差异大，应把表中的两份 W 换成相邻两组各自的字节数，逐组寻找最坏组合。

## 如何对照 PyTorch 的真实运行

实验里的预取开关控制一个**同时驻留假设**。PyTorch 2.8 的 FSDP2 本身就能隐式重叠收集与计算。对两个相邻且已经应用 `fully_shard` 的模块，调用 `current.set_modules_to_forward_prefetch([following])` 可以让 CPU 更早提交下一次收集。省略这行调用也可能存在重叠。需要在时间线和内存记录里确认两组工作参数实际重叠了多久。

真实测量时把首次优化器更新和稳态步骤分别记录。下面的代码片段放在已完成初始化和预热的单进程单卡训练循环中，`batch` 提前准备好，`device` 为当前进程绑定的 CUDA 设备。所有进程都要按相同顺序执行训练计算。

```py
optimizer.zero_grad(set_to_none=True)
torch.cuda.synchronize(device)
torch.cuda.reset_peak_memory_stats(device)
start = torch.cuda.memory_allocated(device)
output = model(batch)
torch.cuda.synchronize(device)
peak = torch.cuda.max_memory_allocated(device)
reserved = torch.cuda.max_memory_reserved(device)
print("forward MiB", start / 2**20, peak / 2**20, reserved / 2**20)
```

起点、活跃张量峰值和分配器保留峰值是三个不同的数。保留池里可能有旧的空闲块，分配器统计也可能不含 NCCL 直接分配的内存。比较所有进程中的最大值，并另做一次覆盖前向、反向和优化器更新的整步测量。诊断期间的同步会改变运行节奏，测吞吐时应恢复通常的调度方式。

下一课将分别讨论[参数、算子和累加的精度选择](./mixed-precision.md)，用于核实这份预算里的每个字节数。

## 自测

**基础题** 四个进程每次收集四层。只有当前组和下一组同时驻留时达到峰值。减少到每组两层，峰值下降多少？

::: details 查看推导
每个完整组从 512 MiB 减到 256 MiB，同时在场的两组合计减少 512 MiB。常驻项与其他项保持不变，峰值从 4,096 降到 3,584 MiB。
:::

**进阶题** 四卡、每组两层，若实际采集前向时梯度分片全部释放，其他条件和预取假设不变，模型给出的新峰值是多少？能以此承诺整步不会超出该值吗？

::: details 查看解法
每卡梯度分片占 $8\times2^{26}\times4/(4\times2^{20})=512$ MiB，调整后的前向峰值为 3,072 MiB。反向会重新产生梯度，还可能有通信临时缓冲和优化器工作区。单独的前向数据无法给出整步显存保证。
:::

## 代码与延伸阅读

- [本课的 Python 练习](https://github.com/adamw199112/AI_infra/blob/main/examples/lessons/72_fsdp_peak.py) · 只需 Python 3.10 或更高版本
- [PyTorch 2.8 的 FSDP2 分组与预取 API](https://docs.pytorch.org/docs/2.8/distributed.fsdp.fully_shard.html)
- [PyTorch CUDA 显存管理](https://docs.pytorch.org/docs/2.8/notes/cuda.html)
- [峰值张量显存的定义](https://docs.pytorch.org/docs/2.8/generated/torch.cuda.memory.max_memory_allocated.html)
- [内存快照与 PyTorch 分配器的可见范围](https://docs.pytorch.org/docs/2.8/torch_cuda_memory.html)
