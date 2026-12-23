---
view: article
order: 69
title: Megatron-Core 怎样给 16 个 rank 分通信组？
description: 从全局编号反推出 TP、DP、PP 三个坐标，查出 rank 5 的通信对象，再沿 Megatron-Core 源码核对哪些通信跨节点。
section: megatron
level: 进阶
minutes: 14
---

> 先读 [第 12 课 · 一张 GPU 放不下模型怎么办？](./parallelism.md) 和 [第 67 课 · DDP 梯度桶怎样让通信与计算重叠？](./gradient-buckets.md)

两台机器各有八张 GPU。训练日志里，rank 5 和 rank 4 一起计算某一层，和 rank 7 一起同步梯度，又把前向结果发给 rank 13。为什么同一个进程需要三组不同的通信对象？只要知道三个并行维度的大小和排列顺序，就能在读日志前写出答案。

## 先给进程标上三个坐标

一个 rank 在这里代表一个训练进程，每个进程使用一张 GPU。约定全局 rank 0 到 7 在节点 A，8 到 15 在节点 B，对应实验中的节点 0 和节点 1。只考虑稠密模型的张量并行 TP、数据并行 DP 和流水线并行 PP。每个流水线阶段是一段连续的层，不启用虚拟流水线。

```mermaid
graph LR
    A[全局编号 5] --> B[还原三个坐标]
    B --> C[只改变张量分片]
    B --> D[只改变数据副本]
    B --> E[只改变流水线阶段]
```

先取 TP=2、PP=2。每份模型沿张量维度切成两片，沿深度切成两段，共需 $2\times2=4$ 张卡。于是这 16 个进程能组成 $16/4=4$ 份模型副本，即 DP=4。

用 $t$ 表示张量分片编号，$d$ 表示数据副本编号，$p$ 表示流水线阶段编号，全部从 0 开始。本课先让 $t$ 变化最快，其次是 $d$，最后是 $p$。全局编号为

$$
r=t+\mathrm{TP}\,(d+\mathrm{DP}\,p)
$$

可以把它看成三层循环，外层遍历阶段，中层遍历副本，内层遍历分片。下表每格列出同一阶段、同一副本中的两个分片。

|阶段与位置|副本 0|副本 1|副本 2|副本 3|
|---|---|---|---|---|
|阶段 0，节点 A|0、1|2、3|4、5|6、7|
|阶段 1，节点 B|8、9|10、11|12、13|14、15|

反推时先把 5 除以 2，余数 1 给出 $t$。再把商 2 除以 4，余数 2 给出 $d$，商 0 给出 $p$。所以 rank 5 是副本 2 中第 0 段的第 1 个张量分片。

## 固定两个坐标，另一个坐标决定组员

|rank 5 所在组|固定坐标|全局 rank 列表|本次协作|
|---|---|---|---|
|TP|$d=2,p=0$|4、5|两片共同完成同一层的运算|
|DP|$t=1,p=0$|1、3、5、7|同一个参数分片在四份数据上的梯度同步|
|PP|$t=1,d=2$|5、13|前向把激活传给下一段，反向接收对应梯度|

注意副本 2 的完整成员是 4、5、12、13。它们合起来处理同一份样本。DP 组里的 1、3、5、7 则分别来自四个副本，各自负责同一位置的参数分片。如果直接在世界组上归约这个梯度，即使碰巧张量形状一致，也可能把不同层或不同分片混在一起。

在当前排列下，TP 和 DP 的组员都在同一台机器上，PP 的两个阶段跨节点。这个结论依赖进程启动时的节点分布。全局 rank 5 在 TP 组内编号为 1，在 DP 组内为 2，在 PP 组内为 0。它的机器内进程编号还要看启动器如何分配，不能拿其中一个组内编号直接选择设备。

## 实验 · 为所有进程生成分组

按固定坐标给 rank 分类，同一个键收集到的就是一组。下面遍历 TP 和 PP 各取 1、2、4 的九种组合。每个维度都应把 16 个 rank 恰好划分一次。

```python
from itertools import product

def mesh(tp, pp):
    assert 16 % (tp * pp) == 0
    dp = 16 // (tp * pp)
    groups = [{}, {}, {}]
    for r in range(16):
        q, t = divmod(r, tp)
        p, d = divmod(q, dp)
        assert r == t + tp * (d + dp * p)
        for table, key in zip(groups, [(d, p), (t, p), (t, d)]):
            table.setdefault(key, []).append(r)
    for table, size in zip(groups, [tp, dp, pp]):
        assert len(table) == 16 // size
        assert all(len(g) == size for g in table.values())
        assert sorted(r for g in table.values() for r in g) == list(range(16))
    return groups

def peers(groups, rank):
    return [next(g for g in table.values() if rank in g) for table in groups]

for tp, pp in product((1, 2, 4), repeat=2):
    groups = mesh(tp, pp)
    print(tp, pp, peers(groups, 5))
    for r in range(16):
        a, b, c = map(set, peers(groups, r))
        assert a & b == a & c == b & c == {r}

assert peers(mesh(2, 2), 5) == [[4, 5], [1, 3, 5, 7], [5, 13]]
```

每行先打印 TP、PP，再按 TP、DP、PP 的顺序打印三组成员。默认配置共有 8 个 TP 组、4 个 DP 组和 8 个 PP 组。两个方向的组只在当前 rank 处相交。如果把 DP 的键误写成 `(d, p)`，默认配置下组大小就会先出错。

[打开三维并行分组实验，选中 rank 5，逐组核对高亮的成员 →](../labs/mesh.md)

## 沿 Megatron-Core 的三处代码核对

本课固定 NVIDIA Megatron-LM 的 `core_v0.14.0` 标签。阅读训练配置时，先找 `--tensor-model-parallel-size 2` 和 `--pipeline-model-parallel-size 2`，再确认启动器给出的世界大小为 16。这里只列出要核对的参数，启动训练还需要模型、数据和分布式环境配置。

1. 打开 [训练初始化代码](https://github.com/NVIDIA/Megatron-LM/blob/core_v0.14.0/megatron/training/initialize.py#L345-L360)，找到 `mpu.initialize_model_parallel` 的 `order`。默认顺序是 `tp-cp-ep-dp-pp`。本课的上下文并行 CP 和专家并行 EP 大小都为 1，去掉这两个坐标后就是 `tp-dp-pp`。
2. 打开 [parallel_state.py 的 RankGenerator](https://github.com/NVIDIA/Megatron-LM/blob/core_v0.14.0/megatron/core/parallel_state.py#L367-L441)。`get_ranks('dp')` 先调用 `get_mask` 标记允许变化的维度。其余维度决定组号，对应练习中 DP 表的键 `(t, p)`。
3. 查看 [掩码分组函数](https://github.com/NVIDIA/Megatron-LM/blob/core_v0.14.0/megatron/core/parallel_state.py#L275-L300) 如何用各维长度的前缀乘积计算步长。默认配置下，三个有效坐标的步长依次为 1、2、8。于是同一 DP 组的全局编号每次加 2，同一 PP 组每次加 8。

若已有运行中的训练代码，可在所有进程完成模型并行初始化后插入以下诊断片段。它依赖 Megatron-Core 和支持 `get_process_group_ranks` 的 PyTorch。只打印当前进程所属的组，不需要额外发起集合通信。

```py
import torch.distributed as dist
from megatron.core import parallel_state as ps

for name, group in [
    ("tp", ps.get_tensor_model_parallel_group()),
    ("dp", ps.get_data_parallel_group()),
    ("pp", ps.get_pipeline_model_parallel_group()),
]:
    print(dist.get_rank(), name, dist.get_rank(group),
          dist.get_process_group_ranks(group), flush=True)
```

每行依次打印全局编号、维度名称、组内编号和全体组员的全局编号。对照启动器记录的主机名，才能确认哪些通信真的经过跨节点网络。

## 换一种排列会发生什么

该版本的训练入口还支持 `--use-tp-pp-dp-mapping`。开启后有效顺序变为 `tp-pp-dp`，公式改成 $r=t+\mathrm{TP}\,(p+\mathrm{PP}\,d)$。并行度保持不变，rank 5 的 TP 组仍是 4、5，PP 组变为 5、7，DP 组变为 1、5、9、13。

此时 PP 可以留在节点内，DP 却跨了节点。选型时要分别看流水线每个微批的激活和梯度流量、DP 的同步频率与重叠程度，以及互连带宽。只记录 TP、DP、PP 的大小，无法复现实验的通信布局。

## 自测

**基础题** 在默认配置下，rank 13 的三个坐标和 DP 组是什么？

::: details 查看推导
13 除以 2 得 6 余 1，6 除以 4 得 1 余 2。三个坐标依次为 1、2、1。固定分片 1 和阶段 1，DP 组为 9、11、13、15。
:::

**进阶题** 保持默认排列，改成 TP=4、PP=4。rank 5 的 PP 组有哪些成员？是否每个阶段边界都跨节点？

::: details 查看解法
此时 DP=1，rank 5 的坐标为 1、0、1。PP 组为 1、5、9、13。1 到 5 在节点 A，5 到 9 跨节点，9 到 13 在节点 B。只有中间的阶段边界跨节点。
:::

## 代码与延伸阅读

- [本课的 Python 练习](https://github.com/adamw199112/AI_infra/blob/main/examples/lessons/69_megatron_mesh.py) · 只需 Python 3.10 或更高版本
- [Megatron-LM 的进程排列选项](https://github.com/NVIDIA/Megatron-LM/blob/core_v0.14.0/megatron/training/arguments.py#L2474-L2477)
- [PyTorch 2.8 查询进程组成员](https://docs.pytorch.org/docs/2.8/distributed.html#torch.distributed.get_process_group_ranks)
- [Megatron-LM 论文中的多维并行组合](https://arxiv.org/abs/2104.04473)
