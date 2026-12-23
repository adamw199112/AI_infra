---
view: article
order: 70
title: 微批越多，流水线气泡就越小吗？
description: 在同一个全局批量下比较两种切分方式，逐时隙模拟 GPipe 和 1F1B，检查每个阶段要同时保留几份前向状态。
section: megatron
level: 进阶
minutes: 16
---

> 先读 [第 69 课 · Megatron-Core 怎样给 16 个 rank 分通信组？](./megatron-mesh.md) 和 [第 35 课 · 从零实现一个 PyTorch DDP 训练程序](./ddp.md)

16 张卡，每个微批有 2 条样本，连续处理 4 个微批再更新参数。这一步消耗了 128 条样本吗？先数清有多少份模型在处理不同的数据，再看看等待梯度的时间能否用下一批的前向计算填上。

## 一次更新到底用了几条样本

延续上一课的默认配置，TP=2、PP=2、DP=4。固定一个数据副本，它的四张卡共同完成两段模型的计算。对同一微批，张量分片处理的是同一批样本，后续流水线阶段接到的也是这一批样本的中间结果。

记每个副本的微批大小为 $b$，每次更新累积的微批数为 $M$，数据副本数为 $D$。各副本的样本互不重复，每个微批都满载，则全局批量为

$$
G=bMD=2\times4\times4=32
$$

```mermaid
graph LR
    A[每个副本八条样本] --> B[分成四个微批] --> C[流水线前向与反向] --> D[四个副本同步梯度] --> E[一次参数更新]
```

图中画的是数据依赖。实际梯度通信可以和反向计算重叠。若各样本等权、各微批损失都已取均值、DP 又按副本求平均，就还需要对四个微批的贡献取平均。使用框架时先确认它已经做了哪些缩放。若目标是按有效 Token 求均值，不同微批的有效长度可能不同，此时需按有效 Token 总数归一化。

## 两种调度排同样的八项工作

先看一个副本。每个阶段都有 4 次前向和 4 次反向。记 `F0` 为微批 0 的前向，`B0` 为它的反向。假设各阶段的一次前向或反向都占一个时隙，每个阶段同一时隙只能做一件事，忽略通信、优化器和重计算耗时。

每个微批要依次完成阶段 0 前向、阶段 1 前向、阶段 1 反向、阶段 0 反向。前一个时隙结束的结果，到下一个时隙才可使用。下表的 `--` 表示阶段空闲。

```text
时隙          01 02 03 04 05 06 07 08 09 10
GPipe 阶段 0  F0 F1 F2 F3 -- -- B3 B2 B1 B0
GPipe 阶段 1  -- F0 F1 F2 F3 B3 B2 B1 B0 --
1F1B  阶段 0  F0 F1 -- B0 F2 B1 F3 B2 -- B3
1F1B  阶段 1  -- F0 B0 F1 B1 F2 B2 F3 B3 --
```

**GPipe 式调度**先做完所有前向，再做反向。这里选择逆序反向。到时隙 4 结束，阶段 0 的四个微批都已完成前向，没有一个完成反向。

**非交错 1F1B 调度**先预热流水线，随后按一次前向、一次反向交替执行，最后排空剩下的反向。阶段 0 在时隙 2 完成 `F1` 后，仍须等阶段 1 在时隙 3 完成 `B0`，所以不能立刻反向。这里的交替是每个阶段自己的执行顺序，允许中间有等待。

两种方案都在时隙 10 结束。差别在于阶段 0 同时处于“已前向、未完成反向”状态的微批数，峰值从 4 降到 2。阶段 1 的峰值则从 4 降到 1。若每份状态大小相同，这会减少需要同时保存的激活。真实峰值还取决于重计算策略、层大小、通信缓冲和张量释放时机。

## 给气泡比例选对分母

设有 $P$ 个流水线阶段。GPipe 式调度的第一个微批前向需要穿过 $P$ 段，之后每个时隙完成一个前向，共需 $M+P-1$ 个时隙。反向同样如此。在本课的等时模型下，非交错 1F1B 也有相同的总时长。两种调度都在一轮更新结束前排空流水线。

$$
T=2(M+P-1),\qquad
f_{\rm idle}=\frac{T-2M}{T}=\frac{P-1}{M+P-1}
$$

默认配置下，每段忙 8 个时隙、空 2 个，空闲占总时长的 20%。如果把空闲时间除以忙碌时间，会得到 $2/8=25\%$。这是相对有效计算多出来的时间比例。两种口径在论文和日志里都可能出现，先核对分母再比较数字。

## 实验 · 让数据依赖决定何时执行

下面给每个阶段排好任务顺序，再让它们按时隙前进。`done` 只保存先前时隙完成的操作。每轮结束统一提交 `finished`，避免同一微批在一个时隙内穿过多段。代码检查 1、2、4 个阶段和每次更新 1 到 16 个微批的组合。

```python
from collections import deque

def simulate(stages, m, alternate):
    queues = []
    for p in range(stages):
        warm = min(stages - 1 - p, m) if alternate else m
        order = [("F", i) for i in range(warm)]
        for i in range(m - warm):
            order += [("F", i + warm), ("B", i)]
        tail = range(m - warm, m) if alternate else reversed(range(m))
        queues.append(deque(order + [("B", i) for i in tail]))

    done, rows = set(), [[] for _ in queues]
    live, peak = [0] * stages, [0] * stages
    while any(queues):
        finished = []
        for p, q in enumerate(queues):
            rows[p].append("--")
            if not q:
                continue
            op, i = q[0]
            prev = p - 1 if op == "F" else p + 1
            if 0 <= prev < stages and (prev, op, i) not in done:
                continue
            if op == "B":
                assert (p, "F", i) in done
            q.popleft()
            rows[p][-1] = op + str(i)
            live[p] += 1 if op == "F" else -1
            peak[p] = max(peak[p], live[p])
            finished.append((p, op, i))
        assert finished
        done.update(finished)
    assert not any(live) and len(done) == 2 * stages * m
    return rows, peak

for p in (1, 2, 4):
    for m in range(1, 17):
        for alternate in (False, True):
            rows, peak = simulate(p, m, alternate)
            assert len(rows[0]) == 2 * (m + p - 1)
            assert peak[0] == (min(m, p) if alternate else m)
            if (p, m) == (2, 4):
                print("1F1B" if alternate else "GPipe", peak)
                for row in rows:
                    print(" ".join(row))
```

输出中的 `[4, 4]` 和 `[2, 1]` 分别是两个阶段保留的微批状态峰值。可以把最后的打印条件改成 `(4, 2)`。此时微批数比阶段数还少，首段即使采用 1F1B 也会保留两份状态，空闲比例达到 $3/5=60\%$。

## 从 Megatron-Core 的配置找到这张时间表

沿用 Megatron-LM `core_v0.14.0`。固定全局批量，不做批量爬升，不自动缩小无法整除的批量，不启用虚拟流水线。下面是 16 个训练进程对应的参数片段，完整训练还需要模型和数据配置。

```text
--tensor-model-parallel-size 2
--pipeline-model-parallel-size 2
--micro-batch-size 2
--global-batch-size 32
```

先看 [ConstantNumMicroBatchesCalculator](https://github.com/NVIDIA/Megatron-LM/blob/core_v0.14.0/megatron/core/num_microbatches_calculator.py#L298-L353)。它先计算微批大小与 DP 的乘积 8，检查全局批量能否被 8 整除，再得出 `num_micro_batches=4`。若只把全局批量改为 30，在本课配置下会触发整除检查。

再看 [get_forward_backward_func](https://github.com/NVIDIA/Megatron-LM/blob/core_v0.14.0/megatron/core/pipeline_parallel/schedules.py#L124-L132)。PP 大于 1 且没有虚拟流水线时，选择 `forward_backward_pipelining_without_interleaving`。GPipe 式顺序是本课提供的对照组。

在 [非交错流水线实现](https://github.com/NVIDIA/Megatron-LM/blob/core_v0.14.0/megatron/core/pipeline_parallel/schedules.py#L2078-L2269) 中，编号为 $p$ 的阶段先做 $\min(P-p-1,M)$ 次预热前向。默认阶段 0 预热一次，阶段 1 零次。进入稳态后先执行新的前向，再从队首取出最早等待的微批做反向。因而阶段 0 在第一次反向之前已经做了两次前向。最后的循环只处理剩下的反向。

## 多切几个微批，什么量保持不变

固定 16 张卡和默认并行度，比较三种方案。

|每副本微批大小|每次更新微批数|全局批量|理想空闲占比|
|---:|---:|---:|---:|
|2|4|32|20.0%|
|2|8|64|11.1%|
|1|8|32|11.1%|

第二行翻倍了每次更新的样本数，可能改变优化过程。若想在同一训练任务上比较调度，先对照第一行和第三行。第三行每个微批更小，矩阵乘效率可能下降，消息次数也会变多。两行的一个时隙未必一样长。

例如第一行若每个时隙占 10 ms，整步用 100 ms。第三行需要 18 个时隙，每个时隙必须短于约 5.56 ms 才能更快。这是根据假定时长算出的门槛。实际比较应记录相同有效样本量下的步时、峰值显存和每秒有效 Token 数。

[打开三维并行分组实验，固定微批大小为 2，观察全局批量和气泡怎样一起变化 →](../labs/mesh.md)

如果改成 1F1B 后仍然放不下模型，可以分别测量激活和常驻训练状态的占用。若后者占主导，[第 71 课](./fsdp-lifecycle.md) 会跟踪如何在数据并行组内分片存储参数，再在计算前收集它们。

## 自测

**基础题** 将 TP 保持为 2、PP 增加到 4，世界大小仍为 16。每副本每个微批有 2 条样本，维持全局批量 32 要累积几次？

::: details 查看推导
DP 降为 2，需要 32 除以 2 再除以 2，共 8 个微批。此时理想空闲占比为 3/11，约 27.3%。若仍用 4 个微批，全局批量会降至 16。
:::

**进阶题** 默认两段流水线中，若 1F1B 与 GPipe 的理想空闲比例相同，为什么仍然值得换调度？

::: details 查看解法
1F1B 让部分微批更早完成反向，首段同时等待反向的微批峰值从 4 变成 2。若内存瓶颈来自保存的激活，节约出的空间可能允许增加微批大小或减少重计算。参数、梯度和优化器状态仍占空间，不能据此推断显存会减半。
:::

## 代码与延伸阅读

- [本课的 Python 练习](https://github.com/adamw199112/AI_infra/blob/main/examples/lessons/70_pipeline_batches.py) · 只需 Python 3.10 或更高版本
- [Megatron-LM 的微批与全局批量参数](https://github.com/NVIDIA/Megatron-LM/blob/core_v0.14.0/megatron/training/arguments.py#L1746-L1758)
- [GPipe 的同步流水线训练](https://arxiv.org/abs/1811.06965)
- [Megatron-LM 的非交错与交错调度](https://arxiv.org/abs/2104.04473)
