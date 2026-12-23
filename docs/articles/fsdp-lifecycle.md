---
view: article
order: 71
title: FSDP2 怎样用一片权重完成整层计算？
description: 跟踪参数收集、前向重分片和梯度归约，用两个 CPU 进程观察 PyTorch fully_shard 在一次训练中切换的张量。
section: fsdp
level: 进阶
minutes: 15
---

> 先读 [第 35 课 · PyTorch DDP](./ddp.md)、[第 36 课 · DeepSpeed ZeRO 的三个阶段](./zero.md) 和 [第 70 课 · 流水线与微批次](./pipeline-batches.md)

一个线性层的权重有 16 行，每个进程只保存 8 行。它怎样给自己的样本算出全部 16 个输出？第 36 课按模型状态讨论了哪些数据可以分片。这次跟着 PyTorch 2.8 的 FSDP2 走一遍训练步骤，在前向入口和反向结束后亲自检查权重与梯度的形状。

## 沿着同一个参数走一遍

```mermaid
graph LR
    A[本地参数分片] --> B[前向前收集] --> C[前向后重分片]
    C --> D[反向前再收集] --> E[梯度归约并分片] --> F[本地更新]
```

设两个数据并行进程分别处理不同样本。它们使用一维设备网格，沿权重矩阵的第 0 维均匀切分。FSDP2 用分布式张量 `DTensor` 表示分片参数。读取 `weight.shape` 仍能看到全局形状，检查本地实际持有的部分要看 `weight.to_local().shape`。

本课把 `reshard_after_forward` 显式设为 `True`，让各层在前向后释放完整工作参数。假设每层只执行一次前向和一次反向，不使用激活重计算或梯度累积。

|时刻|每个进程做什么|观察对象|
|---|---|---|
|进入前向前|通过 All-Gather 收集各进程的参数片段|完整工作权重|
|执行前向|在本地样本上做完整线性变换|输出含所有通道|
|退出该组前向|释放完整工作参数，恢复分片表示|原始精度的参数分片|
|该组开始反向|重新收集必要的工作权重|反向所需的完整参数|
|梯度就绪|Reduce-Scatter 汇总各进程梯度，每个进程保留自己负责的部分|归约后的梯度分片|
|优化器更新|用本地梯度更新对应的参数和优化器状态|更新后的分片|

这里有两个独立的问题。**数据并行分片组**决定哪些进程共同持有一份模型状态。**参数通信组**决定一次收集哪些层。即使由四个进程分片，也可以每两层一起收集。改变后者不会自动改变每个参数分成几片。

## 实验 · 只用标准库还原一次更新

把 16 行权重缩为 4 个标量。每个进程负责相邻两个，两个进程都有各自的完整局部梯度。为便于手算，设两边样本数相等，使用局部平均损失，再按进程数取平均。这个小实验用列表模拟数据的归属，用一次 SGD 更新验证结果。

```python
from itertools import chain

shards = [[10, 20], [30, 40]]
full = list(chain.from_iterable(shards))
grads = [[2, 4, 6, 8], [6, 8, 10, 12]]
parts = []
for rank, weights in enumerate(shards):
    start = rank * len(weights)
    own = [sum(g[j] for g in grads) / len(grads)
           for j in range(start, start + len(weights))]
    parts.append(own)

updated = [[w - 0.5 * g for w, g in zip(ws, gs)]
           for ws, gs in zip(shards, parts)]
reference = [w - 0.5 * (x + y) / 2
             for w, x, y in zip(full, *grads)]
assert parts == [[4, 6], [8, 10]]
assert list(chain.from_iterable(updated)) == reference
print(parts, updated)
```

第一个进程拿到梯度 4、6，第二个进程拿到 8、10。本地更新后拼成 8、17、26、35，恰好等于完整参数上的更新。若两边的样本数或有效 Token 数不同，要先核对目标损失的分母，直接平均两个局部均值可能改变训练目标。

## 把通信边界放在会被调用的模块上

PyTorch 2.8 的 `torch.distributed.fsdp.fully_shard` 就地处理模块。一次调用管理这个模块里尚未被下层调用接管的参数。下面摘自[双进程实验的完整代码](https://github.com/adamw199112/AI_infra/blob/main/examples/training/fsdp_cpu.py)，模型有八层，每两层用一个 `nn.Sequential` 串起来。

```py
    model = nn.Sequential(*(
        nn.Sequential(nn.Linear(16, 16, bias=False),
                      nn.Linear(16, 16, bias=False)) for _ in range(4)
    ))
    policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16,
                                  reduce_dtype=torch.float32)
    for group in model:
        fully_shard(group, mesh=mesh, mp_policy=policy, reshard_after_forward=True)
    fully_shard(model, mesh=mesh, mp_policy=policy, reshard_after_forward=True)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
```

先处理四个子模块，再处理根模块，最后用分片后的参数创建优化器。这里所有权重已经归属四个子模块，根模块没有额外的权重需要收集。若模型在这些组之外还有词嵌入或输出头，根模块可能还有自己的通信量。

调用 `model(x)` 时让每个子模块也经由 `group(x)` 的正常调用路径执行，模块钩子才能及时收集和释放权重。手动调用 `group.forward(x)` 会绕开该组的模块调用钩子。只有 `nn.ModuleList` 保存层、在外面直接遍历时，可逐个处理会被调用的层，或者改用真正执行前向的分组模块。PyTorch 2.8 不支持直接把没有前向实现的 `ModuleList` 传给 `fully_shard`。

## 在 CPU 上看见分片和完整参数

使用安装了 Gloo 的 PyTorch 2.8.0，在仓库根目录运行。两个进程使用相同种子初始化模型，再各自生成不同输入。脚本在第一个分组内部的首层挂钩，确保观察时外层已经完成收集。

```bash
OMP_NUM_THREADS=1 torchrun --standalone --nproc-per-node=2 examples/training/fsdp_cpu.py
```

在 Linux、Python 3.12、PyTorch 2.8.0+cpu 环境中实跑得到以下两行。省略 Gloo 的连接日志，两个进程的输出顺序可能不同。

```text
0 local (8, 16) forward ((16, 16), torch.bfloat16) grad (8, 16) torch.float32 updated
1 local (8, 16) forward ((16, 16), torch.bfloat16) grad (8, 16) torch.float32 updated
```

脚本还检查前向退出后首层恢复原来的分片参数、反向后梯度有限、优化器确实更新了本地权重，以及 AdamW 一阶矩和二阶矩与本地分片形状相同。这里每层只有 256 个参数，结果只验证参数生命周期。下一课将另设一个大模型做显存预算。

## 在本地核对 API

安装版本可能影响默认值。用 `inspect.unwrap` 找到装饰器内层函数的源文件，配合帮助文档阅读 `reshard_after_forward` 和 `mp_policy` 的说明。

```bash
python -c "import torch, inspect; from torch.distributed.fsdp import fully_shard; print(torch.__version__); print(inspect.getsourcefile(inspect.unwrap(fully_shard))); print(inspect.signature(fully_shard))"
python -c "from torch.distributed.fsdp import fully_shard; help(fully_shard)"
```

PyTorch 2.8 默认传入 `None` 时，非根模块在前向后重分片，根模块通常保留完整参数。显式设为 `False` 可避免该组反向前的重复收集，但完整权重要停留更久。下一课先固定完全重分片，再单独改变预取与分组大小。

[打开 FSDP 显存实验，分辨进程数和每组层数 →](../labs/shards.md)

## 自测

**基础题** 两进程实验的权重在前向之前显示全局形状为 16 × 16，是否代表分片失败？

::: details 查看推导
全局形状描述逻辑矩阵。先确认它是 DTensor，再看本地张量。本例按第 0 维均匀分片，本地是 8 × 16。进入分组内部时再检查工作权重，此时应看到完整的 16 × 16。
:::

**进阶题** 八层每两层一组，根模块没有额外参数。沿用本课假设，单步有几次参数收集和梯度归约分片？若各组前向后都保留完整参数呢？

::: details 查看解法
四个非空通信组各自前向和反向收集一次，共八次 All-Gather，梯度共四次 Reduce-Scatter。若都保留完整参数，收集减少到四次，梯度归约仍有四次。这里数的是算法层面的集合操作，实际剖析时一次操作可能拆成多个内核。
:::

## 代码与延伸阅读

- [本课的 Python 练习](https://github.com/adamw199112/AI_infra/blob/main/examples/lessons/71_fsdp_lifecycle.py) · 只需 Python 3.10 或更高版本
- [PyTorch 2.8 的 fully_shard、FSDPModule 与混合精度策略](https://docs.pytorch.org/docs/2.8/distributed.fsdp.fully_shard.html)
- [PyTorch 2.8 的分布式张量 DTensor](https://docs.pytorch.org/docs/2.8/distributed.tensor.html)
- [PyTorch 官方 FSDP2 教程](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html)
