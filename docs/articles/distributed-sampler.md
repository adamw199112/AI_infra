---
view: article
order: 94
title: 两个 drop_last 开关，为什么一个丢两条，另一个又丢三条？
description: 把 17 条样本分给 3 个 rank，逐批核对 DistributedSampler 的补齐与截断、DataLoader 的尾批和 set_epoch 产生的排列。
section: dataset
level: 进阶
minutes: 15
---

> 先读 [第 93 课 · 怎样查出样本重读和漏读？](./data-shards.md) 和 [第 35 课 · 从零实现一个 PyTorch DDP 训练程序](./ddp.md)

上节课的 17 条样本现在可以按索引直接访问。三个数据并行进程各用一张卡，每卡批大小为 2。跑完一轮，三个进程都交出了 3 个完整批次。算下来一共训练了 18 次样本，多出来的一次来自哪里？

在 PyTorch 2.8 中，`DistributedSampler` 和 `DataLoader` 各有一个名为 `drop_last` 的参数。找到它们分别在哪一步生效，就能解释为什么同一份数据既可能被补到 18 条，也可能只剩下 12 条。

## 第一道选择发生在分给各个 rank 之前

本课使用长度固定、索引与样本对应关系稳定的数据集（map-style dataset）。令样本数为 $N$，数据并行副本数为 $R$，每卡批大小为 $B$。样本 ID 就是从 0 到 $N-1$ 的索引。先明确指定 `shuffle=False`，便于手算。

```mermaid
graph LR
    A[补齐或截断] --> B[按进程交错取样]
    B --> C[本地组批]
    C --> D[保留或丢弃尾批]
```

为了让每个 rank 分到相同数量的索引，`DistributedSampler` 先算出每个 rank 应拿到的条数 $m$，再将全局索引序列调到恰好 $Rm$ 项。

- **采样器 `drop_last=False`**，每个 rank 取 $m=\lceil N/R\rceil$ 条。缺多少项，就从当前序列的开头补多少项。若序列太短，循环使用它的前缀。
- **采样器 `drop_last=True`**，每个 rank 取 $m=\lfloor N/R\rfloor$ 条。只保留前 $Rm$ 项，丢弃其余的尾部。

默认例子是 $N=17$、$R=3$。关闭采样器丢弃时，每个 rank 应拿 6 条，所以全局序列在 16 后面再补一个 0。随后 rank $r$ 从位置 $r$ 开始，每隔 3 项取一个索引。把连续三项写成一行，沿列往下读就是每个 rank 的样本顺序。

|本地第几条|rank 0|rank 1|rank 2|
|---:|---:|---:|---:|
|1|0|1|2|
|2|3|4|5|
|3|6|7|8|
|4|9|10|11|
|5|12|13|14|
|6|15|16|**0（补齐）**|

第一行和最后一行的两个 0 指向同一条样本。各个 rank 不需要传输这张表，只需按同样的规则生成同一份索引序列，再取自己的部分。若打开采样器丢弃，直接把原来的 17 项截到 15 项，表中只有前五行，样本 15 和 16 不会被选中。

## 第二道选择发生在每个 rank 内部

`DataLoader` 使用 `batch_size=2` 自动组批时，内部的 `BatchSampler` 每次把当前 rank 相邻的两个索引组成一批。以 rank 2 为例，保留补齐项时得到 `[2, 5]`、`[8, 11]`、`[14, 0]`。最后一批长度正好是 2，所以此时打开加载器的 `drop_last` 也不会把补齐项去掉。

如果采样器先截断，rank 2 只有 `[2, 5]`、`[8, 11]`、`[14]`。此时再打开加载器的 `drop_last`，最后的 14 就会被丢掉。另外两个 rank 同时丢掉 12 和 13。第二道选择合计又丢了三项。

|采样器丢尾|加载器丢尾|每卡各批大小|训练总条次|不同样本数|多用次数|遗漏数|
|---|---|---|---:|---:|---:|---:|
|关|关|2、2、2|18|17|1|0|
|关|开|2、2、2|18|17|1|0|
|开|关|2、2、1|15|15|0|2|
|开|开|2、2|12|12|0|5|

上表假设训练循环完整消费每个批次。令最终交给训练的总条次为 $T$，不同样本数为 $U$，则多用次数为 $T-U$，遗漏数为 $N-U$。一条样本出现四次要算三次额外使用。两个指标都要从最后交付的批次统计。

[打开分布式采样与补齐实验，先只打开加载器丢尾，再打开采样器丢尾 →](../labs/sampler.md)

## 实验 · 从索引还原最终训练批次

下面用标准库回放不打乱时的行为。`i % n` 表示从开头循环补齐，能处理样本数少于 rank 数的情形。`rows` 保留采样器给出的索引，`batches` 保存本地组批结果，方便查找某条样本是在哪一步消失的。

```python
def plan(n, replicas, batch, sampler_drop=False, loader_drop=False):
    m = n // replicas if sampler_drop else (n + replicas - 1) // replicas
    indices = [i % n for i in range(m * replicas)]
    rows = [indices[r::replicas] for r in range(replicas)]
    batches = []
    for row in rows:
        keep = m - m % batch if loader_drop else m
        batches.append([row[i:i + batch] for i in range(0, keep, batch)])
    used = [x for local in batches for group in local for x in group]
    total, unique = len(used), len(set(used))
    return rows, batches, (total, unique, total - unique, n - unique)

for sampler_drop in (False, True):
    for loader_drop in (False, True):
        _, batches, stats = plan(17, 3, 2, sampler_drop, loader_drop)
        print(sampler_drop, loader_drop, batches[2], stats)

assert plan(17, 3, 2)[2] == (18, 17, 1, 0)
assert plan(17, 3, 2, True, True)[2] == (12, 12, 0, 5)
assert plan(13, 3, 2, False, True)[2] == (12, 12, 0, 1)
assert plan(1, 4, 2)[2] == (4, 1, 3, 0)
```

每行依次打印两层开关、rank 2 交付的批次，以及表格最后四列的全局计数。

```text
False False [[2, 5], [8, 11], [14, 0]] (18, 17, 1, 0)
False True [[2, 5], [8, 11], [14, 0]] (18, 17, 1, 0)
True False [[2, 5], [8, 11], [14]] (15, 15, 0, 2)
True True [[2, 5], [8, 11]] (12, 12, 0, 5)
```

这个练习还可以怎样验证？将样本数从 1 遍历到 36，副本数和每卡批大小各取 2、3、4，再分别切换两个开关。我们用 PyTorch 2.8.0+cpu 的 `DistributedSampler` 和 `DataLoader` 逐个 rank 核对了这 1,296 种组合，采样索引和交付的批次都与练习一致。

把网页实验的样本数改为 13，关闭采样器丢尾、打开加载器丢尾。采样器先补 0 和 1，共有 15 个位置。每个 rank 分到 5 项，最后各丢一项，丢掉的正是 12、0、1。采样阶段发生了两次补齐，训练阶段却没有重复，反而遗漏了样本 12。

## 打乱时为什么各个 rank 要用同一个种子

`DistributedSampler` 默认开启 `shuffle`。在 PyTorch 2.8 源码的 `__iter__` 中，每个 rank 都用 `seed + epoch` 初始化一个生成器，再调用 `torch.randperm` 生成全局排列。后续补齐或截断、交错取样的步骤与前面相同。若把 rank 加进采样器的种子，各个进程就可能从不同排列里取自己的列，列与列之间可能重读或漏读。

在安装了 PyTorch 的环境中，下面的片段只观察 rank 0。显式指定副本数和 rank 就可以在单个 CPU 进程里复现它的采样行为，无需启动分布式训练。

```py
from torch.utils.data import DataLoader, DistributedSampler

sampler = DistributedSampler(range(17), num_replicas=3, rank=0,
                             shuffle=True, seed=7)
loader = DataLoader(range(17), batch_size=2, sampler=sampler)
for epoch in [0, 1, 0]:
    sampler.set_epoch(epoch)
    print(epoch, [batch.tolist() for batch in loader])
```

在 PyTorch 2.8.0+cpu 上运行，得到以下三个批次序列。

```text
0 [[9, 11], [6, 10], [15, 2]]
1 [[10, 12], [1, 16], [6, 14]]
0 [[9, 11], [6, 10], [15, 2]]
```

每轮要在**创建加载器迭代器之前**调用 `sampler.set_epoch(epoch)`，也就是放在 `for batch in loader` 之前。省略这一步，采样器会一直沿用原来的轮次。把轮次改回 0，本例就重放了原来的顺序。关闭打乱时，设置轮次不会改变索引顺序。

打乱会改变哪些样本落在开头或结尾，无法改变一轮需要补齐多少项。验证集若要求每个 ID 权重相同，要保留 ID 并排除补齐位置，或者在汇总时按 ID 去重。只把每个 rank 的损失总和和条次相加，重复项仍会被多算一次。

索引确定之后，这些批次何时能送到训练循环？[第 95 课](./loader-workers.md)跟踪两名 worker 的取样与交付时间。

## 自测

**基础题** 只有 1 条样本，4 个 rank，每卡批大小为 2。两个开关都关闭时训练几条？只打开加载器丢尾呢？

::: details 查看推导
采样器补成 `[0, 0, 0, 0]`，每个 rank 都拿到一条。两个开关都关闭时训练 4 条次，只有 1 个不同 ID，多用 3 次。打开加载器丢尾后，四个 rank 都没有完整批次，训练条次为 0，唯一的样本也没进训练。
:::

**进阶题** 样本数能整除副本数就能确保没有遗漏吗？取 18 条样本、3 个 rank、每卡批大小为 4，打开加载器丢尾，哪些样本没用到？

::: details 查看解法
采样器无需补齐或截断，每个 rank 各有 6 项。加载器只保留前 4 项，三个 rank 合计丢掉 6 项。按不打乱的顺序，遗漏的是最后两行，即 12 到 17。要让所有 rank 都拿满批且每条样本恰用一次，在本课规则下，样本数要能被 $RB$ 整除。
:::

## 代码与延伸阅读

- [第 94 课 Python 练习](https://github.com/adamw199112/AI_infra/blob/main/examples/lessons/94_distributed_sampler.py)
- [PyTorch 2.8 · DistributedSampler 的参数与 set_epoch 使用位置](https://docs.pytorch.org/docs/2.8/data.html#torch.utils.data.distributed.DistributedSampler)
- [PyTorch 2.8 源码 · 全局排列、补齐、截断和分发](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/utils/data/distributed.py)
- [PyTorch 2.8 源码 · BatchSampler 的尾批处理](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/utils/data/sampler.py#L285-L347)
