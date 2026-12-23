---
view: article
order: 93
title: 八个文件分给四个读取进程，怎样查出样本重读和漏读？
description: 从一份可回放的分片清单出发，把 IterableDataset 分给不同 rank 和 worker，逐个核对样本 ID 与组批结果。
section: dataset
level: 进阶
minutes: 15
---

> 先读 [第 35 课 · 从零实现一个 PyTorch DDP 训练程序](./ddp.md) 和 [第 69 课 · Megatron-Core 怎样给 16 个 rank 分通信组？](./megatron-mesh.md)

一轮训练计划读取 17 条样本。两个训练进程分别报告读了 8 条和 9 条，合计刚好 17 条。事后核对却发现，样本 9 出现了两次，样本 11 从未出现。怎样在正式训练之前发现这个问题？

先给每条样本一个稳定的 ID，沿着读取过程记录它经过了哪个文件、哪个读取进程和哪个批次。下面只考虑有限数据集，每轮目标是把所有样本各读一次，暂时不做过采样或过滤。

## 把一轮训练的输入固定下来

假设有八个文件，每个文件就是一个可独立顺序读取的分片（shard）。每条记录恰好产生一条样本。读取进程可以连着打开几个文件，凑够若干条样本再组成一个批次（batch）。训练循环走完一轮预定的数据迭代，称为一个 epoch。走完迭代能否覆盖全部样本，需要单独核对。

|分片|样本 ID|条数|分片|样本 ID|条数|
|---|---|---:|---|---|---:|
|00|0、1|2|04|9|1|
|01|2、3、4|3|05|10、11|2|
|02|5、6|2|06|12、13、14|3|
|03|7、8|2|07|15、16|2|

训练开始前，把这张表对应的文件信息保存为一份有版本的清单（manifest）。每个分片占一行，至少记录稳定的分片编号、文件位置、不可变的对象版本或内容校验值、记录数。另存一份预期样本 ID 列表，供检查覆盖率使用。若一条记录能切成多个训练片段，还要固定切分规则，并把片段序号计入样本 ID。

所有训练进程读取同一版本、同一顺序的清单。不要让每台机器独自列目录，再按各自看到的文件顺序分工。即使文件集合相同，只要顺序有差异，两个进程也可能领到同一个文件。

## 先定位训练进程，再定位读取进程

本例采用普通数据并行，两个训练进程的 rank 分别为 0 和 1。每个进程启动两个 DataLoader worker，负责在后台读取数据。**worker 编号是局部的**，两个 rank 都有自己的 worker 0。

```mermaid
graph LR
    A[同一份分片清单] --> B[训练进程 0]
    A --> C[训练进程 1]
    B --> D[读取分片 00 和 04]
    B --> E[读取分片 01 和 05]
    C --> F[读取分片 02 和 06]
    C --> G[读取分片 03 和 07]
```

设数据并行副本数为 $R$，每个副本有相同数量的读取进程 $W$。对 rank $r$ 内的 worker $w$，计算唯一编号 $g=rW+w$。在有序清单中从位置 $g$ 开始，每隔 $RW$ 个位置取一个分片。位置从 0 开始。每个位置除以 $RW$ 都只有一个余数，因此每个分片恰好分给一个读取进程。

|rank|worker|唯一编号|按读取顺序得到的样本 ID|条数|
|---:|---:|---:|---|---:|
|0|0|0|0、1、9|3|
|0|1|1|2、3、4、10、11|5|
|1|0|2|5、6、12、13、14|5|
|1|1|3|7、8、15、16|4|

这里按分片分工，worker 只需打开自己负责的文件。如果切分发生在解码之后，让所有 worker 都读完全部文件再跳过大部分记录，就会多做大量读取和解码工作。

在张量并行和流水线并行混用时，先确定哪些进程共同处理同一批样本。用数据副本编号和副本数决定数据归属，直接套全局 rank 可能让协同计算的进程读到不同输入。

## 实验 · 保持总数不变，故意换错一条样本

下面用内存中的元组模拟文件内容，元组的位置对应清单顺序。先检查每个读取进程领到的样本，再把分片 05 中的 11 改成 9。预期 ID 来自单独保存的清单，不能跟着读取结果一起改。

```python
from collections import Counter

shards = ((0, 1), (2, 3, 4), (5, 6), (7, 8),
          (9,), (10, 11), (12, 13, 14), (15, 16))
expected = Counter(range(17))

def assign(files, ranks=2, workers=2):
    streams = {}
    for rank in range(ranks):
        for worker in range(workers):
            start = rank * workers + worker
            owned = files[start::ranks * workers]
            streams[rank, worker] = [x for shard in owned for x in shard]
    return streams

def audit(streams):
    seen = Counter(x for stream in streams.values() for x in stream)
    return seen.total(), dict(seen - expected), dict(expected - seen)

streams = assign(shards)
for owner, ids in streams.items():
    print(owner, ids)
print("original", audit(streams))

changed = list(shards)
changed[5] = (10, 9)
print("changed", audit(assign(changed)))
assert audit(streams) == (17, {}, {})
assert audit(assign(changed)) == (17, {9: 1}, {11: 1})
```

前四行与上表逐行对应。最后两行依次列出总次数、比预期多读的次数、比预期少读的次数。

```text
original (17, {}, {})
changed (17, {9: 1}, {11: 1})
```

`Counter` 相减只保留正差值。样本 9 实际读了两次，减去预期的一次，得到多读一次。这里把各进程的记录汇总后检查，才能发现跨进程重复。大型数据集可以按 ID 分区，再在各分区内比较预期和实际计数，避免把全部记录集中到一台机器。

## 把同一分工放进 IterableDataset

PyTorch 的 `IterableDataset` 由 `__iter__` 生成样本。多进程加载时，每个 worker 都有数据集的副本。如果每个副本都从头遍历全部分片，四个读取进程就会各读 17 条。需要在各自开始迭代时决定它负责哪些分片。

下面的 PyTorch 2.8 片段沿用练习的 `shards`。训练进程在创建数据集时传入自己的 rank 和副本数。在 worker 内通过 `get_worker_info()` 取得局部编号与进程数。若 `num_workers=0`，读取由训练进程自己完成，此时函数返回 `None`，按一个读取者处理。

```py
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

class Stream(IterableDataset):
    def __init__(self, manifest, rank, replicas):
        self.manifest = manifest
        self.rank = rank
        self.replicas = replicas

    def __iter__(self):
        info = get_worker_info()
        worker, width = (info.id, info.num_workers) if info else (0, 1)
        start = self.rank * width + worker
        stride = self.replicas * width
        for shard in self.manifest[start::stride]:
            yield from shard
```

在真实文件上，把 `yield from shard` 换成依次打开所选分片、读取并产出记录的逻辑。若需要按轮打乱文件顺序，应先让所有副本根据相同的种子和轮次生成同一份排列，再分片。若还要复现批次顺序，需同时保存并行规模、worker 数、组批规则、随机变换的种子与顺序设置。常驻 worker 时还要把新的轮次传到各副本。

## 读全了，为什么还有样本没进训练？

在 Linux、PyTorch 2.8.0+cpu 上，依次用两个 rank 的编号创建 `DataLoader(Stream(shards, rank, 2), batch_size=2, num_workers=2, drop_last=False)`。各自迭代到底，记录每个批次的样本 ID。这里只测试数据加载，没有启动梯度同步。

```text
rank 0   [0, 1]   [2, 3]   [9]        [4, 10]    [11]
rank 1   [5, 6]   [7, 8]   [12, 13]   [15, 16]   [14]
```

注意 rank 0 的第三批只有一条，第四批又有两条。对这个可迭代数据集，自动组批发生在各个 worker 内部。worker 0 余下的 9 不会与 worker 1 余下的 11 拼成一批。

改成 `drop_last=True`，两个 rank 分别只剩 3 批和 4 批，样本 9、11、14 没有进入训练。若每批都执行一次同步反向，较长的一方可能在额外的一次集合通信中等待。正式启动前，要同时核对**原始样本覆盖、实际交给训练的样本覆盖、每个 rank 的同步步数**。仅凭文件数相同或 `len(loader)` 的估算无法确认这三件事。

如果数据集能按索引直接取样，PyTorch 还提供了另一种分工方式。[第 94 课](./distributed-sampler.md)继续用 17 条样本，看看采样器怎样让各个 rank 获得等长的索引序列。

## 自测

**基础题** 只用 `worker` 编号从清单中隔一个分片取一个，完全没用 rank。两台训练进程各有两个 worker，一共读多少条？

::: details 查看推导
每个 rank 的两个 worker 分别读取偶数和奇数位置，合起来读完整份清单。两个 rank 共读 34 条，每条各读两次。单独检查任一 rank 都看不出全局重复。
:::

**进阶题** 同一份清单把 `num_workers` 改成 0，仍有两个 rank。按上面的分工，批大小为 2 并丢掉尾批，各 rank 还剩多少批？

::: details 查看解法
现在每个 rank 只有一个读取者。rank 0 读分片 00、02、04、06，共 8 条。rank 1 读 01、03、05、07，共 9 条。两边都保留 4 批，只有 rank 1 的最后一条样本 16 被丢掉。即使文件完全相同，改变读取者数量也会改变尾批边界。
:::

## 代码与延伸阅读

- [第 93 课 Python 练习](https://github.com/adamw199112/AI_infra/blob/main/examples/lessons/93_data_shards.py) · 需要 Python 3.10 或更高版本
- [PyTorch 2.8 · IterableDataset 与多进程分流示例](https://docs.pytorch.org/docs/2.8/data.html#torch.utils.data.IterableDataset)
- [PyTorch 2.8 · get_worker_info 返回哪些信息](https://docs.pytorch.org/docs/2.8/data.html#torch.utils.data.get_worker_info)
- [PyTorch 2.8 源码 · 可迭代数据集怎样组批与处理尾批](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/utils/data/_utils/fetch.py)
- [Python 标准库 · Counter 计数与差集](https://docs.python.org/3/library/collections.html#collections.Counter)
