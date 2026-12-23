---
view: article
order: 76
title: 双进程断点续训，怎样证明恢复结果一致？
description: 用两个全新的 CPU 进程续训，验证检查点选择、样本重放、参数和动量。故意漏掉随机数或优化器状态，检查验收程序能否发现差异。
section: checkpoint
level: 实战
minutes: 16
---

> 先读 [第 35 课 · 双进程 DDP](./ddp.md) 和 [第 75 课 · 训练状态与检查点](./checkpoint-state.md)

有两个程序都能在中断后得到完全相同的最终模型。一个读入了第 8 步的检查点，另一个因为找不到文件，悄悄从头算完了全部 12 步。只比较最终权重，能发现第二个程序多做了多少工作吗？

本课把验收拆成两部分。先核对恢复位置，再核对重新训练出来的状态。所有数据来自本机合成样本，不需要下载模型或访问训练集群。

## 把中断发生的时刻钉在时间线上

两个进程各处理每步 4 条样本，编号从 0 开始。每 4 步计划保存一次，第 10 步完成后停止。第 8 步两份文件都已写完，但模拟提交标记迟迟没有发布。最近一次完整提交停留在第 4 步。

```mermaid
graph LR
    A[从相同种子开始] --> B[连续训练至第十二步]
    A --> C[训练至第十步后停止]
    C --> D[新进程恢复第四步]
    D --> E[重放第五至第十步]
    E --> F[完成最后两步]
    B --> G[核对状态]
    F --> G
```

|第几步|样本编号|重启时怎样处理|
|---|---|---|
|1–4|0–31|状态已保留，直接加载|
|5–10|32–79|中断前算过，需要重放 48 条|
|11–12|80–95|第一次计算|

全局样本编号连续。在第 5 步，进程 0 读 32–35，进程 1 读 36–39。重放不会给最终模型多加六次更新，因为训练状态也退回了第 4 步。若只退回数据游标，模型却保留第 10 步参数，结果就会改变。

## 在浏览器和 Python 里各做一次选择

在[断点恢复实验](../labs/recovery.md)中保持默认参数。先找出第 5 步的样本，再把最近检查点改成「已提交」。观察哪些蓝色的重放格变成了绿色的保留格。

下面的标准库练习逐条检查记录。每条记录包括已完成步数、是否提交、具有状态文件的进程集合。最后一个断言还覆盖第一次保存之前就中断的情况。

```python
def restart(records, finished=10):
    usable = [n for n, committed, ranks in records
              if n <= finished and committed and ranks == {0, 1}]
    saved = max(usable, default=0)
    batches = [list(range(step*8, step*8+8)) for step in range(saved, 12)]
    assert list(range(8*saved)) + sum(batches, []) == list(range(96))
    return saved, finished - saved, batches[0]

prior = [(4, True, {0, 1})]
for latest in [(8, False, {0, 1}), (8, True, {0, 1}), (8, False, {0})]:
    print(*restart(prior + [latest]))
assert restart(prior + [(8, True, {0})])[:2] == (4, 6)
assert restart([], finished=2)[:2] == (0, 2)
```

如果只需核对网页导出的 CSV，可以下载[双进程实验程序](https://github.com/adamw199112/AI_infra/blob/main/examples/training/restart.py)，在仓库根目录执行以下命令。`--csv` 模式只按计划生成 12 行样本范围，不启动 PyTorch。

```bash
python3 examples/training/restart.py --interval 4 --failure 10 --state pending --csv > plan.csv
```

## 让原来的进程真正退出

完整实验使用 PyTorch 的 CPU 版和 Gloo。先按[运行说明](https://github.com/adamw199112/AI_infra/blob/main/examples/README.md)准备环境。脚本已经用 `spawn` 启动子进程，直接运行即可。

```bash
python examples/training/restart.py
python examples/training/restart.py --state complete
python examples/training/restart.py --state missing
python examples/training/restart.py --failure 2
```

1. 第一个进程组先跑一份连续训练的参考结果。然后按相同种子重新创建两层小网络，跑到中断点。每个进程使用自己的 Dropout 随机流。
2. 按指定场景写入临时目录。默认保留第 8 步两份文件但不发布清单，`missing` 还会故意漏写进程 1 的文件。两个子进程正常结束。这里模拟不完整的保存状态，未强制杀死系统进程。
3. 第二个进程组重新构造模型、带动量的 SGD 和 StepLR。从新到旧扫描检查点，核对两个进程选中的步号，再用保存间隔和故障条件独立计算预期步号。从头重算也能得到相同权重，这道检查专门防止错误回退。
4. 运行到第 12 步。每个进程用 `torch.testing.assert_close` 把绝对误差和相对误差都设为 0，比较模型、优化器、调度器、随机数状态和数据游标。两个进程都通过后才输出成功信息。

## 复查本机运行结果

以下为 Python 3.12、PyTorch 2.8.0+cpu、双进程 Gloo、每进程单线程下的运行记录。默认设置最后两行如下。

```text
resume=4 next_step=5 replay=6 next_sample=32 final=12
PASS ranks=2 model optimizer scheduler rng cursor
```

|中断场景|恢复到|下一步|下一样本|重放步数|最终状态|
|---|---:|---:|---:|---:|---|
|文件齐全，未提交|4|5|32|6|一致|
|完整提交|8|9|64|2|一致|
|缺少进程 1 的文件|4|5|32|6|一致|
|第 2 步后中断|0|1|0|2|一致|

第 8 步能完整提交时，少重放 4 步，折合 32 条样本。要判断生产中是否值得更频繁地保存，还要记录一次保存占用的时间、带宽、故障频率和恢复读取成本。

## 故意漏掉一项，检查程序能否报警

在默认场景中分别复制脚本做两次对照，每次只在 `restore` 中去掉一条加载语句。下表记录第一个触发断言的张量 `model["0.bias"]` 的最大绝对差，数值仅对本次运行有效。

|改动|该张量不一致的元素|最大绝对差（约）|
|---|---:|---:|
|不恢复 `torch.set_rng_state`|8 / 8|0.017803|
|不执行 `opt.load_state_dict`|8 / 8|0.053184|

第一种改动让 Dropout 从新建模型时的随机流位置重新开始。第二种同时丢掉了 SGD 动量和优化器参数组里已衰减的学习率，不能把差异全归到动量上。第 75 课的分数实验单独隔离了动量。

## 换到真实集群需要再验证什么

本实验固定进程数、设备和输入顺序，临时目录在进程退出后清理。若换成多机，重启后的进程首先要能访问同一份持久化检查点。弹性启动可能改变成员和 Rank 编号，应校验并行拓扑与分片布局。流式数据还要协调采样器、预取队列和外部消费位置。

跨硬件或软件版本时，算子实现、归约顺序和随机算法都可能改变。先核对样本、训练步、学习率与状态结构，再根据任务设置数值容差和多步损失对照。一次 CPU 实验中的严格相等不能保证跨环境逐位复现。

## 自测

**基础题** 把保存间隔设成 3 步，第 10 步结束后中断，第 9 步尚未发布清单。恢复后先读哪条样本？

::: details 查看推导
最近可用的是第 6 步。第 7 步从样本 48 开始。第 7–10 步需要重放，共 32 条数据。
:::

**进阶题** 两个进程的最终参数完全一致，但都偏离连续训练的结果。能证明梯度同步出错了吗？

::: details 查看推导
不能。两个进程可能同步使用了错误的学习率、数据位置或随机数状态。先比较恢复时的优化器、调度器和样本编号，再按进程核对第一次前向的随机状态、梯度和第一步更新。
:::

## 代码与延伸阅读

- [第 76 课 Python 练习](https://github.com/adamw199112/AI_infra/blob/main/examples/lessons/76_restart_verification.py)
- [完整双进程实验](https://github.com/adamw199112/AI_infra/blob/main/examples/training/restart.py)
- [PyTorch 可复现性说明](https://docs.pytorch.org/docs/stable/notes/randomness.html)
- [torchrun 弹性重启与成员变化](https://docs.pytorch.org/docs/stable/elastic/run.html)
