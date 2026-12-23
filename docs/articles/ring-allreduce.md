---
view: article
order: 33
title: 图解 Ring AllReduce 的每一轮通信
description: 用四张卡追踪 Reduce-Scatter 和 All-Gather，推导每卡发送量与轮数。
section: collective
level: 基础
minutes: 11
---

> 先读 [第 12 课 · 多卡并行](./parallelism.md)

四张卡各自算出了梯度，训练希望每一张卡都获得四份梯度的逐元素和。若所有数据都挤向一张卡，它的链路就容易成为瓶颈。怎样让每张卡都承担相近的收发工作？

## 先给每个分片命名

```mermaid
graph LR
    A[按列切分] --> B[环形归约] --> C[分片各归一处] --> D[沿环收集]
```

把每张卡的向量等分成四片 C0 到 C3。为便于手算，每片只用一个数字。所有卡同时向下一张发送，R3 的下一张是 R0。下面是模拟器使用的初值。

|卡号|C0|C1|C2|C3|
|---|---:|---:|---:|---:|
|R0|1|2|3|4|
|R1|11|12|13|14|
|R2|21|22|23|24|
|R3|31|32|33|34|

第一阶段为 Reduce-Scatter。第 0 轮，卡 r 发送第 r 片，同时接收上游发来的另一片并和本地同列相加。下一轮转发刚更新的片。只跟踪 C0，R0 的 1 传给 R1 得 12，再到 R2 得 33，最后到 R3 得 64。其他三列同时完成，各卡恰好掌握一片完整结果。

## 收集阶段只复制

三轮结束后，R0 拥有 C1，R1 拥有 C2，R2 拥有 C3，R3 拥有 C0。进入 All-Gather，每张卡先发送自己手里已经完整的片，随后转发上一轮收到的完整片。此时再相加会重复计数。经过另外三轮，每张卡都得到 [64,68,72,76]。

## 实验 · 用快照避免一轮传过多跳

同时发送意味着本轮读取的都是上一轮的状态。先把所有发送值取出，再更新接收者，否则一个原地循环可能在同一轮内偷偷转发刚收到的数字。

```python
n = 4
rows = [[10*r+c+1 for c in range(n)] for r in range(n)]
reference = [sum(col) for col in zip(*rows)]
for phase in range(2):
    for step in range(n-1):
        send = [(r+phase-step)%n for r in range(n)]
        wire = [rows[r][c] for r,c in enumerate(send)]
        for r,c in enumerate(send):
            dest = rows[(r+1)%n]
            dest[c] = dest[c]+wire[r] if phase==0 else wire[r]
        print(phase,step,rows[3])
assert all(row==reference for row in rows)
assert reference==[64,68,72,76]
```

把 n 改为 3 或 5 时，先移除最后针对四卡的固定答案断言，保留逐列直接求和作为参考。打开模拟器切换为最大值归约，第一阶段把加法改为取较大值，第二阶段仍然复制。

## 从分片推出字节数

设每卡原张量大小为 S，共 p 张卡。每轮每卡发 $S/p$，每阶段有 $p-1$ 轮。每卡总发送量和总接收量分别都是

$$
V_{\rm send}=2\frac{p-1}{p}S
$$

四张卡、每卡 1 GiB 梯度，每卡发 1.5 GiB，也收 1.5 GiB。若链路可同时双向工作，不能简单把两项相加再除以单向带宽。单环理想时间可粗估为 $2(p-1)\alpha+V_{\rm send}/B$，其中每轮启动延迟为 $\alpha$，B 是有效单向带宽。

## 为什么小消息常有不同算法

增加卡数后，每卡字节量趋近两倍张量大小，但轮数近似线性增长。小消息更容易受到启动延迟影响。真实 NCCL 会综合消息尺寸、拓扑、协议和通道选择算法。训练框架要的是平均梯度时，还需要按对应的归约语义处理除数。

[打开Ring AllReduce 模拟器，逐项对照结果 →](../labs/ring.md)

## 自测

**基础题** 8 张卡，每卡原张量 800 MiB，每个阶段每卡发送多少？

::: details 查看推导
每片 100 MiB，每阶段发 7 次，即 700 MiB。两个阶段共发 1,400 MiB。
:::

**进阶题** 如果下一步只有负责对应分片的卡需要完整梯度，能否推迟 All-Gather？

::: details 查看解法
可以先停在 Reduce-Scatter，让各卡更新所持分片。若之后需要完整参数，可再收集更新后的参数。必须明确下个算子究竟消费梯度还是参数。
:::

## 代码与延伸阅读

- [本课的 Python 练习](https://github.com/adamw199112/AI_infra/blob/main/examples/lessons/33_ring_allreduce.py) · 只需 Python 3.10 或更高版本
- [NCCL 集合通信语义](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html)
- [NCCL Tests 带宽说明](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md)
