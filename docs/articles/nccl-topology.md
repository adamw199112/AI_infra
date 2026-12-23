---
view: article
order: 89
title: 同样八块 GPU，为什么一条环的跨机流量能差四倍？
description: 在两台主机上数清 Ring AllReduce 的跨机边，估算每台机器的出口时间下界，再从 NCCL 日志分辨环、传输路径和实际算法选择。
section: nccl
level: 进阶
minutes: 15
---

> 先读 [第 33 课 · 图解 Ring AllReduce 的每一轮通信](./ring-allreduce.md) 和 [第 88 课 · GPUDirect RDMA](./gpudirect.md)

八个参加 AllReduce 的进程各自拿着 64 MiB 数据。只调整一条通信环上各个 rank 的顺序，每张卡发出的字节数保持不变，每台主机发向另一台主机的字节数却可能增加到四倍。差别出在哪儿？

## 先把 rank 放回机器上

rank 是参与者在通信组中的编号。这里为每块 GPU 分配一个 rank，主机 A 上是 0 到 3，主机 B 上是 4 到 7。先假设只有一条有向环，按编号连续连接。图里两个方框各压缩了三条机内边。

```mermaid
graph LR
    A[主机 A 内依次经过 0 到 3] -->|3 发给 4| B[主机 B 内依次经过 4 到 7]
    B -->|7 发给 0| A
```

每份数据分成 8 片，每片 8 MiB。Reduce-Scatter 做 7 轮，All-Gather 再做 7 轮。每轮每个 rank 给下游发一片，接收上游的一片。**每条有向边**在一次完整 AllReduce 中累计承载 `2 × 7 × 8 = 112 MiB` 有效载荷。

环上共有八条边，合计发送 `8 × 112 = 896 MiB`，这个数字包含机内传输。要算网络出口，只把起点在本机、终点在另一台机器上的边留下。连续排列时，只有 `3 → 4` 从 A 发往 B。闭环的 `7 → 0` 则从 B 发往 A。

## 用出口速率算下界

到 [跨机归约环实验](../labs/rails.md) 选择每个 rank 64 MiB、每台主机单向出口 200 Gbit/s。先改环的排列，再改出口速率。表里的顺序都要从最后一个 rank 连回第一个。

|排列|环上的顺序|跨机有向边共计|A 发往 B|B 发往 A|出口时间下界|
|---|---|---:|---:|---:|---:|
|连续|`0 1 2 3 4 5 6 7`|2|112 MiB|112 MiB|4.698 ms|
|成对|`0 1 4 5 2 3 6 7`|4|224 MiB|224 MiB|9.395 ms|
|交错|`0 4 1 5 2 6 3 7`|8|448 MiB|448 MiB|18.790 ms|

成对排列中，A 的两条出边分别是 `1 → 4` 和 `3 → 6`。它们共享全机的 200 Gbit/s 出口。两台机器能全双工收发，取各自发送时间中的较大值。对 A，先将 MiB 换成字节再换成比特。

$$
t_A \ge \frac{224 \times 2^{20} \times 8}{200 \times 10^9}\ \mathrm{s}
\approx 9.395\ \mathrm{ms}
$$

两个方向若同时工作，就不能再把 B 的发送时间加到这个下界里。换成两块网卡时，也要先看哪条流能走哪块卡。若流量都挤在同一个端口上，直接用两块卡的标称速率之和会过于乐观。

## 实验 · 按出发主机累计字节

下面逐条列出跨机边，分别计算两台主机的出口负载。`order[1:] + order[:1]` 让最后一个 rank 也有下游。改动排列时，先检查每个 rank 都恰好出现一次。

```python
orders = {
    "连续": [0, 1, 2, 3, 4, 5, 6, 7],
    "成对": [0, 1, 4, 5, 2, 3, 6, 7],
    "交错": [0, 4, 1, 5, 2, 6, 3, 7],
}

def ring(order, gbps):
    assert sorted(order) == list(range(8))
    n = len(order)
    edge_mib = 2 * (n - 1) * 64 // n
    sent = [0, 0]
    cross = []
    for src, dst in zip(order, order[1:] + order[:1]):
        if src // 4 != dst // 4:
            sent[src // 4] += edge_mib
            cross.append((src, dst))
    ms = max(sent) * 2**20 * 8 / (gbps * 10**9) * 1000
    return cross, sent, ms

for name, order in orders.items():
    cross, sent, ms = ring(order, 200)
    assert sent[0] == sent[1] == 112 * len(cross) // 2
    print(name, cross, sent, f"{ms:.3f} ms")
    assert ring(order, 100)[2] == 2 * ms
    assert ring(order, 400)[2] == ms / 2
```

这个模型只给出指定环、均匀分片和共享出口条件下的**注入时间下界**。它忽略协议开销、启动延迟、机内链路、交换机争用和轮次依赖。四倍出口负载无法直接推导出训练慢四倍。

## NCCL 在哪里做了更多选择

真实训练先确定 rank 到设备的映射，NCCL 再结合拓扑和可用资源组织通信。区分下面四个问题，才知道该查哪一段日志。

|要回答的问题|例子|需要查明的内容|
|---|---|---|
|数据按什么算法归约|Ring、Tree|环上分片转发，或沿树归约和分发。适用性受消息大小、拓扑和硬件影响|
|有哪些并行通道|channel 0、channel 1|不同通道可以使用不同环序，并分担同一次操作的数据|
|每段连接怎么传|P2P、SHM、NET|机内可能走 GPU 对等访问或共享内存，跨机通常经网络传输层，再检查具体网络后端|
|分片如何在连接上推进|Simple、LL、LL128|协议影响数据组织、同步和开销，要结合本次操作的选择判断|

把进程编号按主机排好，只改变了映射的一部分。实际环的相邻关系由 NCCL 构造。即使画出了四条环，也不能拿单环的 112 MiB 对每条环各算一次。若四条环恰好均分消息，每条环每条边分到的载荷只有 28 MiB。

## 读日志时，先问它能证明什么

以下是一个排查配置。若在真实集群使用，应让每个进程都收到这些环境变量，准备每台主机都可写的日志目录，单独进行一次短测试。`%h` 和 `%p` 分别展开为主机名和进程号，便于区分进程。正式计时前移除调试配置。

```bash
export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=INIT,GRAPH,NET,TUNING
export NCCL_DEBUG_FILE=/tmp/nccl.%h.%p.log
```

下面三行是按 **NCCL v2.27.3-1 源码格式构造的示意片段**，省去了进程前缀，可能来自不同 rank。它们对应三个层次的证据。

```text
Ring 00 : 2 -> 3 -> 4
Channel 00/0 : 3[3] -> 4[0] [send] via NET/IB/0/GDRDMA
AllReduce: 67108864 Bytes -> Algo RING proto SIMPLE channel{Lo..Hi}={0..3}
```

1. 第一行给出通道 0 上 rank 3 的上游和下游。把同一通信组、同一通道、所有 rank 的记录拼起来，核对每个下游的上游是否一致，才能重建整条环。树和环的拓扑记录可以同时出现。
2. 第二行表示为这条发送连接选择了网络后端和 GDR 路径。方括号内是本节点设备编号。`NET/IB` 可能对应 InfiniBand 或 RoCE，要继续查端口的链路层。建立连接的日志没有记录这次归约在网线上实际发送了多少字节。
3. 第三行来自这个版本一条常规调度路径上 rank 0 的 `TUNING` 记录，给出此次操作的大小、算法、协议和通道范围。要与测试的大小、通信组、时序对齐。仅看到初始化时的 `Ring 00`，无法断定随后每次调用都使用了环。

若怀疑一块网卡过载，可以固定消息大小和 rank 映射，比较同一时间段内各端口发送计数器的增量，再与通道连接记录对照。还要排除其他作业流量，核实计数器单位。跨版本、插件和特殊执行路径的日志字段会变化，缺少某条日志时应保留不确定性。

[下一课用 nccl-tests 对照通信时间和带宽](./nccl-tests.md)，看看其中哪些数字能与本课的 112 MiB 联系起来。

## 自测

**基础题** 连续排列时，若两台机器的出口分别为 100 和 400 Gbit/s，出口时间下界是多少？

::: details 查看推导
两台各发 112 MiB。A 至少需要约 9.395 ms，B 至少需要约 2.349 ms。取较大者 9.395 ms，这是仅按发送口得到的下界。
:::

**进阶题** 两个通道均分 64 MiB。第一条环连续排列，第二条环交错排列。每台机器的单向发送量是多少？

::: details 查看解法
每条环每条边累计传 56 MiB。连续环每台有一条出边，交错环每台有四条出边，共 `(1 + 4) × 56 = 280 MiB`。如果通道分片不均匀，要逐条按实际分到的消息大小重新计算。
:::

## 代码与延伸阅读

- [本课的 Python 练习](https://github.com/adamw199112/AI_infra/blob/main/examples/lessons/89_nccl_topology.py) · 只需 Python 3.10 或更高版本
- [NCCL 集合通信语义](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html) 和 [调试、算法及协议环境变量](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)
- NCCL v2.27.3-1 源码中的 [环形邻居](https://github.com/NVIDIA/nccl/blob/v2.27.3-1/src/init.cc#L1051)、[网络发送连接](https://github.com/NVIDIA/nccl/blob/v2.27.3-1/src/transport/net.cc#L217-L224) 和 [任务的调优日志](https://github.com/NVIDIA/nccl/blob/v2.27.3-1/src/enqueue.cc#L747-L750)
