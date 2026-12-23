---
view: article
order: 47
title: 专家并行怎样把结果送回原来的 Token？
description: 在两张卡上模拟变长 All-to-All，按专家重排输入，再按原位置加权合并，核算一次前向的跨卡通信量。
section: moe
level: 挑战
minutes: 15
---

> 先读 [第 46 课 · 专家总容量够用，为什么还会丢掉部分分支？](./expert-capacity.md) 和 [第 34 课 · NCCL、NVLink、PCIe 与 RDMA 怎么配合？](./gpu-interconnect.md)

Token 1 起初在卡 0，它选中的专家 0 在本卡，专家 2 在卡 1。两边各自算完，怎样让这两个结果相遇，又不和其他位置的结果混到一起？

## 给每个分支保留回程信息

专家并行（Expert Parallelism，EP）把不同专家放在不同设备上。本例每张卡存放两个完整专家，卡 0 存专家 0、1，卡 1 存专家 2、3。卡 0 持有 Token 0 到 3，卡 1 持有 Token 4 到 7。沿用第 45 课的 Top-2 选择，这次保留全部分支。

```mermaid
graph LR
    A[源卡按目的地打包] --> B[分发输入] --> C[按专家计算] --> D[送回源卡] --> E[按原位置合并]
```

分发（Dispatch）时，源卡先根据专家编号找到目标卡，再把发往同一张卡的输入放在一起。每个分支都有一个原位置和一个分支序号。比如 Token 1 的第 0 个分支给专家 0，第 1 个分支给专家 2。前者权重是 0.75，后者是 0.25。只记位置而丢掉分支序号，就可能把这两个权重用反。

## 画出两张卡之间的分发矩阵

把每个源卡发往各目标卡的分支数写成一行。卡 0 上的四个 Token 分别选择 [0,1]、[0,2]、[0,1]、[0,3]。其中只有 Token 1 和 3 各有一个远程分支。卡 1 上的四个 Token 选择 [0,2]、[0,3]、[2,3]、[1,3]，共三个分支发往卡 0。

|分发方向|目标卡 0|目标卡 1|源卡合计|
|---|---:|---:|---:|
|源卡 0|6|2|8|
|源卡 1|3|5|8|
|接收合计|9|7|16|

对角线上的 11 份输入留在本地。All-to-All 让每张卡把不同的一段输入送给各个目的地，并分别接收其他卡发来的部分。采用变长分段时，卡 0 发送分段长度为 [6,2]，接收分段长度为 [6,3]。卡 1 发送 [3,5]，接收 [2,5]。接收方要预先知道分段大小才能准备缓冲区，实际系统可能先交换计数。

## 收到数据后还要重排一次

卡 0 收到的 9 份输入中，6 份给专家 0，3 份给专家 1。它们最初按源卡排列。把同一专家的输入聚在一起，可以一次执行多行矩阵乘。计算结束后，要恢复发送给各源卡的顺序，再做一次反向交换。回程的发送矩阵正好是分发矩阵的转置。

当结果都回到源卡，合并（Combine）按原 Token 和分支序号取出对应权重，逐位置累加。工程实现可以保存重排前后的索引映射，利用约定好的回程顺序找到位置。下面为方便检查，直接给每一行带上位置和分支序号。

## 实验 · 打乱返回顺序后再合并

用嵌套列表模拟两次 All-to-All。`send[src][dst]` 表示从源卡发往目标卡的一段行，`back[dst][src]` 表示算好后返回的行。专家仍使用第 45 课的标量函数。整个实验只验证数据流，不测网络速度。

```python
routes = [[0, 1], [0, 2], [0, 1], [0, 3],
          [0, 2], [0, 3], [2, 3], [1, 3]]
weights = [0.75, 0.25]
cards = range(2)
send = [[[] for dst in cards] for src in cards]
back = [[[] for src in cards] for dst in cards]

for t, pair in enumerate(routes):
    src, pos = divmod(t, 4)
    for k, e in enumerate(pair):
        send[src][e // 2].append((e, pos, k, t + 1))

matrix = [[len(part) for part in row] for row in send]
assert matrix == [[6, 2], [3, 5]]
for dst in cards:
    inbox = [(e, src, pos, k, x) for src in cards
             for e, pos, k, x in send[src][dst]]
    for e, src, pos, k, x in sorted(inbox):
        assert e // 2 == dst
        back[dst][src].append((pos, k, (e + 1) * x))

out = [0.0] * len(routes)
seen = set()
for src in cards:
    for dst in cards:
        for pos, k, value in reversed(back[dst][src]):
            t = 4 * src + pos
            assert (t, k) not in seen
            seen.add((t, k))
            out[t] += weights[k] * value

reference = [sum(w * (e + 1) * (t + 1) for w, e in zip(weights, pair))
             for t, pair in enumerate(routes)]
assert len(seen) == 16 and out == reference
remote = matrix[0][1] + matrix[1][0]
print(out)
print("round trip KiB", 2 * remote * 4096 * 2 // 1024)
```

程序特意把每个回程分段倒序读取。Token 1 仍然得到 $0.75\times2+0.25\times6=3$，Token 7 得到 $0.75\times16+0.25\times32=20$。试着去掉 `4 * src`，两张卡上的局部位置 0 就会写到同一个输出位置。检查分支是否重复的断言会发现冲突。

本例的整数和四分之一倍数可以用二进制浮点数精确表示。换成真实网络时，除了逐项核对索引，还要按数值精度选择比较容差。

## 从矩阵算出跨卡字节数

现在把标量换回宽度 4096 的隐藏向量。假设每个元素占 2 字节，输入和输出都是 BF16，每个远程分支分别发送和返回一份完整向量，暂不合并发往同一目的地的多份副本。

每份向量为 $4096\times2=8192$ 字节，即 8 KiB。分发时卡 0 发送 16 KiB，卡 1 发送 24 KiB。回程时两卡发送量互换。全组每条消息按发送端计一次，单层一次前向的总跨卡有效载荷为

$$
2\times(2+3)\times4096\times2=81\,920\ \text{字节}=80\ \text{KiB}
$$

这个数没有计入路由索引、计数交换、填充、协议头和本地重排流量。若把接收端的计数再加一次，就会重复统计同一条消息。若系统在目标卡复用同一 Token 的输入或先局部加权汇总，需按实际传输的向量数重新估算。

## 选择优化方向

两张源卡各发出 8 个分支，但目标卡分别计算 9 和 7 个。即使网络足够快，先做完的设备也可能等待另一张卡。排查时同时看源卡到目标卡的分发矩阵、每位专家收到的行数、分发和回传耗时、专家计算时间。只知道总字节数，无法区分互连拥塞和计算负载偏斜。

在实验里选择「保留全部副本」，对比「均衡 · 混合分发」和「均衡 · 全部本地」。两种输入中每个专家都收到 4 份，前者有 6 份跨卡，往返 96 KiB，后者的跨卡流量为零。这两组输入改变了路由选择，只用于分离负载和通信的影响。

[打开路由实验，追踪分支从源卡到专家的路径 →](../labs/routing.md)

## 自测

**基础题** 只统计卡 0 的跨卡发送量，一次前向合计是多少？

::: details 查看推导
分发发出两份，回程替卡 1 的三个远程分支发回结果。共五份向量，合计 40 KiB。卡 0 收到的消息另有 40 KiB。
:::

**进阶题** 将专家 1 和 2 的放置位置互换，其他规则不变。是否能同时降低最忙卡的分支数和跨卡流量？

::: details 查看解法
两位专家各有 3 个分支，交换后两卡仍分别处理 9 和 7 个分支。源卡 0 发给专家 1、3 的远程分支共 3 个，源卡 1 发给专家 0、2 的远程分支共 4 个。按本课逐分支传输的规则，往返流量升到 112 KiB。评估放置方案时还要考虑各分支来自哪张卡。
:::

## 代码与延伸阅读

- [本课的 Python 练习](https://github.com/adamw199112/AI_infra/blob/main/examples/lessons/47_expert_parallel.py) · 只需 Python 3.10 或更高版本
- [GShard 的条件计算与专家分片](https://arxiv.org/abs/2006.16668)
- [PyTorch 2.8 的 all_to_all_single 分段参数](https://docs.pytorch.org/docs/2.8/distributed.html#torch.distributed.all_to_all_single)
