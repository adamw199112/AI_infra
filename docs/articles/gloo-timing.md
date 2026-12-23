---
view: article
order: 91
title: AllReduce 里等得最久的进程，为什么最早到？
description: 用本机两个 CPU 进程完成 135 轮 Gloo 集合通信。只改变进入前的等待，比较各进程的调用时长、到达差和整轮通信窗口。
section: comm-timing
level: 实战
minutes: 15
---

> 先读 [第 35 课 · 双进程 DDP](./ddp.md)、[第 68 课 · 梯度通信与等待](./overlap-replay.md) 和 [第 90 课 · 读懂 nccl-tests](./nccl-tests.md)

有一轮 4 KiB 的 AllReduce，Rank 0 调用了 5.702 毫秒，Rank 1 却只用了 0.446 毫秒。如果你只看到这两个数字，会先检查哪台机器？

这次两个进程就在**同一台机器**上。我们故意让 Rank 1 在进入通信前多等了 5 毫秒。它晚到，反而在通信函数里停留得更短。要解释这一点，得先把两个计时器放回同一条时间轴。

## 四个时刻还原一次集合通信

AllReduce 要让参与者拿到所有输入的归约结果。假设两个进程都使用同步的 CPU 调用，记它们进入函数的时间为 $a_0,a_1$，从函数返回的时间为 $b_0,b_1$。每个进程独立记下两次时间。把本轮最早进入的时刻定为零点。

```mermaid
graph LR
    A[同一轮同步点] --> B[Rank 0 进入归约]
    A --> C[Rank 1 先等五毫秒]
    C --> D[Rank 1 进入归约]
    B --> E[归约结果可用]
    D --> E
    E --> F[分别记录返回时刻]
```

打开[双进程通信时间线](../labs/arrival.md)，保持 4 KiB、Rank 1 晚进 5 ms、第 1 轮。原始记录按纳秒保存，下面换算成微秒。

|进程|进入 / μs|返回 / μs|调用时长 / μs|
|---|---:|---:|---:|
|Rank 0|0.000|5,701.713|5,701.713|
|Rank 1|5,203.685|5,649.694|446.009|

从这四个时刻可以读出三个量。

- **到达差** $G=\max(a_0,a_1)-\min(a_0,a_1)$。本轮两次进入相隔 5,203.685 μs。
- **最后进入至最后返回的时间** $R=\max(b_0,b_1)-\max(a_0,a_1)$。最后一个进程进入后，经过 498.028 μs，两边都已返回。
- **通信窗口** $T=\max(b_0,b_1)-\min(a_0,a_1)$。这一轮的观察窗口为 5,701.713 μs，恰好有 $T=G+R$。

$R$ 比 Rank 1 的调用时长多了 52.019 μs，因为 Rank 0 更晚返回。它包含协议处理、数据搬运、归约、线程调度和返回路径。通信库还可能在最后一个进程进入之前就开始部分工作。把 $G$ 全部当作空闲时间，或把 $R$ 全部当成网线传输时间，都会误读记录。

## 先在纸上交换迟到的一方

以下是三种条件各自的第一轮。四元组按 Rank 0 进入、Rank 0 返回、Rank 1 进入、Rank 1 返回排列。只需要 Python 标准库就能复算。

```python
def explain(a, b, c, d):
    assert min(b, d) >= max(a, c)
    gap = abs(a - c)
    tail = max(b, d) - max(a, c)
    window = max(b, d) - min(a, c)
    assert window == gap + tail
    return b - a, d - c, gap, tail, window

# Enter and return times in nanoseconds, rank 0 first, then rank 1.
rows = [
    (0, 590314, 88560, 595256),
    (5158275, 5632038, 0, 5626384),
    (0, 5701713, 5203685, 5649694),
]
for row in rows:
    print(*(f"{ns / 1000:.3f}" for ns in explain(*row)))

assert explain(*rows[2]) == (5701713, 446009, 5203685, 498028, 5701713)
```

输出的五列依次为两个进程各自的调用时长、到达差、最后进入至最后返回的时间和通信窗口，单位均为 μs。

```text
590.314 506.696 88.560 506.696 595.256
473.763 5626.384 5158.275 473.763 5632.038
5701.713 446.009 5203.685 498.028 5701.713
```

看第二行，换成 Rank 0 晚进入，Rank 1 的调用时长变为 5,626.384 μs。哪一边看起来更慢，跟着进入顺序一起变化。第一行的窗口则比任一进程的时长都大，因为最早进入和最后返回的是两个不同进程。

## 真的启动两个 CPU 进程

在 Linux 上按[实验说明](https://github.com/adamw199112/AI_infra/blob/main/examples/README.md#第八期集群网络实验)准备 PyTorch CPU 版。从仓库根目录执行[采集脚本](https://github.com/adamw199112/AI_infra/blob/main/examples/network/gloo_trace.py)，输出路径请使用一个新文件。

```bash
OMP_NUM_THREADS=1 torchrun --standalone --nproc-per-node=2 \
  examples/network/gloo_trace.py my-trace.json
python3 examples/network/arrival.py my-trace.json
```

采集程序只接受本机两个进程，Gloo 使用回环接口 `lo`。每个进程只用一个 PyTorch 计算线程。运行时可以沿着这四步检查计时边界。

1. 每次用 FP32 张量，Rank 0 填入 1，Rank 1 填入 2。两者在进入实验前做一次 `barrier`，将准备输入的工作放在窗口外。
2. 只让被选中的一方调用 `sleep(0.005)`。这个等待放在第一次读钟之前。进程被唤醒和真正获得 CPU 之间可能有间隔，两个进程也不会严格同时退出屏障。
3. 用 `time.monotonic_ns()` 包住同步的 `dist.all_reduce`。返回之后检查每个元素都等于 3，再用另一次集合通信收集时间戳。检查和收集不计入本轮调用。
4. 每个大小先预热 5 次。正式采集时轮换三种条件的先后次序，每个条件各 15 轮，总计 $3 \times 3 \times 15=135$ 轮。控制台最后应出现 `PASS 135 timed AllReduces`。

## 看中位数之前，先确定能比较哪两只钟

本次测量使用 Linux、Python 3.12.14 和 PyTorch 2.8.0+cpu。两个进程读取本机同一单调时钟，可以直接比较。下表来自[原始记录](https://github.com/adamw199112/AI_infra/blob/main/docs/.vitepress/theme/gloo-trace.json)，只列出 4 KiB 消息，各列分别取 15 轮中位数。

|条件|到达差 / μs|最后进入至返回 / μs|窗口 / μs|
|---|---:|---:|---:|
|不加延迟|32.413|459.942|595.256|
|Rank 0 先等|5,103.439|488.174|5,632.038|
|Rank 1 先等|5,132.168|536.786|5,652.466|

在这三组样本里，改变进入顺序对到达差的影响很明显。其他测量还会随机器负载和调度变化。三列中位数可能来自不同轮次，[下一课](./arrival-analysis.md)会用反例说明如何汇总。

到了多台主机，每台机器的单调时钟可能有不同的零点。若没有可靠的跨机时间对齐与误差估计，保留每个进程内部测出的时长，按迭代号关联数据。直接相减两个主机的时间戳可能产生毫无意义的到达差。迁移到 CUDA 时还要区分主机提交与设备实际完成。

## 自测

::: details 只记录每个进程的调用时长，能算出完整的窗口吗？
一般不能。两个时长都为 100 μs 的区间，既可以完全重合，也可以相差 30 μs 才开始，窗口分别是 100 和 130 μs。还需要知道两者的相对位置。
:::

::: details 为什么有一轮明明要求 Rank 1 等 5 毫秒，测出的到达差却只有约 4.96 毫秒？
请求等待的时间从该进程调用 sleep 时开始算。若另一方在屏障后也晚获得了 CPU，它的进入时刻会向后移动。到达差比较的是两次实际进入时刻。
:::

::: details 如果把注入延迟移到屏障之前，还能稳定复现相同现象吗？
屏障会让先到者等另一方到齐。额外等待大多转移到了屏障内部，计时区间可能看不见它。要同时追踪迭代总耗时，避免仅把等待从一处移到另一处。
:::

## 代码与延伸阅读

- [第 91 课标准库练习](https://github.com/adamw199112/AI_infra/blob/main/examples/lessons/91_gloo_timing.py)
- [PyTorch 分布式通信与同步语义](https://docs.pytorch.org/docs/stable/distributed.html#torch.distributed.all_reduce)
- [Python 单调时钟](https://docs.python.org/3/library/time.html#time.monotonic_ns) 与 [sleep 的调度限制](https://docs.python.org/3/library/time.html#time.sleep)
