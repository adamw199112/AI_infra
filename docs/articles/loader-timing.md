---
view: article
order: 99
title: 数据多读了 20 毫秒，训练为什么只等了 2 毫秒？
description: 从本机 DataLoader 的 432 个计时批次还原主进程取数与消费过程。分开预热、等待和实际准备，解释预取能隐藏哪些耗时。
section: input-analysis
level: 实战
minutes: 16
---

> 先读 [第 95 课 · DataLoader 的任务分配](./loader-workers.md)、[第 96 课 · 预取队列](./async-prefetch.md) 和 [第 98 课 · 共享存储](./shared-storage.md)

打开 [DataLoader 吞吐回放](../labs/loader-trace.md)，保留第 1 次实验和第 21 批。用两个 worker，预取系数为 1 时，主进程取这一批用了 **17.140 ms**。把预取系数改成 4，只用了 **2.297 ms**。

我们故意在这一批的读取代码中多等了 20 ms。两次都执行了这段代码，为什么两次的读数都不到 20 ms？

## 给准备和等待各放一只钟

假设训练进程在 100 ms 时才需要下一批。worker 在 82 ms 已经开始工作，用 20 ms 备好，交付可以忽略。训练进程只经历了从 100 到 102 的 2 ms。如果前一批计算再多用 3 ms，新批次就会提前就绪。

```mermaid
graph TD
    A[派发下一批] --> B[worker 读取与准备]
    A --> C[主进程消费当前批]
    B --> D[结果可交付]
    C --> E[请求下一批]
    D --> F[主进程收到数据]
    E --> F
    F --> G[消费下一批]
```

用 $r$ 表示结果可交付时刻，$q$ 表示请求时刻，忽略交付开销时，取数等待约为 $\max(0,r-q)$。真实的 `next(it)` 还包含队列操作、接收和主进程调度等时间。拿到一个很小的数，能说明这一步很快拿到了数据，无法反推出 worker 做了多少工作。

还有个容易忽略的情况。默认按序交付时，后面的批可能已经做好，主进程仍在等前面一批。只看存储端的读请求总量，分不清是哪一批阻塞了交付。

## 设计一个能复现的慢批

本次用 Linux、Python 3.12.14 和 PyTorch 2.8.0+cpu。真实调用 DataLoader，用休眠模拟固定的处理开销。实验不运行模型，也不尝试测磁盘峰值。

|固定项|设置|这样做的原因|
|---|---|---|
|输入|临时文件共 160 条记录，每条 4 KiB，开头存一个整数 ID|每个进程独立打开文件，能逐条核对顺序|
|取样|不打乱，每批 4 条，每个样本读取后等 2 ms|固定各配置的工作量|
|慢批|计时段第 9、21、33 批的首条样本额外等 20 ms|事先知道哪几批被干预|
|消费|转成编号列表并收集，再等 6 ms|给后台准备留出重叠窗口|
|计时|预热 4 批，随后测 36 批|把迭代器启动和前几批单列|

比较主进程同步读取、1 个 worker 配预取系数 2、2 个 worker 配系数 1 和 4。每种配置独立运行 3 次，每轮轮换第一组。合计 $4\times3\times36=432$ 个计时批次。每次结束都核对所有 ID 恰好是 0 到 159，次序相同。

为什么选择这些组合？比较后两组时只改变预取系数。中间两组在自动组批时都有约两个批次的预取任务额度，却有不同的并行度。相同的任务额度未必有相同的准备速度。

## 计时的边界放在哪里

[采集程序](https://github.com/adamw199112/AI_infra/blob/main/examples/data/measure.py)使用 `time.perf_counter_ns()`。先构造 DataLoader，再开始计预热时间，建立迭代器并消费 4 批。随后的 36 批首尾相接。

|记录|从哪里开始|在哪里结束|
|---|---|---|
|`wait_ns`|上一批消费结束，首批从预热结束算|本批的 `next(it)` 返回|
|`consumer_ns`|本批返回|收集 ID 和模拟消费完成|
|`total_ns`|上一批消费结束|本批消费完成|

这样求和能还原计时窗口。每批保存结果和 Python 循环切换的小开销会被计入下一批的等待区间。最后一次记录保存、迭代器耗尽与进程退出在窗口之外。后台可能已在预热阶段准备计时批次，这也是短实验不能直接当作长期稳定吞吐的原因。

打开 [原始记录](https://github.com/adamw199112/AI_infra/blob/main/docs/.vitepress/theme/loader-trace.json)，每个 `rows` 元素依次保存首个样本 ID、等待纳秒数、消费纳秒数。由于已经消费 16 条预热样本，第 21 批的第一个 ID 是 $16+(21-1)\times4=96$。

## 实验 · 一次慢批会影响附近的哪些批次

下面截取两个 worker、预取系数 1、第 1 次实验的第 19 到 23 批。先猜猜 20 ms 的额外延迟会不会恰好在某一行完整出现，再运行程序。

```python
# Measured steps 19 to 23, trial 1, workers 2, prefetch_factor 1.
rows = [
    (88, 775796, 6092785),
    (92, 991414, 6092841),
    (96, 17140110, 6098771),
    (100, 250687, 6089874),
    (104, 13021029, 6164654),
]
assert [r[0] for r in rows] == list(range(88, 108, 4))
wait = sum(w for _, w, _ in rows)
elapsed = wait + sum(c for _, _, c in rows)
peak = max(range(len(rows)), key=lambda i: rows[i][1])
print("peak step", 19 + peak, "first id", rows[peak][0])
print(f"wait {wait / 1e6:.3f} ms, elapsed {elapsed / 1e6:.3f} ms")
print(f"wait share {100 * wait / elapsed:.2f}%")
assert rows[peak][0] == 96 and 0 < wait < elapsed
```

```text
peak step 21 first id 96
wait 32.179 ms, elapsed 62.718 ms
wait share 51.31%
```

第 21 批等待了 17.140 ms，第 22 批只等了 0.251 ms，第 23 批又等了 13.021 ms。慢批可能拖累同一个 worker 的后续任务，主机调度也可能引入停顿。这份记录只测主进程。要确认第 23 批为什么慢，下一轮应同时记下各 worker 的批号、开始和完成时刻，按批号关联。

试着切换到两个 worker、预取系数 4、第 2 次实验，点「定位本组峰值」。峰值在第 8 批，甚至早于第一处人为延迟。**预先写下干预位置，可以防止把每个尖峰都归给同一种原因。**

## 从回放到自己采样

只想核对图表时，从仓库根目录执行以下命令。第一条列出四个配置，第二条导出默认选中组的 36 批原始时间。

```bash
python3 examples/data/analyze.py --trial 1
python3 examples/data/analyze.py --trial 1 --workers 2 --prefetch 1 --csv > trial1.csv
```

要重新采集，先按[实验说明](https://github.com/adamw199112/AI_infra/blob/main/examples/README.md#第九期数据管线实验)安装 CPU 版 PyTorch，再运行以下命令。给输出文件取一个新名字。不同机器的休眠精度、进程启动和 CPU 负载会改变读数。

```bash
OMP_NUM_THREADS=1 python examples/data/measure.py my-loader.json
python examples/data/analyze.py my-loader.json --trial 1
```

把这套办法移到 GPU 训练时，要再补一条设备时间线。主机线程等待下一批时，上一批 CUDA 内核可能还在运行。可用 PyTorch Profiler 对齐主机和设备活动，在完整测量窗口的边界等待设备完成。每步强制同步会改变待观察的重叠关系。

## 自测

::: details 4 批预热为什么还要检查样本编号？
预热批也消耗输入。若验证时忽略它们，第一条计时记录从 16 开始很容易被误判成漏样本。更糟的是，重复消费预热数据也可能躲过检查。
:::

::: details 单把等待占比降下来就意味着吞吐更高吗？
消费时间翻倍也会把等待占比压低，还可能给 worker 更多时间准备。先固定消费负载和有效工作量，再比较完成同一组样本的总时间。
:::

::: details 怎样判断慢批来自数据本身还是它所在的位置？
保持编号顺序和其他参数不变，把人为延迟移动到另一批并做无延迟对照。若要排查真实数据，还可以更换样本排列，观察异常跟着 ID 走，还是留在某个 worker 或固定步号。
:::

## 代码与延伸阅读

- [第 99 课标准库练习](https://github.com/adamw199112/AI_infra/blob/main/examples/lessons/99_loader_timing.py) 与 [下一课 · 有效吞吐](./input-throughput.md)
- [PyTorch 数据加载与多进程](https://docs.pytorch.org/docs/stable/data.html)
- [Python 高分辨率计时器](https://docs.python.org/3/library/time.html#time.perf_counter_ns)
- [PyTorch Profiler](https://docs.pytorch.org/docs/stable/profiler.html)
