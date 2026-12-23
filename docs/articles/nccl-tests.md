---
view: article
order: 90
title: nccl-tests 的两列带宽，哪一列能用来估算耗时？
description: 从一份合成的 all_reduce_perf 输出读懂原地和异地、结果校验、algbw 与 busbw，设计可复核的单机和双机对照。
section: nccl
level: 实战
minutes: 17
---

> 先读 [第 89 课 · 同样八块 GPU，为什么一条环的跨机流量能差四倍？](./nccl-topology.md)

一次 64 MiB 的 AllReduce，报告里同时出现 10.24 GB/s 和 17.92 GB/s。拿两者分别去除消息大小，会得到两个不同的时间。怎样找到与测试一致的那个？再看右半边，为什么还有两列带宽？

本课固定 **NVIDIA nccl-tests v2.17.6** 的 `all_reduce_perf` 文本格式。所有示例数据都为教学合成，未运行 GPU 或多机测试。下面从一行数据开始，最后再看怎样采集真实报告。

## 先查两次校验

```mermaid
graph LR
    A[核对版本与设备] --> B[检查两组结果]
    B -->|失败或未校验| C[暂缓性能判断]
    B -->|通过| D[按消息大小与模式分组]
    D --> E[复算耗时和带宽]
```

[合成样本](https://github.com/adamw199112/AI_infra/blob/main/examples/network/nccl-sample.txt) 中有 8 个 rank，属于同一通信组。摘取最后一行，保留两组列的顺序。`time` 的单位为微秒，`algbw` 和 `busbw` 的单位为十进制 GB/s。

```text
#                                                              out-of-place                       in-place
#       size         count      type   redop    root     time   algbw   busbw  #wrong     time   algbw   busbw  #wrong
#        (B)    (elements)                               (us)  (GB/s)  (GB/s)             (us)  (GB/s)  (GB/s)
    67108864      16777216     float     sum      -1  6553.60   10.24   17.92       0  6400.00   10.49   18.35       0
```

- 前五列说明操作。每个 rank 有 16,777,216 个 `float`，每个 4 字节，合计 67,108,864 字节。`sum` 表示逐元素求和，AllReduce 没有指定的根，`root` 打印为 `-1`。
- 左边四列是异地（out-of-place）。发送和接收使用不同缓冲区。右边四列是原地（in-place），结果覆盖输入缓冲区。这里的“异地”只描述缓冲区位置，单机上也能做异地操作。
- 两边的 `#wrong` 都要查。该版本在计时之后另做校验迭代，汇总错误元素数。`-c 1` 要求一次校验，`-c 0` 关闭校验，表里会显示 `N/A`。校验通过也只能说明这些检查通过，不能保证每次计时迭代都正确。

真实运行还要看进程退出状态、是否完整结束、有没有错误日志以及 `Out of bounds values` 汇总。单看汇总为零可能漏掉关闭校验的情况。任一侧出现非零、缺失或 `N/A`，先保留现场检查测试配置与正确性。

## 用哪一个数字反推时间

设每个 rank 的消息为 $S$ 字节，完成一次操作的平均时间为 $t$ 秒，组内有 $N$ 个 rank。根据 `AllReduceGetBw` 的实现，有

$$
\mathrm{algbw} = \frac{S}{10^9 t}, \qquad
\mathrm{busbw} = \mathrm{algbw} \times \frac{2(N-1)}{N}.
$$

先看异地一组。`6553.60 us` 等于 `0.0065536 s`，所以 `67,108,864 ÷ 0.0065536 ÷ 10⁹ = 10.24 GB/s`。反推相同条件下的耗时，用每个 rank 的消息大小除以 **algbw**。别把八份输入加总后再除以这一列。

八个 rank 的 AllReduce 换算系数为 `1.75`，于是 `10.24 × 1.75 = 17.92 GB/s`。在[上一课的单环模型](../labs/rails.md)中，可以把它理解成每条有向边累计的 `112 MiB` 除以同一段时间。nccl-tests 在算这一列时只需要 rank 数和 algbw，实际选择 Tree 时也会用同一公式。仅凭 **busbw** 无法还原某块网卡的吞吐、跨机边数量或链路利用率。其他集合通信操作还可能使用不同的系数。

## 实验 · 复算两组显示值

下面先检查两个 `#wrong`，再用显示的时间复算带宽。为了让这个小练习可以精确比对，合成样本中的时间都选为能用两位小数完整表示的数值。

```python
rows = [
    (4096, (20.00, 0.20, 0.36, 0), (19.00, 0.22, 0.38, 0)),
    (524288, (80.00, 6.55, 11.47, 0), (82.00, 6.39, 11.19, 0)),
    (67108864, (6553.60, 10.24, 17.92, 0), (6400.00, 10.49, 18.35, 0)),
]

def compare(records, ranks):
    for size, out, inside in records:
        if out[3] != 0 or inside[3] != 0:
            raise ValueError(f"{size} B 未通过双侧校验")
    factor = 2 * (ranks - 1) / ranks
    for size, out, inside in records:
        for us, alg, bus, _ in (out, inside):
            exact = size / (us * 1000)
            assert round(exact, 2) == alg
            assert round(exact * factor, 2) == bus
        print(size, f"原地减异地 {inside[0] - out[0]:+.2f} us")

compare(rows, 8)
for flag in (1, "N/A"):
    try:
        compare([(4096, rows[0][1], (19.00, 0.22, 0.38, flag))], 8)
    except ValueError as err:
        print(flag, err)
    else:
        raise AssertionError("未拦截异常校验列")
```

在 4 KiB、512 KiB、64 MiB 三行中，原地相对异地的时间差分别为 `-1.00`、`+2.00`、`-153.60` 微秒。差值有正有负。三个合成点不能支持哪一种模式普遍更快的结论。

**小消息先看时间。** 4 KiB 异地只花了 20 微秒，但有效载荷很少，algbw 只有约 0.20 GB/s。即使链路很快，启动、调度和同步也可能占据大部分时间。**大消息再看带宽。** 应当增加相邻尺寸，观察吞吐是否趋于稳定，并在不同轮次检查波动。把大小消息和两种模式混在一个 `Avg bus bandwidth` 里，很容易掩盖训练实际使用的消息尺寸。

## 用标准库离线读取整份报告

在本课程仓库根目录运行，无需 CUDA、NCCL 或 MPI。

```bash
python3 -I examples/network/read_nccl.py
python3 -I examples/network/read_nccl.py examples/network/nccl-sample.txt --ranks 8
```

[离线解析器](https://github.com/adamw199112/AI_infra/blob/main/examples/network/read_nccl.py) 只支持本课的一种文本格式。单次按倍数扫描、单组 Group 0、按 rank 排列的设备记录、`float sum`、标准 13 列、普通十进制、`time (us)`、无时间戳。保留配置、设备、表头和结束行，调试日志另存。结果最后两行如下。

```text
  67108864  out-of-place   6553.60   10.24 /  17.92
  67108864  in-place       6400.00   10.49 /  18.35
```

打印精度会影响复算。比如异地 4 KiB 一行，用显示值 `0.20 × 1.75` 只能得到 `0.35`，但用原始值 `0.2048 × 1.75` 得到 `0.3584`，显示为 `0.36`。解析器把每个显示值扩展为末位半个单位的舍入区间，检查时间、algbw 和 busbw 能否对应同一个未舍入的带宽。它也会检查预期消息尺寸是否缺行。若最后一行才发现错误，整个报告都会被拒绝。

## 怎样安排一次真实的双机测试

下面是 **Open MPI 命令模板**。需要已获分配的两台机器，每台四块可用 GPU。假设每个进程都能看见本机相同的四块 GPU，按本地进程号选卡。若调度器已经单独限制了每个进程的可见设备，需要先按该集群的分配方式核实映射。

在独立的 nccl-tests v2.17.6 源码目录，用对应环境的实际路径设置 `MPI_HOME`、`CUDA_HOME`、`NCCL_HOME`。各节点要能从同一路径访问构建产物和兼容的动态库。把示例主机名换成分配到的节点。

```bash
make -j MPI=1 MPI_HOME="$MPI_HOME" CUDA_HOME="$CUDA_HOME" NCCL_HOME="$NCCL_HOME"

mpirun -np 8 --host nodeA:4,nodeB:4 --map-by ppr:4:node \
  ./build/all_reduce_perf -t 1 -g 1 -b 4K -e 64M -f 2 \
  -d float -o sum -w 5 -n 20 -c 1 -a 1 -C 0 -S 0 \
  > run.txt 2> run.err
```

这里 `8 进程 × 每进程 1 线程 × 每线程 1 GPU = 8 个 rank`。`-g 1` 指每线程使用的 GPU 数。检查设备列表中每台主机四个不同的设备，确认没有启用 `NCCL_TESTS_SPLIT` 等分组配置。

`-f 2` 使消息尺寸逐次翻倍，从 4 KiB 到 64 MiB 有 15 个尺寸，合成样本为了简短只用了 `-f 128` 的三行。`-w 5` 指定预热，`-n 20` 指定计时迭代数，`-a 1` 对各 rank 的平均迭代时间再取平均。这里拿不到单次迭代的 p99。`-C 0` 保留完成时间口径，`-S 0` 关闭时间戳列。

建议把一次排查拆成三组对照，每组独立重复、保留原始输出，并在相同消息大小和模式下比较。

|布置|检查内容|
|---|---|
|A、B 各自跑单机四卡|用 `-np 4` 和一台主机，核对机内差异、GPU 映射与进程绑定|
|两机各选两卡，仍为四个 rank|改用 `--host nodeA:2,nodeB:2 --map-by ppr:2:node`，保持 `-np 4`，观察引入跨机路径后的变化|
|两机各四卡，共八个 rank|运行上面的完整模板，观察同一节点增加并发后的变化，同时记录算法、通道和端口负载|

第二组有助于控制 rank 数，但参与设备和算法也可能改变，直接相减得不到纯网络延迟。每组都要记录驱动、CUDA、NCCL 与 nccl-tests 版本、设备拓扑、网卡、进程绑定、测试参数和其他负载。先完成日志排查，再关闭详细日志进行计时。运行成功后，可回到课程仓库用 `python3 -I examples/network/read_nccl.py /path/to/run.txt --ranks 8` 检查双机八卡报告，四卡组则传 `--ranks 4`。

[下一课用本机 Gloo 实验分开观察各个 rank 到达和返回的时刻](./gloo-timing.md)。

## 自测

**基础题** 同为 AllReduce，四个 rank 的某行 algbw 为 12 GB/s，busbw 应该是多少？能据此确认交换机端口发送了多少字节吗？

::: details 查看推导
系数为 `2 × 3 ÷ 4 = 1.5`，所以 busbw 是 18 GB/s。要知道交换机端口的字节数，还需要实际路由、时间区间和端口计数器等证据。
:::

**进阶题** 页面显示 `Out of bounds values : 0 OK`，两侧 `#wrong` 都显示 `N/A`，能把这次结果加入已验证的性能基线吗？

::: details 查看解法
不能。先看配置行的 `validation`。若为零，说明没有运行数据校验。应打开校验重新测试，检查每行两组结果、末尾汇总和进程退出状态，确认测试配置一致后再比较。
:::

## 代码与延伸阅读

- [本课的 Python 练习](https://github.com/adamw199112/AI_infra/blob/main/examples/lessons/90_nccl_tests.py) · 只需 Python 3.10 或更高版本
- [NVIDIA 的原地操作说明](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/inplace.html)
- nccl-tests v2.17.6 的 [构建和命令参数](https://github.com/NVIDIA/nccl-tests/blob/v2.17.6/README.md) 与 [带宽定义](https://github.com/NVIDIA/nccl-tests/blob/v2.17.6/doc/PERFORMANCE.md)
- 官方源码中的 [AllReduce 带宽计算](https://github.com/NVIDIA/nccl-tests/blob/v2.17.6/src/all_reduce.cu#L59-L65)、[计时与校验顺序](https://github.com/NVIDIA/nccl-tests/blob/v2.17.6/src/common.cu#L583-L665)、[数据列输出](https://github.com/NVIDIA/nccl-tests/blob/v2.17.6/src/util.cu#L469-L489) 和 [表头及单位](https://github.com/NVIDIA/nccl-tests/blob/v2.17.6/src/util.cu#L618-L628)
