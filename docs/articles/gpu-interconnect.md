---
view: article
order: 34
title: NCCL、NVLink、PCIe 与 RDMA 怎么配合？
description: 从 GPU 到网卡画出真实路径，读懂拓扑矩阵、算法带宽与总线带宽。
section: collective
level: 进阶
minutes: 12
---

> 先读 [第 33 课 · 图解 Ring AllReduce 的每一轮通信](./ring-allreduce.md)

同一份八卡训练任务，在单机上和两台四卡机器上速度差很多。先别急着把原因归为网络。每一次跨机传输都要先从某张 GPU 抵达某块网卡，节点内部的路径也可能很长。

## 四个名字属于哪些层次

```mermaid
graph LR
    A[GPU 内存] --> B[节点内互连] --> C[网络接口] --> D[远端节点]
```

NCCL 是提供 AllReduce、AllGather 等操作的通信库。NVLink 与 PCIe 提供设备互连路径。NVSwitch 可以把多条 NVLink 组织成交换互连。RDMA 允许网络适配器直接访问已注册的远程内存区域，具体能力取决于网卡、网络、驱动与配置。GPUDirect RDMA 在受支持的路径上使网卡与 GPU 显存直接传输，减少经主机内存中转的需要。

这些层次可以组合。训练进程提交一次集合通信，库把它拆分为多个通道和阶段。节点内可能用 NVLink，节点间经 PCIe 抵达网卡后使用 InfiniBand 或 RoCE，条件不满足时也可能走其他网络传输。

## 读一遍拓扑再跑测试

在自己的训练节点记录设备与网卡位置，保留每台机器的输出和测试时的进程映射。以下查询不会启动训练。

```bash
nvidia-smi -L
nvidia-smi topo -m
nvidia-smi topo -p2p r
```

常见标记 NV 后的数字表示聚合的 NVLink 连接数，PIX 指经过至多一个 PCIe 桥，PXB 涉及多个 PCIe 桥，PHB 涉及主机桥，SYS 还涉及跨 NUMA 节点的系统互连。以本机输出的图例为准。观察 GPU 与 NIC 的亲和关系，确认多进程绑定的设备和预期一致。拓扑可达性不能保证库最终选用了该路径。

## 实验 · 分离启动时间与大消息带宽

给四卡单环构造两条路径，单轮固定延迟分别为 2 和 6 微秒，有效带宽分别为 100 和 25 GB/s。这里用十进制 GB 与二进制 MiB，先统一成字节。

```python
def estimate(size,n,latency_us,gbps):
    factor = 2*(n-1)/n
    seconds = 2*(n-1)*latency_us*1e-6 + size*factor/(gbps*1e9)
    alg = size/seconds/1e9
    return seconds*1e3, alg, alg*factor
for size in [4096, 256*2**20]:
    for latency,bw in [(2,100),(6,25)]:
        print(size, [round(x,4) for x in estimate(size,4,latency,bw)])
ms,alg,bus = estimate(256*2**20,4,6,25)
assert 16 < ms < 17 and bus < 25
```

在第二组假设下，256 MiB 的理想耗时约 16.14 ms。对 4 KiB 消息，固定延迟约 36 微秒，传输字节只占很小一部分。单看带宽峰值很难解释小梯度桶的耗时。

## 怎样看 nccl-tests 输出

已编译 [nccl-tests](https://github.com/NVIDIA/nccl-tests) 并独占四张卡时，可从小规模开始。以下命令是单进程四卡测量，跨机测试需要另行配置匹配的 MPI 环境和进程布局。

```bash
NCCL_DEBUG=INFO ./build/all_reduce_perf -b 4K -e 256M -f 2 -g 4
```

先检查结果校验列，再对照原地与非原地两组时间。algbw 通常是原张量大小除以耗时，AllReduce 的 busbw 还乘以 $2(p-1)/p$。它是便于比较的归一化指标，不能直接等同某根链路的实时读数。保留日志中的传输后端、消息规模、设备绑定和其他负载情况。

逐步测试两张相邻卡、两张远端卡、单机全卡和多机。若仅跨节点变慢，继续核查 GPU 到网卡的路径、网卡负载和实际通信后端。若独立通信正常而整步仍慢，检查反向计算与通信的重叠。

[打开Ring AllReduce 模拟器，逐项对照结果 →](../labs/ring.md)

## 自测

**基础题** 四卡 AllReduce 的 algbw 为 40 GB/s，归一化 busbw 是多少？

::: details 查看推导
按四卡修正系数 1.5，得到 60 GB/s。使用该公式时先确认集合操作类型。
:::

**进阶题** 两条路径大消息带宽相似，小消息时间却差距明显，应优先比较什么？

::: details 查看解法
对比固定启动开销、通信轮数、协议、NUMA 亲和性与主机提交间隔。用多个小尺寸点拟合截距，避免只凭一行结果推断。
:::

## 代码与延伸阅读

- [本课的 Python 练习](https://github.com/adamw199112/AI_infra/blob/main/examples/lessons/34_gpu_interconnect.py) · 只需 Python 3.10 或更高版本
- [NVIDIA 设备拓扑查询](https://docs.nvidia.com/deploy/nvidia-smi/index.html)
- [GPUDirect RDMA 文档](https://docs.nvidia.com/cuda/gpudirect-rdma/index.html)
- [NCCL 故障排查](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting.html)
