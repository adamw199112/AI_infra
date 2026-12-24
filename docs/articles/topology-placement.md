---
view: article
order: 104
title: 五张 GPU 都能用，双卡任务为什么先选 4 和 5？
description: 枚举八卡节点的放置方案，比较 GPU 到网卡的距离和跨 NUMA 域的卡对，核对 Kubernetes 准入与 Slurm 绑定的边界。
section: gpu-resources
level: 实战
minutes: 16
---

> 先读 [第 103 课 · GPU 共享与独占](./gpu-sharing.md)、[第 88 课 · GPUDirect RDMA](./gpudirect.md) 和 [第 89 课 · NCCL 通信拓扑](./nccl-topology.md)

一台训练节点空着 0、2、4、5、6 号 GPU。你需要两张独占卡，按编号最先拿到的是 0 和 2。网络团队告诉你，训练流量会经过 B 域的网卡。现在还会选这两张吗？

## 画出这台机器的局部拓扑

NUMA 指非统一内存访问。在 NUMA 系统上，处理器访问本地内存和远端内存的代价可能不同。GPU 和网卡（NIC）也接在具体的 PCIe 路径上。CPU 线程在哪个核上、数据页放在哪个内存域、拷贝和网络传输要经过哪些链路，都可能影响训练时间。

本课只保留两个 NUMA 域。A、B 各有一组 CPU 和本地内存、四张 GPU、一块本地网卡。图里的线表示亲和关系，省略了实际的 PCIe 交换机和 GPU 互连。

```mermaid
graph LR
    G1[GPU 0 到 3] --- A[域 A 的 CPU 与内存]
    A --- N1[网卡 A]
    A --- B[域 B 的 CPU 与内存]
    B --- G2[GPU 4 到 7]
    B --- N2[网卡 B]
```

打开 [GPU 与网卡亲和性实验](../labs/locality.md)。可用卡默认是 `0、2、4、5、6`，需要 2 张，通信网卡在 B。假设每张卡都要通过指定网卡通信，CPU 和主机内存足够，所有可用卡的型号、显存都满足要求。实验中的编号与域的对应关系是人为设定的，不能套用到其他机器。

## 先筛选，再按三项条件排序

选卡数是硬条件。用五张卡选两张，不考虑顺序，一共有 `5 × 4 ÷ 2 = 10` 种选法。每个候选都算出三个排序字段，先比较第一项，只有相等才比较下一项。

1. **远离指定网卡的 GPU 数。** 这里将与网卡分属不同 NUMA 域的 GPU 记作远端。网卡在 B 时，每选一张 A 域 GPU 就增加 1。
2. **跨域的无序 GPU 对数。** 若选了 A 域的 $a$ 张卡、B 域的 $b$ 张卡，跨域对数是 $ab$。一对 GPU 只数一次，不区分发送方向。
3. **升序排列的 GPU 编号元组。** 当前两项都相同时，按编号的字典序选第一个，便于重复核对。

默认十种选法可以分成三类。

|卡所在的域|具体例子|组合数|远端 GPU 数|跨域卡对数|
|---|---|---:|---:|---:|
|两张都在 A|`(0, 2)`|1|2|0|
|一张在 A，一张在 B|`(0, 4)`|6|1|1|
|两张都在 B|`(4, 5)`、`(4, 6)`、`(5, 6)`|3|0|0|

按编号先取的 `(0, 2)` 没有跨域卡对，两张卡却都远离网卡。按上述规则，三组 B 域组合并列，最后由编号决定选 `(4, 5)`。

这里有一个容易忽略的性质。只有两个域、指定一块网卡、选卡数固定为 $k$ 时，设远端卡数为 $r$，本地卡数就一定是 $k-r$。于是

$$
\text{跨域卡对数}=r(k-r).
$$

**第一项相同，第二项也必然相同。** 在这台教学机器上，第二项有助于解释所选组合的通信关系，却无法进一步打破平局。要让它改变排序，需要引入更多域或更详细的连接信息。

## 实验 · 比较两种选法

以下程序直接枚举组合。它还用另一种办法核对跨域对数，逐对判断两张卡是否在不同域。可用卡不足时返回空结果，避免把只拿到部分 GPU 的情况当成成功。

```python
from itertools import combinations

def domain(gpu):
    return "A" if gpu < 4 else "B"

def score(ids, nic):
    remote = sum(domain(i) != nic for i in ids)
    pairs = sum(domain(i) != domain(j) for i, j in combinations(ids, 2))
    assert pairs == remote * (len(ids) - remote)
    return remote, pairs, ids

def place(free, count, nic):
    ids = sorted(free)
    if len(ids) != len(set(ids)) or not set(ids) <= set(range(8)):
        raise ValueError("GPU 编号必须唯一且在 0 到 7 之间")
    if count not in range(1, 5) or nic not in ("A", "B"):
        raise ValueError("需要 1 到 4 张卡，网卡位于 A 或 B")
    choices = [score(group, nic) for group in combinations(ids, count)]
    if not choices:
        return None, []
    return choices[0], sorted(choices)

default = [0, 2, 4, 5, 6]
for free, count, nic in [
    (default, 2, "B"), (default, 2, "A"),
    ([0, 2, 4], 2, "B"), ([4], 2, "B"),
]:
    first, choices = place(free, count, nic)
    if not choices:
        print("无解")
        continue
    print(len(choices), "种，按编号", first, "按亲和性", choices[0])

assert place(default, 2, "B")[1][0] == (0, 0, (4, 5))
assert place([0, 2, 4], 2, "B")[1][0] == (1, 1, (0, 4))
assert place([], 1, "A") == (None, [])
```

输出中的元组依次表示远端卡数、跨域卡对数和选中的 GPU。

```text
10 种，按编号 (2, 0, (0, 2)) 按亲和性 (0, 0, (4, 5))
10 种，按编号 (0, 0, (0, 2)) 按亲和性 (0, 0, (0, 2))
3 种，按编号 (2, 0, (0, 2)) 按亲和性 (1, 1, (0, 4))
无解
```

第三行最能看出策略的代价。在网页中关掉 5、6，只剩 `0、2、4`，网卡仍在 B。选 `(0, 4)` 少了一张远端卡，却多了一对跨域 GPU。若这两张卡之间频繁做张量并行通信，卡间链路可能比网卡亲和性更重要。模型明确把网卡放在第一位，实际选型还得看通信量和链路。

再把 B 域的 4 号卡也关掉。`(0, 2)` 仍是一个可行解，因为本实验只把网卡亲和性当成偏好。若平台要求所有 GPU 必须与指定网卡同域，就应在打分前过滤远端卡，此时会得到无解。把偏好改为硬约束可能增加排队时间。

## 在真实机器上核对编号和路径

以下是 Linux 节点上的只读排查命令，需系统安装相应工具。先在主机视角核对拓扑，再对照容器或作业步骤中的设备可见性。

```bash
nvidia-smi --query-gpu=index,uuid,pci.bus_id --format=csv
nvidia-smi topo -m
lscpu -e=CPU,NODE,SOCKET
grep -E '^(Cpus_allowed_list|Mems_allowed_list)' /proc/self/status
```

- 用 GPU UUID 和 PCI 总线地址对齐记录。若容器只暴露主机的 4、5 号卡，程序内部的 GPU 编号可能变成 0、1。主机编号与进程里的 CUDA 序号不能直接互换。
- 在 `topo -m` 中检查 GPU 与网卡所在的行列，并查看 CPU、NUMA 亲和信息。`PIX` 表示经过单个 PCIe 交换机，`PHB` 表示经过 PCIe 主桥，`SYS` 路径涉及跨 NUMA 域互连，`NV#` 表示一组 NVLink。相同的 NUMA 域仍可能有不同的 PCIe 路径。
- `lscpu` 给出 CPU 编号、NUMA 节点和插槽之间的映射。`/proc/self/status` 展示执行该命令的进程所允许使用的 CPU 与内存节点。核对训练进程时，应在有权限的情况下改读对应 PID 的 `status`。允许列表只说明可以使用哪些资源，实际内存页放置还要另查。

如果机器有多块网卡，还要确认通信库实际使用了哪块。NCCL 可能把通信分到多条通道或经其他 GPU 转发。可以结合[第 89 课的连接日志](./nccl-topology.md)与端口计数器验证。仅凭一个 `PIX` 或 `SYS` 标签无法推算一轮训练的用时。

## Kubernetes 和 Slurm 各自决定什么

### Kubernetes 的节点选择与节点内准入

常规设备插件路径下，调度器先根据请求量和节点约束选择节点。节点上的 kubelet 可以通过 Topology Manager 协调 CPU、设备等资源管理器给出的 NUMA 亲和提示。设备插件可以用 `TopologyInfo` 上报设备的 NUMA 信息。若网卡只是程序指定的接口，没有作为受管理资源提供拓扑提示，Topology Manager 就没有这块网卡的约束信息。

|Topology Manager 策略|对提示的处理|
|---|---|
|`none`|不做拓扑对齐|
|`best-effort`|尝试采用偏好的亲和关系，无法达到时仍可准入|
|`restricted`|要求合并后的提示为首选，可能涉及多个域|
|`single-numa-node`|要求满足单个 NUMA 节点的首选亲和关系，否则拒绝准入|

还要区分 `container` 和 `pod` 作用域。前者分别考虑容器，后者尝试让整个 Pod 的需求共同对齐。若两个 GPU 只剩跨域组合，节点总量检查可能通过，但在插件提供有效提示且策略要求单域时，kubelet 仍可能拒绝。排查时要区分调度器的节点选择事件和 kubelet 的准入失败。上面的三项排序是教学规则，不能当成 Topology Manager 的内置打分公式。

### Slurm 的资源分配与任务绑定

Slurm 可通过 GRES 描述 GPU。站点可以在 `gres.conf` 中用 `Cores` 描述设备与 CPU 的亲和范围。作业分配时，CPU 与 GRES 的联合筛选通常按插槽进行，站点也可以配置将 NUMA 节点视为插槽。不能默认插槽和 NUMA 域一一对应。

- `--gres-flags=enforce-binding` 在支持的配置中严格限制与所选 GRES 配套的可分配 CPU。合适的 CPU 还没空出来时，作业可能继续等待。
- 运行作业步骤时，`--cpu-bind=cores` 处理任务的 CPU 核绑定，`--gpu-bind=closest` 根据任务的 CPU 位置选择相近的 GPU。在同一个 NUMA 域内，可能有多张 GPU 同样近，一个任务也可能绑定到多张。
- 要求每个进程恰好使用一张 GPU 时，还要核对每任务申请量、进程启动方式、`CUDA_VISIBLE_DEVICES` 和实际设备 UUID。GPU 与 CPU 的绑定本身不能确定通信库最终选择的网卡。

比较两种真实放置时，固定模型、批大小、进程数和网卡，记录每个 rank 的 CPU 允许列表、GPU 身份以及通信路径，再比较多轮通信和整步耗时。若设备不足以同时启动所有 rank，[下一课讨论成组准入怎样避免作业互相等待](./gang-admission.md)。

## 自测

**基础题** 默认五张可用卡，网卡在 B，改为申请四张。按亲和性会选哪四张？跨域卡对有几对？

::: details 查看推导
先把 B 域的 4、5、6 全选上，第四张从 A 域的 0、2 中按编号取 0。结果是 `(0, 4, 5, 6)`，有一张远端卡、三对跨域卡。按编号先取 `(0, 2, 4, 5)` 则有两张远端卡、四对跨域卡。
:::

**进阶题** 只剩 0 和 4，两张卡都健康，网卡在 B。网页能给出组合，为什么设置单域策略的 kubelet 仍可能拒绝？

::: details 查看解法
网页只要求数量足够，`(0, 4)` 可用但需要跨域。如果设备插件提供了对应的 NUMA 提示，且同一个容器需要这两张卡，单域策略下找不到共同满足要求的 NUMA 节点。应检查提示、策略与作用域，再决定是等待合适的节点，还是允许跨域。
:::

## 代码与延伸阅读

- [本课的 Python 练习](https://github.com/adamw199112/AI_infra/blob/main/examples/lessons/104_topology_placement.py) 和 [第十期集群调度实验](https://github.com/adamw199112/AI_infra/blob/main/examples/README.md#第十期集群调度实验) · 选卡练习只需 Python 3.10 或更高版本
- [NVIDIA System Management Interface 的拓扑矩阵说明](https://docs.nvidia.com/deploy/nvidia-smi/index.html)
- [Kubernetes Topology Manager 的策略和作用域](https://kubernetes.io/docs/tasks/administer-cluster/topology-manager/) 和 [设备插件的拓扑信息](https://kubernetes.io/docs/concepts/extend-kubernetes/compute-storage-net/device-plugins/)
- [Slurm 的 GRES 配置](https://slurm.schedmd.com/gres.conf.html)、[GPU 分配与可见性](https://slurm.schedmd.com/gres.html) 和 [srun 的任务绑定选项](https://slurm.schedmd.com/srun.html)
