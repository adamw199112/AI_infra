---
view: article
order: 103
title: 两张 GPU 上报八个名额，每个任务能独享四分之一吗？
description: 对照整卡独占、MIG、时间切片和 MPS 的资源边界，分开核对调度名额、单卡显存和故障影响范围。
section: gpu-resources
level: 进阶
minutes: 15
---

> 先读 [第 102 课 · Slurm 回填调度](./slurm-backfill.md) 和 [第 53 课 · GPU 设备插件与资源记账](./gpu-scheduling.md)

一台机器只有两张 GPU，Kubernetes 节点却公布了 8 个 `nvidia.com/gpu.shared`。现在 5 个容器各申请了 1 个，还剩 3 个。新容器只申请 1 个名额，预计峰值显存 9 GiB。你会同意把它放进去吗？

先问清这八个名额是怎么来的。配置不同，资源名甚至可以完全相同，但一个单位能提供的能力却有很大差异。

## 先找到资源名对应的设备

```mermaid
graph LR
    A[两张物理 GPU] --> B[整卡独占]
    A --> C[创建 MIG 实例]
    A --> D[时间切片或 MPS]
    B --> E[按整卡计数]
    C --> F[按实际实例规格计数]
    D --> G[按配置的共享名额计数]
```

下表把同一台机器放在四种**互斥的示例配置**下比较。以支持 MIG 的两张 A100-SXM4-40GB 为例，假定设备健康、未分配。共享配置参考 NVIDIA Kubernetes Device Plugin v0.17.1，各自启用 `renameByDefault`。MIG 行使用 `mixed` 策略，每个 GPU 实例只建一个占满它的计算实例。

|配置|示例资源名|节点公布的数量|一个单位能说明什么|
|---|---|---:|---|
|整卡独占|`nvidia.com/gpu`|2|该分配路径给容器一张完整 GPU|
|每卡 7 个 `1g.5gb` 实例|`nvidia.com/mig-1g.5gb`|14|一个预先创建、符合该规格的 MIG 设备|
|每卡 4 个时间切片名额|`nvidia.com/gpu.shared`|8|一次共享访问资格|
|每卡 4 个 MPS 名额|`nvidia.com/gpu.shared`|8|一次由 MPS 管理、按该插件策略限额的共享访问|

四行是四份配置的盘点，不能相加。扩展资源按整数申请。要给一个任务四分之一张卡的使用资格，得先让平台定义相应的可分配单位，直接把整卡资源写成 `0.25` 无法完成切分。

### 整卡和 MIG 在哪里划边界

整卡独占表示调度系统不会沿同一条独占分配路径把这张卡再发给另一个容器。容器内可以有多个进程，机器上的 CPU、网卡、PCIe 链路也可能由别的任务共用。核对独占性还要看运行时的设备访问控制以及有没有其他进程绕开调度分配。

MIG（Multi-Instance GPU）给硬件划分 GPU 实例（GI）。不同 GI 拥有各自的计算资源和显存切片，显存带宽等资源也有硬件分区。一个 GI 内还能划分多个计算实例（CI），这些 CI 共享父 GI 的显存和部分引擎。谈隔离时要说清比较的是两个 GI，还是同一 GI 内的两个 CI。整卡重置等事件仍可能影响同一物理设备上的多个实例。

以表中的卡型为例，`1g.5gb` 占该卡 1/7 的 SM 和 1/8 的显存份额，最多创建 7 个。用 `40 ÷ 5 = 8` 计算实例数就会多算一个。若现在只剩两个 `1g.5gb`，一个声明 `nvidia.com/mig-2g.10gb: 1` 的任务也不能直接使用它们。调度器检查资源名与数量，改变 GI 布局还涉及支持的规格、放置位置和已有实例，可能需要先迁移工作负载。

### 时间切片和 MPS 分别限制了什么

时间切片让共享同一个 GPU 的工作交替获得执行机会。以下是**设备插件配置**片段。`replicas: 4` 让每张物理 GPU 提供四个访问名额。`renameByDefault: true` 给共享资源名增加 `.shared` 后缀。

```yaml
version: v1
sharing:
  timeSlicing:
    renameByDefault: true
    failRequestsGreaterThanOne: true
    resources:
      - name: nvidia.com/gpu
        replicas: 4
```

这里没有为每个名额划出固定显存，也没有保证每个容器恰好获得 25% 的执行时间。一个容器可以启动多个进程，其他任务的活跃程度也在变化。多个名额共用同一个 GPU 的故障域。按上面的配置，一个容器若请求 2 个这样的名额，插件会在分配阶段拒绝。即使关闭这一检查，多申请一个名额也不能保证吞吐翻倍。

MPS（Multi-Process Service）允许多个 CUDA 客户进程的工作在硬件条件允许时并发执行。该版插件的 MPS 配置按副本数为客户端限制显存和计算资源。四份时，每份按四分之一设置限额。**上限和保底性能是两个问题**。例如 MPS 的动态活跃线程比例限制只限制可用线程量，不会为客户端永久保留一组专用 SM。实际速度还与访存、算子形状和共同运行的任务有关。某些严重 GPU 错误也会影响共享设备的其他客户端。

还要核对具体软件栈。v0.17.1 的设备插件将 MPS 标为实验功能，只支持完整 GPU，不能在启用 MIG 的设备上用这条 MPS 共享路径。时间切片与 MPS 是该插件的两种互斥配置。这里的限制属于所选插件版本，不能推广为所有 CUDA 运行方式的限制。

## 实验 · 调度名额和显存要分别核算

回到开头的八个名额，这次明确使用**时间切片**。假定通过设备分配记录知道五个容器分别在哪张物理卡上。为便于演算，扣除预留空间后，给每张卡设定 36 GiB 的教学预算。这个数值独立设定，与上表中的型号标称容量没有换算关系。

|物理卡|已有任务的估计峰值|剩余名额|剩余显存预算|
|---|---|---:|---:|
|0|14、10、8 GiB|1|4 GiB|
|1|14、14 GiB|2|8 GiB|

这是一种保守估计，假定所有任务的峰值同时出现，每个任务使用一个名额且不能跨卡。对第 $i$ 张卡，记名额上限为 $R_i$，已占名额为 $u_i$，显存预算为 $B_i$，已有各任务的估计峰值为 $m_{ij}$。要放下一个峰值为 $M$ 的新任务，必须在**同一张卡**满足两个条件。

$$
u_i + 1 \le R_i,\qquad \sum_j m_{ij} + M \le B_i.
$$

这段程序依次试放三个独立的新任务，每次都从表里的初始状态开始。它只检查预算，不会调用 GPU 或改变集群配置。

```python
replicas = 4
budget = 36
peaks = {0: [14, 10, 8], 1: [14, 14]}

def inspect(cards):
    free = {}
    for gpu, jobs in cards.items():
        slots = replicas - len(jobs)
        memory = budget - sum(jobs)
        if slots < 0 or memory < 0:
            raise ValueError(f"GPU {gpu} 已超预算")
        free[gpu] = (slots, memory)
    return free

def candidates(free, need):
    return [gpu for gpu, (slots, memory) in free.items()
            if slots >= 1 and memory >= need]

free = inspect(peaks)
print("剩余名额", sum(s for s, _ in free.values()))
print("剩余预算合计", sum(m for _, m in free.values()), "GiB")
for need, expected in [(9, []), (8, [1]), (4, [0, 1])]:
    result = candidates(free, need)
    assert result == expected
    print(need, "GiB 的候选卡", result)

full = inspect({0: [2, 2, 2, 2]})
assert candidates(full, 1) == []
```

运行结果如下。

```text
剩余名额 3
剩余预算合计 12 GiB
9 GiB 的候选卡 []
8 GiB 的候选卡 [1]
4 GiB 的候选卡 [0, 1]
```

节点合计还有 12 GiB 预算，但最大一块只有 8 GiB，所以 9 GiB 的任务没有候选卡。最后一个断言还检查了相反的情形。即便只用了 8 GiB，四个名额全部占用后也不能再给第五个容器分配名额。

实际设备插件不会因为看到了这段程序的预算，就把 8 GiB 的任务定向送到卡 1。若平台只按共享名额调度，它可能接受请求，却在应用分配显存时失败。需要定向放置时，要确认平台能否依据物理设备身份追踪并约束分配。并发提交时还要保证检查与预留不会重复使用同一份余量。

## 选择共享方式时留下哪些证据

1. **记录调度单位。** 确认设备插件版本、MIG 策略、共享配置、资源名和节点 `Allocatable`。再扣除已分配的请求。`Allocatable` 本身不会随着每次调度变成剩余数。
2. **核实物理映射。** 在有权限的节点上使用 `nvidia-smi -L` 查看 GPU 和 MIG 设备身份，再和容器分配记录对照。单看容器内的 `cuda:0` 无法判断两个任务是否共用同一块物理卡。
3. **验证实际目标。** 在相同输入下分别测独占、共享轻载和共享高峰，比较显存峰值、吞吐、尾延迟与失败率。对显存和故障边界有硬要求的任务，先筛掉不能满足边界的配置，再比较成本。

[下一课从一组可用的独占 GPU 中，选择靠近指定网卡的组合](./topology-placement.md)。

## 自测

**基础题** 两张卡各公布四个时间切片名额，五个容器各占一个。新容器申请一个名额后，节点的 `Allocatable` 和剩余名额各是多少？

::: details 查看推导
若设备健康、配置不变，新容器成功分配后 `Allocatable` 仍是 8，已分配数变成 6，剩余 2 个。仅凭这两个数推不出哪张卡还有多少显存。
:::

**进阶题** 两个应用各拿到一个 MIG 计算实例。能否据此确认一个应用用尽显存时不会影响另一个？

::: details 查看解法
先检查它们属于哪个 GPU 实例。若属于同一 GI，两个 CI 会共享父 GI 的显存。若属于不同 GI，则有各自的硬件显存分区。还要单独检查整卡级故障、主机资源和其他共享路径。
:::

## 代码与延伸阅读

- [本课的 Python 练习](https://github.com/adamw199112/AI_infra/blob/main/examples/lessons/103_gpu_sharing.py) · 只需 Python 3.10 或更高版本
- [Kubernetes 扩展资源的声明和计量](https://kubernetes.io/docs/concepts/configuration/manage-resources-containers/) 和 [NVIDIA 设备插件 v0.17.1 的共享选项](https://github.com/NVIDIA/k8s-device-plugin/blob/v0.17.1/README.md#shared-access-to-gpus)
- [NVIDIA MIG 实例与切片](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/latest/concepts.html)、[支持的设备规格](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/latest/supported-mig-profiles.html) 和 [Kubernetes 中的 MIG 策略](https://docs.nvidia.com/datacenter/cloud-native/kubernetes/latest/index.html)
- [NVIDIA GPU Operator 的时间切片说明](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/gpu-sharing.html) 和 [CUDA MPS 资源限制与错误处理](https://docs.nvidia.com/deploy/mps/latest/when-to-use-mps.html)
