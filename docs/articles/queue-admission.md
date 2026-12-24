---
view: article
order: 106
title: Kueue 已经预留配额，为什么训练还没启动？
description: 沿 LocalQueue、ClusterQueue 和 ResourceFlavor 追踪一份三卡作业，从 Workload 条件和 Pod 事件辨认配额预留、准入检查、放置失败与超时重排。
section: gang
level: 实战
minutes: 16
---

> 先读 [第 105 课 · 成组调度](./gang-admission.md) 和 [第 53 课 · 排查 Pod Pending](./gpu-scheduling.md)

一份训练作业需要三个单卡 Pod。队列管理员能看到这份作业已经预留了三张 GPU 的配额，训练团队却连一个 Pod 都找不到。稍后出现了三个 Pod，其中两个已经就绪，最后一个一直等不到节点。该找谁排查？

先把进度分成四个问题。**队列有没有为作业记下资源额度？额外检查有没有通过？每个 Pod 有没有分到节点？训练进程有没有真正开始推进？** 每个问题都需要不同的证据。

## 一份 Job 怎么进入队列

假设集群已安装 Kueue，并配置了对 Kubernetes `batch/v1` Job 的管理。沿用上一课三个单卡 worker 的需求，三者都要到齐。下文假定不允许部分准入，没有跨队列借用、抢占或拓扑感知分配。训练程序自行处理 rank 和通信初始化。

|对象|本例名称|负责什么|
|---|---|---|
|LocalQueue|`team-a` 命名空间里的 `train`|本命名空间提交作业的入口，指向一个 ClusterQueue|
|ClusterQueue|`training-pool`|管理可用资源类别、各类资源的额度、队列策略和适用的准入检查|
|ResourceFlavor|`gpu-a`|描述一类资源，可通过节点标签等属性关联一组节点|
|Workload|由作业集成创建|记录这一份作业的资源需求、队列归属和准入状态|

例如 Job 在 `metadata.labels` 里设置 `kueue.x-k8s.io/queue-name: train`。在这个场景中，Kueue 的 Job 集成让作业先保持挂起，并生成对应的 Workload。查看它的 `spec.queueName` 可以找到 LocalQueue，再沿 LocalQueue 的 `spec.clusterQueue` 找到集群级队列。提交者通常无需再手工创建一份 Workload。

```mermaid
graph TD
    A[作业提交到本地队列] --> B[集群队列为工作负载预留配额]
    B --> C[适用的准入检查通过]
    C --> D[作业获准执行并解除挂起]
    D --> E[调度器逐个寻找节点]
    E --> F[检查各个 Pod 是否就绪]
    F --> G[核对训练进程组和步数]
```

图中采用普通逐 Pod 调度。准入之后还可以配置支持成组放置的调度器，是否启用要看集群。Kueue 的队列决策和上一课的成组放置发生在不同环节。

## 算一次配额预留

Workload 用 `spec.podSets` 描述同一类 Pod 的模板和数量。这里有一个名为 `main` 的 PodSet，包含三个相同的 Pod。每个 Pod 的有效请求为 1 张 GPU、4 个 CPU、16 GiB 内存。作业合计需要 3 张 GPU、12 个 CPU 和 48 GiB 内存。

假设 CPU 和内存额度足够，只有 `gpu-a` 这一类 GPU 可以满足本作业。ClusterQueue 对这个类别的 `nvidia.com/gpu` 设置了 `nominalQuota: 8`。

|时刻|其他作业已预留|本作业已预留|剩余额度|发生了什么|
|---|---:|---:|---:|---|
|第 0 秒|6|0|2|还差一个额度，无法整组预留|
|第 12 秒，旧作业释放后|5|0|3|本作业排在前面，资源条件满足|
|第 12 秒，本作业预留后|5|3|0|等待额外准入检查|

这三行仅统计同一类 GPU 的队列额度，正在运行的作业所用额度已经包含在预留量里。**不要再把运行中的用量从余额中扣第二遍。**

假设 `gpu-a` 的 `spec.nodeLabels` 指定了某个 GPU 型号标签。Kueue 可以把相应选择条件带入作业的 Pod 模板。此时配额扣了三张，但没有凭这一步为三个 Pod 各绑定一台节点，也没有指定具体的 GPU 编号。若符合标签的节点少了一台，队列账面额度和当下可放置的物理资源就可能不同。

## 看懂一份还没有 Pod 的状态

下面是第 20 秒的教学快照，仅保留相关字段。检查项 `capacity-check` 是示例名称，表示管理员在 ClusterQueue 关联的一项外部容量检查。实际安装的检查项和控制器以集群配置为准。

```yaml
status:
  admission:
    clusterQueue: training-pool
    podSetAssignments:
      - name: main
        count: 3
        flavors:
          nvidia.com/gpu: gpu-a
        resourceUsage:
          nvidia.com/gpu: "3"
  conditions:
    - type: QuotaReserved
      status: "True"
    - type: Admitted
      status: "False"
  admissionChecks:
    - name: capacity-check
      state: Pending
```

先看 `QuotaReserved=True`，再看 `status.admission.podSetAssignments`。这里 `count` 是 Pod 数，`resourceUsage` 是这组 Pod 的合计资源量。两者刚好都是 3，若每个 Pod 请求两张卡，三份的合计用量就是 6。

容易看错的是 `status.admission` 这个字段。它已经记录了配额分配，仍须查看 `Admitted` 条件才能确认准入。此刻唯一的检查仍为 `Pending`，被管理的 Job 可以继续挂起。还没有 Pod，也就无从查看它们的调度失败事件。

AdmissionCheck 描述要运行的检查和负责它的控制器。每份 Workload 的检查结果记录在 `status.admissionChecks`。已预留配额后，适用的检查都要达到 `Ready` 才能通过这一关。若某一项停在 `Pending`，优先读它的 `message` 和检查控制器的事件。`Retry` 表示需要退避重试，`Rejected` 则可能使 Workload 停用。这两种情况都应检查预留是否已释放。

## 准入后，沿着具体的 Pod 找证据

第 35 秒，容量检查通过，Workload 变为 `Admitted=True`。Job 集成解除挂起，Job 控制器开始创建 Pod。到第 75 秒，两个 Pod 已经 Ready，第三个没有节点，事件中出现 `FailedScheduling`。

假设调查发现，第三个 Pod 能接受的节点中，有两台已无可用 GPU，另一台有它不能容忍的维护污点。此时提高 ClusterQueue 的额度，仍然无法让第三个 Pod 获得一张可用卡。应核查候选节点的实际请求量、标签和维护状态。若第三个 Pod 已经有了节点，事件显示 `ImagePullBackOff`，排查方向就要换成镜像地址、凭证和拉取事件。

在有读取权限的环境中，可以按下面的顺序查看对象。这里用 `train-a` 作为 Job 名，替换成实际名称。先列出 Workload，结合 `metadata.ownerReferences` 核对所属 Job 和 UID，再把命令中的 `job-train-a-example` 替换成查到的 Workload 名。

```bash
kubectl -n team-a get job.batch train-a -o yaml
kubectl -n team-a get localqueue.kueue.x-k8s.io train -o yaml
kubectl -n team-a get workloads.kueue.x-k8s.io
kubectl -n team-a get workload.kueue.x-k8s.io job-train-a-example -o yaml
kubectl -n team-a get pods -l batch.kubernetes.io/job-name=train-a -o wide
kubectl -n team-a describe pods -l batch.kubernetes.io/job-name=train-a
```

有集群对象读取权限时，再查 `kubectl get clusterqueue.kueue.x-k8s.io training-pool -o yaml` 和 `kubectl get resourceflavor.kueue.x-k8s.io gpu-a -o yaml`。如果 Workload 的条件缺失或尚未更新，结合事件、条件的 `reason`、`message` 和 `lastTransitionTime` 判断，避免把缺少记录直接读成失败。

## 等待全部就绪和整组放置有什么区别

假设管理员启用了 `waitForPodsReady`，首次就绪超时设为 90 秒，允许退避后重新排队。三名 worker 都必须持续协作，本例在等待期间没有 Pod 提前完成。

计时从**本轮准入**开始。第 35 秒准入，首次就绪的时间界限就是第 $35+90=125$ 秒。第 75 秒还剩 50 秒。第 12 到 35 秒的检查等待没有占用这 90 秒。

- 上一课的整组放置在初次调度决策时检查最低成员数，尽量避免只绑定一部分成员。
- `waitForPodsReady` 观察准入之后的启动结果。等待期间可以已有两个 Pod 运行。若超时仍未齐备，Kueue 可以驱逐 Workload，挂起对应的 Job，等待资源释放，再按策略退避重排。
- 控制器异步执行这些动作。到达时间界限后，要确认 `Evicted=True` 及原因 `PodsReadyTimeout`，再检查 Pod 是否退出、配额是否归还，以及 `status.requeueState` 中的计数和下次重排时间。达到配置的重试上限后，作业可能停用。重排也不保证立即重新准入。

若全部 Pod 曾经就绪，之后又有成员失效，应另看恢复等待设置 `recoveryTimeout`。即使所有容器通过了就绪检查，也要检查训练日志中的成员数、第一步是否完成和后续步数是否增长。就绪探针未必覆盖进程组初始化。

## 实验 · 从快照判断下一步查哪里

下面把同一轮启动中的观测简化为相对秒数、本作业是否已预留、检查状态、准入时刻、已就绪数和驱逐原因。第 125 秒故意只记录超时，第 128 秒才看到驱逐条件。最后一行假定旧 Pod 和预留都已清理。程序只解读这组教学记录，不连接集群。

```python
def inspect(t, reserved, check, admitted_at, ready, eviction):
    if eviction:
        return f"evicted: {eviction}"
    if not reserved:
        return "check quota and queue"
    if check != "Ready":
        return f"check: {check}"
    if admitted_at is None:
        return "check admission condition"
    if ready == 3:
        return "check training progress"
    left = admitted_at + 90 - t
    if left <= 0:
        return "deadline reached, verify eviction"
    return f"ready={ready}/3, left={left}s"

snapshots = [
    (0, False, None, None, 0, None),
    (20, True, "Pending", None, 0, None),
    (35, True, "Ready", 35, 0, None),
    (75, True, "Ready", 35, 2, None),
    (125, True, "Ready", 35, 2, None),
    (128, False, None, None, 0, "PodsReadyTimeout"),
]
for row in snapshots:
    print(row[0], inspect(*row))
assert inspect(*snapshots[3]) == "ready=2/3, left=50s"
assert inspect(120, True, "Ready", 35, 3, None) == "check training progress"
```

```text
0 check quota and queue
20 check: Pending
35 ready=0/3, left=90s
75 ready=2/3, left=50s
125 deadline reached, verify eviction
128 evicted: PodsReadyTimeout
```

第 20 秒和第 75 秒都没能训练，应该查的对象却已经从检查控制器变成了具体 Pod。若同一配置反复在第 125 秒附近超时，先拿到多轮失败证据。反复出现同一条不可调度事件，和每次都只差几秒完成首次镜像拉取，需要不同的处理办法。

如果多个团队都想使用这个资源池，谁可以先拿到配额，谁能借用别人暂时不用的额度？[下一课](./tenant-quota.md)继续讨论这些规则。

## 自测

::: details 配额为 8，其他作业共预留 5，其中有 4 已经运行。三卡新作业在额度上放得下吗？
在本课不借用、无其他限制的假设下可以。其他作业的 5 个预留额度已包括运行中的 4 个，剩余 3 个刚好够用。它们对应的节点是否真的可用，还要看调度结果。
:::

::: details 一个作业第 10 秒预留，第 70 秒准入，首次就绪超时设为 90 秒。第 110 秒仍有一个 Pod 没启动，能认定已经被驱逐吗？
还不能。首次就绪的时间界限是第 160 秒，当前还剩 50 秒。先查 Pod 是否已绑定和最近事件。即使稍后到达第 160 秒，也要读取 Workload 的驱逐条件和原因，核对控制器实际执行的动作。
:::

## 代码与延伸阅读

- [第 106 课标准库练习](https://github.com/adamw199112/AI_infra/blob/main/examples/lessons/106_queue_admission.py)
- [第十期集群调度实验运行说明](https://github.com/adamw199112/AI_infra/blob/main/examples/README.md#第十期集群调度实验)
- Kueue 的 [LocalQueue](https://kueue.sigs.k8s.io/docs/concepts/local_queue/)、[ClusterQueue](https://kueue.sigs.k8s.io/docs/concepts/cluster_queue/) 和 [ResourceFlavor](https://kueue.sigs.k8s.io/docs/concepts/resource_flavor/)
- [Kueue Workload 的资源请求和重排状态](https://kueue.sigs.k8s.io/docs/concepts/workload/)
- [Kueue AdmissionCheck 状态与后续动作](https://kueue.sigs.k8s.io/docs/concepts/admission_check/)
- [Kueue 等待全部 Pod 就绪与超时设置](https://kueue.sigs.k8s.io/docs/tasks/manage/setup_wait_for_pods_ready/)
- [Kueue 官方 Job 排查示例](https://kueue.sigs.k8s.io/docs/tasks/troubleshooting/troubleshooting_jobs/)
