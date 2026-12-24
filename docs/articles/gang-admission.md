---
view: article
order: 105
title: 四张 GPU 都分出去了，为什么两个作业都练不起来？
description: 逐卡回放两个固定成员作业争抢四张 GPU 的过程，再把成组调度的最低 Pod 数换算成训练需要的进程数。
section: gang
level: 进阶
minutes: 14
---

> 先读 [第 104 课 · 拓扑与放置](./topology-placement.md) 和 [第 53 课 · GPU 资源与 Pod 调度](./gpu-scheduling.md)

两个团队各提交了一份三卡训练作业。几分钟后，两个团队都看到两个 worker 已经启动、第三个仍在等待。四张 GPU 全部分配出去了，训练日志却都停在建立进程组的地方。还差几张卡才能让**至少一个作业**开始训练？

如果保持现有分配，再来一张卡就够了。如果可以重新安排最初的分配，原有四张卡已经够一份作业启动。差别在于调度器作出决定时，是逐个考虑 Pod，还是同时考虑一组必须协作的 Pod。

## 把每张卡的去向写出来

设作业 A 和 B 都需要三个固定成员。一个 worker 占一个 Pod，申请一张独占 GPU，运行一个训练进程。每个作业都设置 `WORLD_SIZE=3`，缺任意一个进程就无法完成本组初始化。A 的进程不能去补 B 的空位。

暂时忽略节点差异、网络拓扑和其他资源。六个 Pod 的考察顺序是 A1、B1、A2、B2、A3、B3。这里用 A1 表示 A 的第一个 worker，后缀只表示考察顺序。

|考察到的 Pod|A 已分到|B 已分到|剩余 GPU|凑齐的作业|
|---|---:|---:|---:|---|
|A1|1|0|3|无|
|B1|1|1|2|无|
|A2|2|1|1|无|
|B2|2|2|0|无|
|A3、B3 都无卡可分|2|2|0|无|

若已分配的 Pod 一直占卡等同伴，没有超时退出、扩容、抢占或其他释放动作，两个作业都会停在这里。真实训练程序可能在等待超时后失败重启，重试时也可能再次遇到相同的分配。

## 把最低成员数放在分配决策之前

在这里，**成组调度（Gang Scheduling）** 要求先找到能满足最低成员数的放置方案，再允许这组 Pod 占用相应资源。固定三名成员的作业把门槛设为三。先考察 A，四张空卡能放下三个 worker，给 A 留出三张。再考察 B，剩一张放不下三名成员，本轮给 B 零张。

```mermaid
graph TD
    A[取出一份作业] --> B{本轮能放下全部必需成员吗}
    B -->|能| C[整组分配并扣减空闲卡]
    B -->|不能| D[本轮不给该作业分卡]
    C --> E[继续考察下一份作业]
    D --> E
```

打开[成组调度实验](../labs/gang.md)，保留默认的四张卡、两个三人组。把四张卡分成三类来核对结果。

|策略|完整作业数|分给完整组的卡|分给不完整组的卡|空闲卡|
|---|---:|---:|---:|---:|
|逐 Pod 持有|0|0|4|0|
|整组分配|1|3|0|1|

两行后三列的和都是 4。第一行的资源分配比例高达 100%，能凑齐的作业却是零。第二行剩余的一张卡仍可用于别的单卡任务。这里的「完整」只表示所需成员都分到了卡，真正开训还要通过启动、通信和数据检查。

## 实验 · 排在前面的大作业放不下怎么办

Python 练习和网页只看初始一轮。给定 2 到 8 张同质空闲卡，A、B 各需 2 到 4 个 worker。逐 Pod 时交替考察两组，较小的组没有更多成员后就跳过它。整组时优先考察 A，若 A 放不下，仍继续考察 B。两种策略都不主动回收已分出的卡。

```python
def allocate(gpus, a, b, gang):
    need = {"A": a, "B": b}
    held = {"A": 0, "B": 0}
    free = gpus
    if gang:
        for job, count in need.items():
            if count <= free:
                held[job] = count
                free -= count
    else:
        for i in range(1, max(a, b) + 1):
            for job, count in need.items():
                if i <= count and free > 0:
                    held[job] += 1
                    free -= 1

    complete = [job for job in need if held[job] == need[job]]
    partial = sum(held[job] for job in need if job not in complete)
    assert free + partial + sum(need[job] for job in complete) == gpus
    return "+".join(complete) or "-", free, partial

for case in [(4, 3, 3), (5, 3, 3), (3, 4, 2), (6, 3, 3)]:
    print(case, allocate(*case, False), allocate(*case, True))
assert allocate(4, 3, 3, False) == ("-", 0, 4)
assert allocate(3, 4, 2, True) == ("B", 1, 0)
assert allocate(8, 2, 2, True) == ("A+B", 4, 0)
```

每行先给出输入 `(空闲 GPU, A 需要, B 需要)`，接着是逐 Pod 和整组两种结果。结果依次表示凑齐的作业、空闲卡数、已分给不完整组的卡数。短横线表示没有作业凑齐。

```text
(4, 3, 3) ('-', 0, 4) ('A', 1, 0)
(5, 3, 3) ('A', 0, 2) ('A', 2, 0)
(3, 4, 2) ('-', 0, 3) ('B', 1, 0)
(6, 3, 3) ('A+B', 0, 0) ('A+B', 0, 0)
```

第二行两种方法都能启动 A。区别在于 B 先占两张卡等待，还是让这两张卡保持可分配。第三行中，A 要四张卡，当前总共只有三张。若严格要求 A 获得资源后才能考察 B，三张卡会全部闲着。本例允许 B 先走，因而有一份作业凑齐。

同样的规则放到长时间运行的集群，若小作业不断插入，大作业可能一直凑不齐卡。**要不要跳过队首**和**一份作业至少要凑齐多少成员**是两个独立的策略选择。网页没有模拟排队时长和未来资源释放，也没有求长期最优解。

## 从训练进程数推回 Pod 数

训练框架里的 world size 统计同一个进程组中的进程数。调度器看到的通常是 Pod 和它们的资源请求。若每个 worker Pod 启动 $r$ 个进程，所有训练进程都来自这 $n$ 个同构 Pod，那么

$$
\text{WORLD\_SIZE}=n\times r
$$

|训练方式|每个 worker Pod 的进程数|必须到齐的 worker Pod|训练进程总数|
|---|---:|---:|---:|
|三张单卡分给三个 Pod|1|3|3|
|两台机器各放一个四卡 Pod，每卡一进程|4|2|8|
|四个双卡 Pod，每卡一进程|2|4|8|

后两行都需要八个进程，但最低 worker Pod 数分别是 2 和 4。若还需要一个单独的启动器 Pod，它不参与训练进程组，却可能也属于同一调度组。要检查组内到底有哪些角色、哪些必须到场，以及调度策略能否保证这些角色齐备。只看 Pod 总数可能漏掉关键角色。

## Kubernetes 和 Volcano 要看哪些字段

普通的逐 Pod 调度不会从容器的 `WORLD_SIZE` 环境变量推断出组关系。下列机制使用不同的 API，核对集群实际安装和启用的那一种。

|对象|关注的字段|如何理解|
|---|---|---|
|Volcano Job|`spec.minAvailable`|作业要求达到的最低可用 Pod 数。结合任务副本数、实际生成的调度组和 gang 插件检查|
|Volcano PodGroup|`spec.minMember`|该组调度要求的最低成员数。还要核对 `minResources` 等约束|
|支持原生成组调度的 Kubernetes PodGroup|gang 策略中的 `minCount`|适用的 PodGroup API、特性开关和调度插件随版本而异，先确认目标集群支持|

例如，一个只含三个必需 worker 的 Volcano Job，可以检查下面这些字段。这是 `batch.volcano.sh` 组下 Job 的片段，省略了 Pod 模板、设备请求与训练入口。

```yaml
spec:
  schedulerName: volcano
  minAvailable: 3
  tasks:
    - name: worker
      replicas: 3
```

如果把 `minAvailable` 改为 2，就降低了作业级门槛。即使其他约束也允许两名成员先启动，训练程序仍会等待第三个进程。要支持更小的训练组，训练框架还需能协商成员、调整数据分片并处理成员变化。不能靠修改一个调度参数实现弹性训练。

调度阶段的整组决定也无法让容器在同一毫秒启动。某个节点可能拉取镜像失败，已运行的 Pod 还可能被驱逐。排查时先查实际调度组和每个 Pod 的绑定状态，再从各训练进程的启动日志核对 rank、world size 和集合通信初始化结果。

另外，Slurm 文档也使用 Gang Scheduling 这个名称，描述的是对共享资源上的作业进行时间片轮转、挂起和恢复。本课讨论的是 Kubernetes 场景下成组进入调度的门槛，没有模拟时间片轮转。

[下一课](./queue-admission.md)继续追踪另一种常见情况。作业已经在队列中拿到整组配额，仍有一个 Pod 没有启动。

## 自测

::: details 有四张空闲卡，A 要两张，B 要四张。两种策略各能凑齐谁？
逐 Pod 依次分给 A1、B1、A2、B2，只有 A 凑齐，B 持有两张。整组时 A 先拿两张，剩余两张无法满足 B，仍只有 A 凑齐，但还有两张空闲。
:::

::: details 训练需要八个进程，两个四卡 worker Pod 各启动四个进程。把只有这两个成员的组设成至少八个 Pod 会怎样？
组里最多只有两个 Pod，八个成员的门槛无法达到。应按两个必需 worker Pod 核对调度门槛，训练侧仍然需要八个进程。还要确认每个 Pod 都能在同一个节点上获得四张卡。
:::

## 代码与延伸阅读

- [第 105 课标准库练习](https://github.com/adamw199112/AI_infra/blob/main/examples/lessons/105_gang_admission.py)
- [Volcano Job 的任务与 minAvailable](https://volcano.sh/docs/concepts/volcanojob/)
- [Volcano PodGroup 的最低成员数与资源要求](https://volcano.sh/docs/concepts/podgroup/)
- [Kubernetes 原生成组调度的适用条件](https://kubernetes.io/docs/concepts/scheduling-eviction/gang-scheduling/)
- [Slurm 的时间片调度机制](https://slurm.schedmd.com/gang_scheduling.html)
