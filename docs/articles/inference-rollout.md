---
view: article
order: 54
title: 没有空闲 GPU，推理服务怎样滚动发布？
description: 在八张 GPU 上推演三个和四个副本的升级过程，区分启动、就绪与存活探针，给流式请求留出下线时间。
section: kubernetes
level: 进阶
minutes: 14
---

> 先读 [第 53 课 · 集群还空着两张 GPU，为什么 Pod 一直 Pending？](./gpu-scheduling.md) 和 [第 16 课 · 如何科学地对大模型进行压测？](./load-testing.md)

服务升级后，新 Pod 已经 Running，旧 Pod 能下线了吗？如果新进程还在加载模型，让旧副本立刻退出会降低可服务容量。反过来，如果所有 GPU 都被旧版本占着，坚持等新副本接流量再下线，发布可能一直停在第一步。

## 先把三种健康信号分开

```mermaid
graph LR
    A[启动容器] --> B[加载权重和预热] --> C[允许接收请求] --> D[停止接单] --> E[完成在途请求后退出]
```

|探针|要回答的问题|连续失败达到阈值后的行为|
|---|---|---|
|`startupProbe`|初始化是否完成？|kubelet 终止容器，按重启策略处理|
|`readinessProbe`|现在可以接新流量吗？|容器变为未就绪，Pod 通常会退出 Service 的正常流量候选集|
|`livenessProbe`|进程是否已失去自行恢复的能力？|kubelet 终止容器，按重启策略处理|

配置启动探针后，kubelet 会等它成功才开始执行另外两类探针。就绪检查失败本身不会让容器重启。对于 Deployment 管理的推理服务，启动或存活检查反复失败则可能让容器陷入重复加载模型的循环。

假设新副本从拿到设备到 Ready 需要 60 秒。可以先给启动探针设置 `periodSeconds: 5` 和 `failureThreshold: 24`，留出约 120 秒的检查窗口，再用实际冷启动的高分位耗时调整。这个窗口从容器启动后计算，Pod 在等待 GPU 或拉取镜像时还没有开始接受探测。

应用可以在权重加载、各个 TP 进程初始化和一次预热完成后报告启动成功。就绪检查再确认模型可服务且没有进入下线状态。存活检查应聚焦死锁、失去响应等故障。若仅因排队过长就判定进程死亡，重启会让本来已经吃紧的系统再少一个副本。

## 控制器能多建几个，能先撤几个

沿用两台各有四张独占 GPU 的节点。每个 Pod 在同一节点用两张卡，最多容纳四个副本。服务起初有两个 Ready 副本，每台一个。假设随后扩到三个，全部 Ready 后才更新镜像。以下是 Deployment 的 `spec` 片段。

```yaml
replicas: 3
minReadySeconds: 0
strategy:
  type: RollingUpdate
  rollingUpdate:
    maxSurge: 1
    maxUnavailable: 0
```

`maxSurge: 1` 允许滚动更新期间在期望副本数之上多建一个 Pod。`maxUnavailable: 0` 要求控制器在主动缩减旧版本时维持至少三个可用副本。这里使用整数。若使用百分比，额外副本数向上取整，允许不可用数向下取整。两项不能同时设为 0。

Deployment 判断可用性还会考虑 `minReadySeconds`。这里设为 0，假设 Ready 即可用。如果设为 15，新 Pod 需要持续就绪至少 15 秒，期间容器没有崩溃，才能计入可用副本。实际 GPU 资源消耗还要算上正在终止的 Pod，它们可能在退出期间继续占用设备。

## 两次发布为什么结果不同

当期望副本数为 3，旧副本分布为 A 两个、B 一个。B 剩下两张卡，新 Pod 可以启动。到第 60 秒，它就绪，控制器可以缩减一个旧副本。旧副本退出并释放设备之后，下一份新模型才能开始加载。

当期望副本数改为 4，且四个旧副本都 Ready 时，A 和 B 已满。控制器仍可以创建第五个 Pod，但它找不到可用的双卡节点。新副本一直不可用，控制器又不能主动把旧副本从四个降到三个。若资源和策略不变，等多久都没有进展。

|期望副本|额外名额|允许不可用|第一步|有意缩减时的可用副本下限|
|---:|---:|---:|---|---:|
|3|1|0|先启动一个新副本|3|
|4|1|0|新 Pod 等待 GPU|4|
|4|0|1|先下线一个旧副本|3|

## 实验 · 画出换完一轮需要多久

下面只模拟表格中的两种更新策略。每次替换一个副本，假设旧副本瞬间退出，控制器和调度器立即响应，空出的位置总能放入同规格新 Pod。程序记录每个新副本变为可用的时刻。现实中的下线、资源释放和调度等待会改变这些时间。

```python
slots = 2 * (4 // 2)
startup = 60

def rollout(desired, surge, unavailable, min_ready=0):
    assert (surge, unavailable) in [(1, 0), (0, 1)]
    assert 1 <= desired <= slots
    old, new, now = desired, 0, 0
    times = []
    while old:
        if not surge:
            old -= 1
        if old + new >= slots:
            return "Pending"
        assert old + new >= desired - unavailable
        now += startup + min_ready
        new += 1
        times.append(now)
        if surge:
            old -= 1
        assert old + new == desired
    return times

for case in [(3, 1, 0), (4, 1, 0), (4, 0, 1)]:
    print(case, rollout(*case))
assert rollout(3, 1, 0) == [60, 120, 180]
assert rollout(4, 1, 0) == "Pending"
assert rollout(4, 0, 1) == [60, 120, 180, 240]
assert rollout(3, 1, 0, min_ready=15)[-1] == 225
```

最后一条断言中，三次替换每次都多等 15 秒，最后一个副本从第 180 秒推迟到第 225 秒才计入可用。满载时把 `maxSurge` 从 1 调到 2 仍然不会多出物理设备。若 Deployment 报告 `ProgressDeadlineExceeded`，说明更新进度超时。这个状态本身不会触发自动回滚。

[打开 GPU 调度实验室，检查新副本能否放进同一节点 →](../labs/placement.md)

## 先确认少一个副本能否接住流量

如果业务必须保持四个可用副本，可以先增加一组满足放置条件的双卡资源，或协调其他工作负载释放同一节点上的两张卡。若能接受暂时降为三个副本，再考虑将 `maxSurge` 设为 0、`maxUnavailable` 设为 1。

假设按当前请求长度分布压测，单副本在满足延迟目标时能处理每秒 5 个请求。三个副本按理想均衡分流估算每秒能处理 15 个。若到达率为每秒 17 个，仅新副本加载的 60 秒里就可能积压约 $60\times(17-15)=120$ 个请求。此时应先降低流量、安排低峰发布或补足容量。真实吞吐还会受批处理和长短请求混合影响。

## 让已有的流式回答正常结束

Pod 开始终止时，端点状态更新与节点上的退出流程会并行推进。网关和长连接客户端可能还持有旧路由，摘掉就绪状态也不会自动等所有生成请求结束。要让推理服务支持主动排空，可以按下面的顺序设计应用行为。

1. 接到下线通知后，进入排空状态，让就绪检查失败，停止接收新推理任务。对仍到达的请求给出明确的重试信号，避免重复执行已开始的生成。
2. 让正在输出的请求继续运行，记录在途请求数和最老请求的时长。给过长请求设置明确的结束策略，保留最终日志和指标。
3. 请求结束后关闭工作进程，确认 GPU 已释放，再核对新副本的首字延迟、逐 Token 间隔和错误率。

若配置了 `preStop`，正常终止时 kubelet 会先执行这个钩子，再向容器进程发送停止信号，通常是 SIGTERM。`terminationGracePeriodSeconds` 的倒计时在钩子执行前就开始。假设钩子通知应用排空并等待 5 秒，随后最多再排空 40 秒、清理 5 秒，可先给 60 秒宽限期，留出 10 秒余量。超出期限仍未退出的进程可能被强制结束。上线前应在测试环境用跨越发布时间的长请求验证这个预算。

## 自测

**基础题** 新 Pod 已经 Running，启动探针还没成功。把存活探针的失败阈值调大，能让此时的启动检查多等一会儿吗？

::: details 查看推导
不能。配置启动探针后，在它成功前存活和就绪探针尚未执行。应先看启动探针的事件和应用初始化日志，再决定是否调整启动探针的检查周期和失败阈值。
:::

**进阶题** 四副本满载时选择先下线一个旧副本。假设它还要 25 秒才释放 GPU，新版本启动到 Ready 要 60 秒，另有 15 秒最短就绪要求。首个新副本最早何时计入可用？

::: details 查看解法
忽略调度等额外开销，25 秒后能拿到两张卡，第 85 秒 Ready，第 100 秒才计入可用。前 85 秒只有三个副本接新流量。把原来的 60 秒当成整个替换窗口会低估风险。
:::

## 代码与延伸阅读

- [本课的 Python 练习](https://github.com/adamw199112/AI_infra/blob/main/examples/lessons/54_inference_rollout.py) · 只需 Python 3.10 或更高版本
- [Kubernetes 的启动、就绪与存活探针](https://kubernetes.io/docs/concepts/workloads/pods/probes/)
- [Deployment 的滚动更新参数和进度状态](https://kubernetes.io/docs/concepts/workloads/controllers/deployment/)
- [Pod 的生命周期与终止流程](https://kubernetes.io/docs/concepts/workloads/pods/pod-lifecycle/)
- [Pod 下线时的端点状态示例](https://kubernetes.io/docs/tutorials/services/pods-and-endpoint-termination-flow/)
