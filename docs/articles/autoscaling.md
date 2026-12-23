---
view: article
order: 57
title: Kubernetes HPA 怎样把队列长度换成副本数？
description: 给推理服务配置外部队列指标，手算 AverageValue 的副本建议，再用吞吐上限和稳定窗口检查扩缩容决策。
section: autoscaling
level: 进阶
minutes: 14
---

> 先读 [第 16 课 · 如何科学地对大模型进行压测？](./load-testing.md) 和 [第 51 课 · 八张 GPU 怎么分给推理服务？](./serving-parallel.md)

队列里有 55 条请求，两个副本正在服务。你想让每个副本平均分担 20 条待处理请求。把 20 填进 Kubernetes 的水平自动扩缩器 HPA，选 `AverageValue` 或 `Value`，算出的建议可能分别是 3 个和 6 个副本。差别在哪一步？

## 先查集群能放下几个副本

```mermaid
graph LR
    A[共享队列] --> B[外部指标适配器]
    B --> C[控制器计算副本数]
    C --> D[调整部署的期望副本数]
    D --> E[新副本就绪后接单]
```

本例有两台机器，每台四张 GPU。假设已验证一个推理副本能装进同一台机器的两张卡，一个 Pod 运行一个副本。八张卡全部可用时，每台放两个，最多四个。如果两台机器各只剩一张空卡，就算全局空闲两张，也放不下一个新副本。

HPA 定期读取指标并更新目标工作负载的期望副本数。Deployment 创建的 Pod 还要经过调度、模型加载和就绪检查。排查时要分别读期望副本数、已创建 Pod 数和已就绪副本数。期望值到了 4，队列还可能由原来的两个副本处理。

## 队列长度和吞吐量是两种量

给每条请求相同的输入与输出长度，假设一个就绪副本每 30 秒最多完成 60 条，服务率为每秒 2 条。低谷每 30 秒到达 90 条，两个副本有余量。高峰每 30 秒到达 210 条，三个副本每轮还会积压 30 条，四个副本才有余量消化旧请求。这些数字用于教学。

若到达率为 $\lambda$，单副本服务率为 $\mu$，希望队列积压能逐步减少，持续负载下需要 $n\mu>\lambda$。等号只能在理想情况下收支平衡。四个副本最多每秒处理 8 条，若持续每秒到达 9 条，即使扩到上限，每分钟仍新增 60 条积压。

到达率表示单位时间新增多少任务，队列长度表示此刻还剩多少任务。一个刚清空的队列可能马上迎来高峰。只看队列，控制器要等高峰留下积压才有信号。

## 读懂一段 HPA 配置

假设已有名为 `inference` 的 Deployment，集群通过 `external.metrics.k8s.io` 提供 `inference_requests_waiting`。它实时反映共享队列里等待处理的请求总数，排除了已在执行的请求。这里的指标名和标签需要由监控系统及适配器提供，安装资源指标服务本身不会产生这项数据。

```yaml
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: inference-queue
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: inference
  minReplicas: 2
  maxReplicas: 4
  metrics:
    - type: External
      external:
        metric:
          name: inference_requests_waiting
          selector:
            matchLabels:
              queue: chat
        target:
          type: AverageValue
          averageValue: "20"
  behavior:
    scaleUp:
      policies:
        - type: Pods
          value: 1
          periodSeconds: 30
    scaleDown:
      stabilizationWindowSeconds: 120
```

`External` 指明数据来自外部指标 API。标签选择器若匹配多条时间序列，HPA 会使用它们的总和。两个独立分区各有 30 条和 25 条，合计 55 条。如果两个采集器都报告同一个全局值 55，求和会变成 110。先核对指标是否重复，再调门槛。

`AverageValue` 里的 20 是每副本目标积压。按每秒 2 条计算，若不再有新请求，每副本用约 10 秒可以处理这 20 条。这只是选择初始阈值的一种估算，无法保证每条请求在 10 秒内返回首字。

## 实验 · 同一读数为何有两种结果

设当前 $n$ 个副本都在运行且已就绪，期望副本数也为 $n$，指标新鲜且完整。先忽略容差、历史建议和变化速率限制。队列总长为 $Q$，每副本目标为 $T$，`AverageValue` 对应的原始建议为

$$
n_{\rm avg}=\left\lceil n\frac{Q/n}{T}\right\rceil
=\left\lceil\frac{Q}{T}\right\rceil
$$

若改成 `type: Value` 和 `value: "20"`，20 成为整条队列的目标值。此时直接比较 $Q$ 和 $T$，得到 $\lceil nQ/T\rceil$。下面打印两个原始值，以及只套用配置中上下限后的结果。

```python
from math import ceil

def proposals(queue, replicas=2, target=20):
    assert queue >= 0 and replicas > 0 and target > 0
    avg = ceil(queue / target)
    value = ceil(replicas * queue / target)
    bounded = [max(2, min(4, count)) for count in (avg, value)]
    return avg, value, *bounded

for queue in (0, 40, 42, 55, 110):
    print(queue, proposals(queue))
assert proposals(55) == (3, 6, 3, 4)
assert proposals(110)[0] == 6
assert proposals(0)[2] == 2
```

|总积压|每副本平均|AverageValue 原始建议|Value 原始建议|仅限制上下限后，依次为|
|---:|---:|---:|---:|---|
|0|0|0|0|2、2|
|40|20|2|4|2、4|
|42|21|3|5|3、4|
|55|27.5|3|6|3、4|
|110|55|6|11|4、4|

注意表中 42 条这一行。每副本 21 条与目标 20 条只差 5%。若使用默认 10% 容差，`AverageValue` 路径会跳过这次微小变化，保留两个副本。表格展示的是取整和限幅的算术，预测实际操作还要检查控制器的其他规则。

## 控制器为什么没有立刻执行建议

- **同步周期。** 控制器默认每 15 秒检查一次，实际周期可配置。监控采样和适配器缓存还会增加观测延迟。
- **扩容速率。** 上面的策略在 30 秒内最多增加一个副本。即使建议从 2 直接升到 4，首次也至多升到 3。这个 30 秒限制变化幅度，不改变控制器的检查周期。
- **缩容稳定窗口。** 示例取最近 120 秒的最高建议来抑制快速缩容。若当前有 4 个副本，窗口里仍有一次建议 4，最新建议降到 2 也会先保留 4。最高值过期后，再按剩余建议和变化策略判断。
- **多指标与缺失数据。** 配置多项指标时通常取最大的建议副本数。若某项读取失败，其余指标只建议缩容，控制器会跳过缩容。采集失败时不要给监控系统填一个假零。

回到高峰每轮 210 条的情景。即使现在队列只有 55 条，三个副本每轮也只能处理 180 条。部署前要同时看持续到达率和积压，并检查新副本多久能接单。

[打开冷启动与扩容回放，观察启动延迟对积压的影响 →](../labs/elasticity.md)

## 自测

**基础题** 已有 3 个就绪副本，三个采集器都上报同一个共享队列的总长 60。每副本目标为 20，若三条都被选中，原始建议是多少？

::: details 查看推导
求和得到 180，原始建议为 9，限幅后是 4。若只保留一份全局读数，原始建议为 60 除以 20，即 3。这里应先消除重复统计。
:::

**进阶题** 已有 4 个就绪副本，队列积压 90 条，接下来每 30 秒到达 210 条。按理想服务率，每轮结束时检查一次，多久能看到积压降为零？

::: details 查看解法
每轮最多完成 240 条，扣除新增量后净减少 30 条。保持四个副本约 90 秒，积压才会降到零。若提前缩到三个，每轮将净增加 30 条。缩容时还要检查持续输入与稳定窗口。
:::

## 代码与延伸阅读

- [本课的 Python 练习](https://github.com/adamw199112/AI_infra/blob/main/examples/lessons/57_autoscaling.py) · 只需 Python 3.10 或更高版本
- [Kubernetes HPA 算法、稳定窗口和变化策略](https://kubernetes.io/docs/tasks/run-application/horizontal-pod-autoscale/)
- [Kubernetes HPA 实操与外部队列指标示例](https://kubernetes.io/docs/tasks/run-application/horizontal-pod-autoscale-walkthrough/)
- [Kubernetes GPU 资源调度](https://kubernetes.io/docs/tasks/manage-gpus/scheduling-gpus/)
