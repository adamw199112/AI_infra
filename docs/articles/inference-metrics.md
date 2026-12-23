---
view: article
order: 55
title: 首字变慢，怎样从客户端查到 vLLM 队列？
description: 对齐客户端与引擎的计时边界，用 PromQL 区分当前积压、已经历的等待和生成阶段的卡顿。
section: observability
level: 进阶
minutes: 13
---

> 先读 [第 13 课 · 如何读懂一份 LLM 性能测试报告？](./benchmark-report.md)、[第 16 课 · 如何科学地对大模型进行压测？](./load-testing.md) 和 [第 51 课 · 八张 GPU 怎么分给推理服务？](./serving-parallel.md)

两个副本 A、B 各用两张 GPU，运行同一模型。下面用一批构造的记录练习排查。一个观测窗口里，100 条原始请求有 96 条成功、4 条失败。有人反映 B 要等两秒才出第一个字，但点开面板时队列长度已经是零。怎样判断刚刚有没有发生排队？

## 先找到每个时钟的起点

```mermaid
graph LR
    A[客户端发送] --> B[引擎入队] --> C[首次调度]
    C --> D[引擎首枚输出] --> E[客户端首段内容] --> F[客户端末段内容]
```

客户端用同一个单调时钟记录发送时刻 s、首段有效内容到达时刻 f、末段有效内容到达时刻 e。忽略空事件、仅声明角色的消息和最终用量报告。假设能取得输出 Token 数 n，并且首段恰好含一枚 Token，则

$$
\mathrm{TTFT}=f-s,\qquad \mathrm{TPOT}=\frac{e-f}{n-1}\quad(n>1)
$$

TTFT 衡量用户等第一段内容的时间，TPOT 衡量该请求此后平均每枚用时。若网关把多个 Token 合并推送，单个事件间隔不能还原引擎中每一步的耗时。另记界面最长停顿，能发现被均值掩盖的卡顿。

以下采用 **vLLM 0.11.2 的 V1 引擎**。服务端的排队时间从首次入队到首次调度，预填充时间从首次调度到产出第一枚，期间若被抢占也会计入。引擎侧 TTFT 还有自己的请求到达和输出观测边界。客户端还要经历网络、网关和流式传输。用请求标识匹配两边的记录，在各自时钟内算持续时间，避免跨主机直接相减。

## 打开指标端点，先看类型

在自己部署的服务上查看 `/metrics`，核对版本、`# TYPE`、单位与标签。下面的名字来自该版 vLLM。每个副本内部使用两张卡分片推理，面向请求的观测只采集一份，避免同一请求按 GPU 数重复计数。

|类型|实际指标|回答的问题|
|---|---|---|
|Gauge 当前值|`vllm:num_requests_waiting`|采集时刻有多少请求在等|
|Counter 累计计数|`vllm:generation_tokens_total`|累计处理了多少生成 Token|
|Histogram 直方图|`vllm:request_queue_time_seconds`|请求经历了多长的排队|
|Histogram 直方图|`vllm:request_prefill_time_seconds`|调度到首枚输出用了多久|
|Histogram 直方图|`vllm:time_to_first_token_seconds`|服务侧何时看到首枚输出|
|Histogram 直方图|`vllm:inter_token_latency_seconds`|相邻输出之间的间隔如何分布|
|Histogram 直方图|`vllm:request_time_per_output_token_seconds`|按请求计算的平均每枚用时如何分布|

长回答会贡献更多间隔，但每个完成的请求只贡献一条请求级 TPOT。这个版本在生成数不超过一枚时会将请求级平均值记为 0。本课客户端把这种样本标为无可用间隔，两边直接求均值会有差异。还可能看到旧名 `vllm:time_per_output_token_seconds`，它已被标为弃用，不能与新的间隔指标相加。

## 用三条 PromQL 查询核对同一时段

假设 Prometheus 抓取任务叫 `vllm`，每个副本只有一个抓取目标，`instance` 可以区分 A、B，只有一个模型。把三段查询分别放进同一张时间轴上的三个面板。若部署了多个模型或多个引擎，先核对实际标签和汇总范围。

第一条直接显示等待数量。Gauge 可升可降，在两次抓取之间出现又消失的积压可能没有留下采样点。

```text
sum by (instance) (vllm:num_requests_waiting{job="vllm"})
```

第二条算最近五分钟平均每秒生成多少 Token。累计计数可能随进程重启而重置，对每条原始序列先求 `rate` 再汇总，才能按序列处理重置。

```text
sum by (instance) (rate(vllm:generation_tokens_total{job="vllm"}[5m]))
```

第三条估算每个副本最近五分钟记录的平均排队秒数。经典直方图的 `_sum` 记录所有观测的和，`_count` 记录观测次数。此处时长非负，两者都能用计数器速率计算。

```text
sum by (instance) (rate(vllm:request_queue_time_seconds_sum{job="vllm"}[5m]))
/
sum by (instance) (rate(vllm:request_queue_time_seconds_count{job="vllm"}[5m]))
```

把第三条查询上下两处的 `request_queue_time_seconds` 同时替换为 `request_prefill_time_seconds`，就能观察预填充均值。窗口内没有新增观测时均值无定义，保留缺数据状态。队列耗时在请求结束时才上报，仍被堵住的请求可能还没进入直方图。因此要同时看等待数量。

## 实验 · 把四条慢快不同的记录放回时间轴

下面从这批教学数据的 96 个成功请求中选取四条，单位为毫秒。前三个时间戳来自客户端，最后两个时长取自同一请求的服务端追踪。Prometheus 聚合指标本身无法恢复单个请求的时间线。

```python
# replica, send, first, last, tokens, queue_ms, prefill_ms
rows = [("A", 100, 310, 510, 5, 20, 150),
        ("A", 200, 1130, 1130, 1, 30, 850),
        ("B", 300, 1620, 1820, 5, 1100, 160),
        ("B", 400, 2750, 3350, 5, 120, 180)]
result = []
for replica, s, f, e, n, queue, prefill in rows:
    ttft = f - s
    tpot = (e - f) / (n - 1) if n > 1 else None
    gap = ttft - queue - prefill
    result.append((ttft, tpot, gap))
    print(replica, ttft, tpot, gap)
assert result == [(210, 50, 40), (930, None, 50),
                  (1320, 50, 60), (2350, 150, 2050)]
```

第一条和第三条的 TPOT 都是 50 ms，预填充只差 10 ms，排队却相差 1,080 ms。先核对 B 的到达速率、正在运行的长请求和路由偏斜。第二条只有一枚输出，预填充占了 850 ms，可以按提示长度和前缀命中情况拆组复查。

第四条从首字等待里扣除排队和预填充后，仍有 2,050 ms 未解释。这个差额可能包含入队前处理、网关缓冲和传输等多段时间。可以在同一负载下对比直连与经过网关的流式时间戳，同时核对引擎的生成间隔。单凭差额无法指认网络故障。

## 从诊断走向用户体验

单条追踪适合定位某次延迟，不能用四条挑选出的记录推断全站比例。客户端应为每条原始请求记录最终结果，重试次数另计。请求标识留在日志或追踪中，避免给 Prometheus 的每个请求单独创建一组时间序列。下一课将把成功请求的首字分布与 4 条失败记录放在一起。

[打开延迟实验，比较成功请求和全部请求的达标率 →](../labs/slo.md)

## 自测

**基础题** 现在等待数量为零，最近五分钟平均排队 0.8 秒，两个面板是否矛盾？

::: details 查看推导
当前积压可能已经清空，刚刚结束的请求仍会在统计窗口中贡献排队时间。检查同一时段的等待数量曲线、抓取间隔和完成数。
:::

**进阶题** 可以用客户端 TTFT 的 p95 减去引擎排队的 p95，求预填充的 p95 吗？

::: details 查看解法
两个分位点可能来自不同请求，两端记录的时段和样本集合也可能不同。即使对齐单条请求，剩余时间还包含其他环节。应直接统计预填充时长，或先匹配逐请求追踪，再计算目标阶段的分位数。
:::

## 代码与延伸阅读

- [本课的 Python 练习](https://github.com/adamw199112/AI_infra/blob/main/examples/lessons/55_inference_metrics.py) · 只需 Python 3.10 或更高版本
- [vLLM 0.11.2 的指标设计](https://docs.vllm.ai/en/v0.11.2/design/metrics/)
- [V1 的请求计时实现](https://docs.vllm.ai/en/v0.11.2/api/vllm/v1/metrics/stats/)
- [V1 的指标注册与记录](https://docs.vllm.ai/en/v0.11.2/api/vllm/v1/metrics/loggers/)
- [Prometheus 指标类型](https://prometheus.io/docs/concepts/metric_types/)
- [PromQL 函数与计数器重置](https://prometheus.io/docs/prometheus/latest/querying/functions/)
