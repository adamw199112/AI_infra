---
view: article
order: 56
title: 两个副本的 p95 怎么合并，首字延迟达标了吗？
description: 将互斥区间转换为累计桶，用直方图估计成功请求的 p95，再把失败和超时纳入全量达标率与错误预算。
section: observability
level: 进阶
minutes: 14
---

> 先读 [第 55 课 · 首字变慢，怎样从客户端查到 vLLM 队列？](./inference-metrics.md) 和 [第 13 课 · 如何读懂一份 LLM 性能测试报告？](./benchmark-report.md)

两个副本共结算 100 条原始请求，96 条成功、4 条失败。目标是「至少 95% 的原始请求最终成功，且在 1 秒以内收到第一段有效内容」。成功率有 96%，能宣布达标吗？还要找出成功却来得太晚的那部分请求。

## 先确定一次请求如何计数

```mermaid
graph LR
    A[原始请求] --> B[最终成功]
    A --> C[失败或超时]
    B --> D[首字按时]
    B --> E[首字超过时限]
    C --> F[计入错误预算]
    E --> F
```

把实际测得的达标比例称为服务水平指标 SLI，把希望达到的标准称为服务水平目标 SLO。本例按结算时间统计，包含这个窗口内取得最终结果的所有合格原始请求。两台服务副本各用两张卡，仍按原始请求计数。若内部重试，沿用首次发送时间，最终结果只结算一次。即便首段内容按时出现，随后流中断也算失败。

为了在一个时间窗口里比较相同人群，记录最终结果时再更新计数。对成功请求同时记录从客户端首次发送到首段有效内容的时间。失败的 4 条保留在总数里，成功延迟直方图里只有 96 条。实际服务还需为一直没有结束的请求设定截止时间，监控未结算的积压。

## 把互斥区间换成累计桶

下面是教学用的**客户端自定义直方图**。表中边界与计数只用于本例，部署时要检查实际指标的桶配置。A 和 B 使用相同边界，端点正好 1 秒的请求属于达标组。

|首字耗时区间|A 条数|B 条数|两者合计|不超过上界的累计数|
|---|---:|---:|---:|---:|
|0 至 0.25 秒，含两端|20|8|28|28|
|大于 0.25 至 0.5 秒|18|12|30|58|
|大于 0.5 至 1 秒|8|17|25|83|
|大于 1 至 2 秒|2|7|9|92|
|大于 2 秒|0|4|4|96|

前三个计数列按互斥区间统计，每条记录只落在一行。Prometheus 经典直方图的 `_bucket` 使用最右一列的累计口径，`le` 表示小于或等于。耗时 0.2 秒的请求会让五个累计桶各加一。可以跨副本相加同一个上界的数量，不能把同一副本不同上界的累计数相加求总量。最后的 `+Inf` 桶应与 `_count` 相同。

在 1 秒边界，A 有 46 条成功且按时，B 有 37 条。两者一共 83 条。仅看成功人群是 $83/96\approx86.46\%$，完整的用户达标率是 $83/100=83\%$。失败请求落在哪台副本尚不清楚，因此不能从这张表反推出各副本包含失败的达标率。

## p95 能从这张表读到多精确

按最近秩定义，96 个成功样本按耗时升序排列，第 $\lceil0.95\times96\rceil=92$ 个就是 p95。到 1 秒只有 83 个，到 2 秒有 92 个，故只能确定该值大于 1 秒且不超过 2 秒。

Prometheus 的 `histogram_quantile` 对经典直方图的有限桶使用线性插值。按桶内均匀分布估计，目标秩用 $0.95\times96=91.2$，在这一桶里越过了 9 个样本中的 8.2 个。

$$
\widehat{p95}=1+(2-1)\frac{91.2-83}{92-83}\approx1.911\ \text{秒}
$$

如果这 9 条实际上都集中在 1.01 秒附近，上面的估计就会偏高。想判断 1 秒是否达标，直接读取恰好以 1 秒结尾的桶就行。若业务门槛变为 1.5 秒，现有表只能确定有 83 至 92 条达标。可在下一次采集时增加 1.5 秒的桶，或从逐请求记录重算。

## 实验 · 用标准库复核仪表盘

```python
from itertools import accumulate
from math import ceil, inf, isclose

edges = [0.25, 0.5, 1, 2, inf]
a, b = [20, 18, 8, 2, 0], [8, 12, 17, 7, 4]
counts = list(accumulate(x + y for x, y in zip(a, b)))
assert counts == [28, 58, 83, 92, 96]

success = counts[-1]
rank = success * 0.95
i = next(i for i, c in enumerate(counts) if c >= rank)
assert 0 < i < len(edges) - 1
fraction = (rank - counts[i-1]) / (counts[i] - counts[i-1])
estimate = edges[i-1] + fraction * (edges[i] - edges[i-1])
print("rank", ceil(rank), "p95 estimate", round(estimate, 3))

failures, target = 4, 95
requests = success + failures
good = counts[edges.index(1)]
bad = requests - good
budget = requests * (100 - target) // 100
print("good", good, "of", requests, "budget left", budget - bad)
assert isclose(estimate, 1 + 8.2/9)
assert (good, bad, budget, budget - bad) == (83, 17, 5, -12)
```

这里的插值代码专门针对目标落在两个有限上界之间的情况。单独看 B，只有 44 条不超过 2 秒，最近秩的第 46 条落在开口的末桶。此时经典直方图的 `histogram_quantile` 返回次高桶的上界 2 秒，无法说明第 46 条真的只花了 2 秒。应为较慢请求补充更高的有限边界。

## 写出能跨副本汇总的 PromQL

假设所有目标使用同一套客户端埋点。自定义经典直方图 `lab_success_ttft_seconds` 只在请求成功时观测一次，计数器 `lab_requests_total` 对每个结算的原始请求加一。抓取任务 `llm-client` 只含本服务的记录，两项指标使用相同范围。这些名称和桶边界由教学示例定义，不能直接替换为 vLLM 的引擎指标。

下面估计最近 30 分钟成功样本的 p95。先对每条序列计算增速，按 `le` 汇总所有副本，再求分位数。直接平均副本 p95 会丢失各桶里的样本数量。

```text
histogram_quantile(0.95,
  sum by (le) (
    rate(lab_success_ttft_seconds_bucket{job="llm-client"}[30m])
  )
)
```

下一条查询返回 0 到 1 的比例，面板按百分比显示，目标设为 0.95。这里假设抓取后的 1 秒标签值为 `1.0`，使用前要核实实际的 `le` 文本。

```text
sum(increase(lab_success_ttft_seconds_bucket{job="llm-client",le="1.0"}[30m]))
/
sum(increase(lab_requests_total{job="llm-client"}[30m]))
```

启动时先注册并初始化各累计桶，使得全部请求都失败时也能读到达标数为零。若这段时间没有请求，比例无定义。采集缺失也需要单独提示。`increase` 会按抓取间隔向窗口边界外推，可能出现非整数。要对账到请求级别，可以回查同一时段的去重结算日志。

## 剩下多少错误预算

允许不达标的比例为 5%，100 条请求最多容忍 5 条。现在 13 条成功但首字过慢，加上 4 条失败，一共 17 条不达标。预算余额为 $5-17=-12$，即超出 12 条。这个窗口的实际错误比例为允许比例的 $17\%/5\%=3.4$ 倍。即使把 4 条失败全部修好且都按时，也只有 87 条达标。

如果正式目标按 30 天滚动考核，这批请求只能说明当前样本的消耗速度。判断月度剩余预算需要相应 30 天内的总请求数和不达标数。多个窗口合并时先累加分子和分母，避免把低流量时段与高流量时段等权。

[打开首字延迟与错误预算实验，改变失败数量，观察成功样本的 p95 是否变化 →](../labs/slo.md)

## 自测

**基础题** 保持 4 条失败不变，把首字门槛放宽到 2 秒，目标仍为 95%，能达标吗？

::: details 查看推导
不超过 2 秒的成功请求有 92 条。只看成功请求是 $92/96\approx95.83\%$，全体只有 92%。还需要 3 条请求变为按时成功。
:::

**进阶题** 如果只保留各副本的平均延迟和 p95，却想精确核对全站 1 秒门槛，至少应补采哪些计数？

::: details 查看解法
每个副本至少要报告同一窗口中成功且不超过 1 秒的原始请求数，以及全部合格原始请求数。重试跨副本时要在可去重的入口按最终结果计数。若还想估计其他分位数，再保留边界一致的直方图。
:::

## 代码与延伸阅读

- [本课的 Python 练习](https://github.com/adamw199112/AI_infra/blob/main/examples/lessons/56_latency_slo.py) · 只需 Python 3.10 或更高版本
- [Prometheus 对直方图和分位数的说明](https://prometheus.io/docs/practices/histograms/)
- [PromQL 的 histogram_quantile 和 increase](https://prometheus.io/docs/prometheus/latest/querying/functions/)
- [Google SRE 工作手册的 SLO 设计](https://sre.google/workbook/implementing-slos/)
- [错误预算消耗速率与告警](https://sre.google/workbook/alerting-on-slos/)
