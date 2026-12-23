---
view: article
order: 31
title: Continuous Batching 与 Chunked Prefill
description: 在固定 Token 预算内交错调度长提示与短解码，用逐轮记录解释延迟和吞吐的变化。
section: engine
level: 进阶
minutes: 12
---

> 先读 [第 29 课 · 一次请求在 vLLM 中经历了什么？](./vllm-request.md) 和 [第 30 课 · 图解 PagedAttention 与 KV Cache 分页](./paged-attention.md)

A、B 两位用户正在看流式回答，C 突然提交一份长文。若把长文一次算完，A、B 可能长时间看不到下一段。若始终优先服务短回答，C 又要等多久才能看到第一枚 Token？

## 批次的边界从请求缩短到迭代

```mermaid
graph LR
    A[收集在途请求] --> B[分配预算] --> C[执行一个批次] --> D[完成或重新排队]
```

静态批处理把多条请求一起放入，直到最长的一条结束才整体换批。连续批处理允许引擎在迭代边界移走已经结束的序列，并让新的请求加入。不同请求可以处于不同进度。每次迭代需要重新安排输入位置、缓存映射和输出去向。

分块预填充把长提示拆成多次计算。前一轮得到的 K、V 保留给后续块，后续查询仍要看到合法的历史。拆分不会清空上下文，也不会让长文的每一块都提前生成一个回答。

## 读懂调度器里的进度差

在 vLLM v0.11.2 的 [Scheduler.schedule](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/core/sched/scheduler.py#L189) 中，核心概念是请求还需追赶多少个位置。普通生成路径下，已知的提示与已生成 Token 合在一起，减去已计算位置。真实代码还处理推测 Token、异步占位、最大长度与额外资源。

调度循环先考虑运行中的请求，按剩余预算和相关阈值截断本次工作量，再考虑等待队列和缓存页是否足够。`max_num_seqs` 约束序列数，`max_num_batched_tokens` 约束一轮计划处理的 Token 数。两者不能互相替代。

## 实验 · 一张每轮八格的调度表

先假设 A、B 各还需 4 步解码，每步各占 1 个位置。C 有 18 个输入位置待算。忽略缓存限制和抢占，每轮给现有解码留下位置，再从剩余预算取一个提示块。

```python
def schedule(budget, cap):
    remaining = 18
    rows = []
    for tick in range(1,100):
        decode = 2 if tick <= 4 else 0
        chunk = min(remaining,cap,budget-decode)
        remaining -= chunk
        rows.append((tick, decode, chunk, remaining))
        if not remaining:
            return rows
a = schedule(8,8)
b = schedule(8,4)
print(a, b)
assert [x[2] for x in a] == [6,6,6]
assert [x[2] for x in b] == [4,4,4,4,2]
```

|每块上限|第 1 轮|第 2 轮|第 3 轮|第 4 轮|第 5 轮|
|---|---:|---:|---:|---:|---:|
|8|6|6|6|已完成|已完成|
|4|4|4|4|4|2|

第一种方案第三轮完成 C 的输入。第二种要等到第五轮，但每轮处理的长提示更少。这里的轮数无法直接换算成毫秒。长上下文解码会读取更多缓存，即便调度表里只记录 1 个 Token，它的成本也可能高于另一个短序列。

## 用对照实验选择预算

沿用第 16 课方法。在引擎启动时打开 `--enable-chunked-prefill`，保持模型、序列上限和到达过程固定。用两组合法的 `--max-num-batched-tokens` 值做对照，同时保留长文 TTFT、短问答的逐事件间隔 P95、总吞吐与抢占次数。

若提高预算带来吞吐上升却令短回答出现明显停顿，检查长预填充是否独占了过长的单轮时间。若降低预算后长文不断等待，则需要观察每轮剩余预算和等待年龄。高负载时还要确认物理页供应，预算尚有剩余也可能无法安排新序列。

[打开KV Cache 分页模拟器，逐项对照结果 →](../labs/pages.md)

## 自测

**基础题** 若预算为 8，当前有 8 条各需 1 个位置的解码请求，长提示本轮能得到几个位置？

::: details 查看推导
按本课优先规则为 0。持续满载时，要关注长请求是否得到了公平的服务。
:::

**进阶题** 为什么不能在这张调度表上直接比较两个方案的 TPOT？

::: details 查看解法
模型没有给出每轮执行时间，也没有采样、网络和缓冲时间。只有测出对应轮次的墙钟时间以及每条请求的实际到达间隔后，才能比较用户感知的速度。
:::

## 代码与延伸阅读

- [本课的 Python 练习](https://github.com/adamw199112/AI_infra/blob/main/examples/lessons/31_continuous_batching.py) · 只需 Python 3.10 或更高版本
- [V1 运行中请求的预算分配](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/core/sched/scheduler.py#L216)
- [等待请求的计算量与分块](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/core/sched/scheduler.py#L510)
- [引擎批次队列路径](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/engine/core.py#L389)
