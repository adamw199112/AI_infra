---
view: article
order: 29
title: 一次请求在 vLLM 中经历了什么？
description: 沿 vLLM V1 的 AsyncLLM、EngineCore、Scheduler 与 GPUModelRunner 走完一次流式请求。
section: engine
level: 基础
minutes: 13
---

> 先读 [第 15 课 · 从零搭建 vLLM 推理服务](./vllm-serve.md) 和 [第 10 课 · Prefill 与 Decode](./prefill-decode.md)

用户发来一句话，浏览器得到的第一个事件却只有角色名。稍后才收到正文。到底是网络慢、队列长，还是模型在处理长提示？把客户端请求拆成可以用时间戳验证的几个边界，才能把问题交给正确的模块。

## 把请求 ID 贯穿整个流程

```mermaid
graph LR
    A[AsyncLLM] --> B[EngineCore] --> C[Scheduler] --> D[Executor] --> E[输出队列]
```

本文锁定 vLLM **v0.11.2 的 V1 路径**。以单机、普通文本生成、未启用推测解码的同步调度步骤为主。图中是主要职责间的数据流。前端与引擎可能位于不同进程，跨越队列的调用不会出现在同一个 Python 调用栈中。

在 [AsyncLLM.generate](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/engine/async_llm.py#L351) 中找请求的异步生成器。前端准备引擎输入、注册输出处理并经客户端提交。外部请求 ID 和引擎内部标识有可能不同，记录对应关系，日志只保留关联标识、长度、状态和时间，避免记录用户正文。

## 用五个调用点读一次迭代

以 [EngineCore.step](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/engine/core.py#L327) 为中心，先忽略错误处理和异步优化，按以下顺序追踪。

1. `scheduler.schedule()` 决定这一轮各请求可计算多少 Token、需要哪些缓存块。输出包含新请求与已经驻留请求的增量信息。
2. `model_executor.execute_model(...)` 把本轮工作提交给执行后端，返回表示结果的 future。具体执行器决定怎样调度 worker。
3. `get_grammar_bitmask` 为结构化输出准备约束，可能与模型执行有重叠。
4. 取得执行结果。该路径若收到 None，会进一步调用 `sample_tokens`。不能假设每轮前向都给每个请求产出一枚可见 Token。
5. `update_from_output` 更新状态，处理完成条件和输出。前端取回结果、反分词并交给异步调用方。中途取消也必须通知引擎释放资源。

## 实验 · 拆分首字延迟

假设以下时间已经映射到同一单调时钟。引擎先执行了一个短的提示分块，下一轮才完成剩余提示与采样。配置两次对照，只把进入调度器后的等待增加 100 ms。

```python
def trace(extra):
    stamps = [0, 8, 38+extra, 62+extra, 87+extra, 95+extra]
    names = ["frontend","queue","chunk_1","chunk_2_and_sample","return"]
    spans = dict(zip(names, [b-a for a,b in zip(stamps,stamps[1:])]))
    assert sum(spans.values()) == stamps[-1]
    return stamps[-1], spans
baseline, a = trace(0)
slow, b = trace(100)
print(baseline, a, slow, b)
assert slow-baseline == b["queue"]-a["queue"] == 100
```

基线 TTFT 是 95 ms，增加等待后变成 195 ms。两个计算片段仍合计 49 ms。若只观察 GPU 时间，可能完全看不到用户变慢的原因。这是串行构造的时间轴。实际流水线有重叠，跨进程时钟也需校准，不能把所有 span 相加就当成墙钟时间。

## 把判断变成可检验的预测

|看到的模式|接下来要对照的记录|
|---|---|
|排队变长而计算不变|在途请求数、可用 KV 块、每轮 Token 预算|
|相同排队但提示阶段增加|真实输入长度、命中 Token、分块次数|
|引擎已有输出但客户端晚到|反分词、代理缓冲、网络和客户端刷新|
|用户断开后仍占显存|取消传播、结束状态与块引用数|

查阅源码时把本地版本和调度模式写在笔记开头。批次队列、异步调度与多进程执行可改变等待位置。保留请求标识与阶段语义，按所用版本重新定位代码。

## 自测

**基础题** 收到首个仅含 role 的事件时应停止首字计时吗？

::: details 查看推导
若指标衡量可见正文，应等到首个非空内容，同时另记首事件时间。工具调用等响应需要单独约定业务首个有效事件。
:::

**进阶题** 为什么同一个请求可能参与多轮调度才得到第一个输出？

::: details 查看解法
预填充可能被分块，前几轮只更新缓存和已计算进度。尚未取得最后一个有效提示位置的 logits，就不能进行正常的首次采样。
:::

## 代码与延伸阅读

- [本课的 Python 练习](https://github.com/adamw199112/AI_infra/blob/main/examples/lessons/29_vllm_request.py) · 只需 Python 3.10 或更高版本
- [AsyncLLM 向引擎提交请求](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/engine/async_llm.py#L341)
- [单进程执行器](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/executor/uniproc_executor.py#L94)
- [GPUModelRunner 执行模型](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/worker/gpu_model_runner.py#L2630)
- [调度器处理输出](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/core/sched/scheduler.py#L964)
