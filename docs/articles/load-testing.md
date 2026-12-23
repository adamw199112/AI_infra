---
view: article
order: 16
title: 如何科学地对大模型进行压测？
description: 控制输入长度、输出长度与到达速率，从性能曲线选择满足延迟目标的并发上限。
section: deploy
level: 进阶
minutes: 12
---

> 先读 [第 13 课 · 如何读懂一份 LLM 性能测试报告？](./benchmark-report.md) 和 [第 15 课 · 从零搭建 vLLM 推理服务](./vllm-serve.md)

一次服务扩容评审里，有人建议把并发从 8 提到 32，因为总吞吐还在涨。但用户要求的是 95% 的请求在 500 ms 内收到第一段内容，并且后续平均每个 Token 不超过 60 ms。怎样把这两个目标写进测试？

## 先决定请求怎样到达

```mermaid
graph LR
    A[固定工作负载] --> B[预热] --> C[逐档加压] --> D[核对达标率]
```

固定并发属于闭环负载。一个请求结束，压测器才补下一个，方便寻找最大处理能力。固定到达率属于开环负载，即使服务变慢，新请求也会继续出现，更能暴露排队。设置并发上限的开环客户端也会自行排队，必须分别记录计划发送时间与实际发送时间。

第一轮用固定的 256 输入和 64 输出做短对话，第二轮只把输入增至 1,024 模拟长文，第三轮把输入改回 256 并把输出增到 256。三组分别观察 TTFT 与 TPOT。保留真实长度分布作为最后一组回放，记录提前停止、重试、取消与错误，不把重试当成新的成功用户。

## 在自有本机端点上跑一档

沿用上一课的服务，先用少量请求预热，确认设备空闲、服务日志正常。下面是 vLLM 0.11.2 的可重复起点。若更改版本，先检查 `vllm bench serve --help`。

```bash
vllm bench serve --backend vllm \
  --base-url http://127.0.0.1:8000 --endpoint /v1/completions \
  --model Qwen/Qwen2.5-0.5B-Instruct --dataset-name random \
  --random-input-len 256 --random-output-len 64 \
  --ignore-eos --num-prompts 128 --max-concurrency 4 \
  --request-rate inf --seed 7 --save-result --save-detailed
```

固定长度实验中忽略 EOS 方便对比。回放真实业务时恢复停止规则，检查压测器是否报告实际长度。使用不同的结果文件名，保存引擎日志、版本、命令和原始数据。依次测并发 1、2、4、8，遇到持续超时或资源压力就停止加压。

## 实验 · 画出两条不同的曲线

下面每档持续 10 秒，所有请求都成功生成 64 个 Token。最后一列为逐条核对两个条件后同时达标的请求数。这些数字仅用于教学。

```python
runs = [(1, 20, 20), (2, 38, 38), (4, 65, 63),
        (8, 82, 68), (16, 87, 41)]
eligible = []
for concurrency, total, passed in runs:
    raw = total*64/10
    good = passed*64/10
    print(concurrency, raw, good, round(passed/total, 3))
    if passed/total >= .95:
        eligible.append((good, concurrency))
assert max(eligible) == (403.2, 4)
```

|并发|总输出 Token/s|达标的输出 Token/s|请求达标率|
|---|---:|---:|---:|
|1|128|128|100%|
|2|243.2|243.2|100%|
|4|416|403.2|96.9%|
|8|524.8|435.2|82.9%|
|16|556.8|262.4|47.1%|

如果只看总吞吐，会选择 16。若只求达标输出最多，会选择 8。加上至少 95% 的约束，已测档位里应选 4。下一步在 4 到 8 之间加点，连续测多轮，并在开环下检查这个到达率能否长期维持。

## 识别失真的曲线

相同提示重复回放会触发前缀缓存。每次先测冷缓存，再测热缓存，并记录两组可复用 Token 的比例。观察客户端 CPU、连接池等待、网卡与服务队列。如果压测器自己发不动，提高 GPU 数量没有帮助。对 P99 尤其要报告样本量，128 个请求只适合检查流程。

## 自测

**基础题** 能否把 TTFT 和 TPOT 各自的 95% 达标率相乘？

::: details 查看推导
只有在两个事件独立时才可直接相乘。它们可能被同一次排队或资源压力影响，应对每条请求做逻辑与后计数。
:::

**进阶题** 两轮各有 100 和 900 个请求，为什么不能把两轮 P99 做算术平均？

::: details 查看解法
分位数依赖排序。应合并原始观测再排序，或使用相同桶边界的直方图累加计数后估计。另保留逐轮结果判断抖动。
:::

## 代码与延伸阅读

- [本课的 Python 练习](https://github.com/adamw199112/AI_infra/blob/main/examples/lessons/16_load_testing.py) · 只需 Python 3.10 或更高版本
- [vLLM 在线压测参数及统计实现](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/benchmarks/serve.py)
