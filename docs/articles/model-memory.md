---
view: article
order: 7
title: 一个 7B 模型需要多少显存？
description: 拆开模型权重、KV 缓存与运行开销，判断一张卡能否装下模型。
section: foundations
minutes: 6
---

一张 16 GiB 显卡能跑 7B 模型吗？仅看权重，FP16 格式的 70 亿个参数大约需要 13.04 GiB。能否接收长文本、并发处理多少条请求，还要看缓存和执行过程占用的空间。

## 先算权重

这里的 B 表示十亿，7B 按恰好 $7\times10^9$ 个参数估算。一个字节有 8 位。FP16 和 BF16 各占 16 位，所以参数量乘以 2，得到 140 亿字节。

$$
M_{\mathrm{weights}}=\frac{N_{\mathrm{params}}\times \mathrm{bits}}{8\times 2^{30}}\;\mathrm{GiB}
$$

厂商常用十进制 GB 表示容量，1 GB 为十亿字节。1 GiB 则为 1,073,741,824 字节。14 GB 和 13.04 GiB 描述的几乎是同样大的空间。做减法前先统一单位。

| 权重格式 | 每个参数 | 7B 权重约占 |
| --- | --- | --- |
| FP32 | 4 字节 | 26.08 GiB |
| FP16 或 BF16 | 2 字节 | 13.04 GiB |
| INT8 | 1 字节 | 6.52 GiB |
| INT4 | 0.5 字节 | 3.26 GiB |

低比特行只给出紧密打包的数据量。量化时还可能保存分组缩放因子、零点和部分高精度张量。应先读取模型配置和文件清单，再用实际引擎验证占用。

## 再留出动态空间

```mermaid
graph LR
    A[推理显存] --> B[常驻权重]
    A --> C[请求缓存]
    A --> D[运行开销]
```

用一个教学模型做预算。它有 32 层、每层 32 个 KV 头、头维度 128，K 和 V 各用 FP16 存储。按 [缓存公式](./kv-cache.md)，每个 Token 需要 512 KiB，所以一条 4,096 Token 序列占 2 GiB。

另外给临时激活、内核工作区和运行时共预留 2 GiB。这是一个便于复算的例子。实际峰值受预填充批次、执行图和内存分配策略影响，可能超过预留值。

## 实验：试算三个并发档位

```python
weights = 7_000_000_000 * 2 / 2**30
per_request = 2 * 32 * 32 * 128 * 2 * 4096 / 2**30
reserve = 2
for batch in (1, 4, 5):
    total = weights + per_request * batch + reserve
    print(batch, round(total, 2), total <= 24)
assert per_request == 2
```

并发数为 1、4、5 时，总量分别约为 17.04、23.04、25.04 GiB。按这个预算，16 GiB 连一条完整请求都放不下，24 GiB 最多容纳四条。部署要保留峰值余量，并记录真实的显存高水位。

在 [显存计算器](../labs/memory.md) 把权重改成 INT8。留意权重部分变小了，KV Cache 仍然按自己的精度计算。训练时还要为梯度、优化器状态以及反向传播保留的激活单独计费。

## 自测

若服务有 2,048 个输入 Token，最多还要生成 2,048 个 Token，应该按哪个长度规划？

::: details 展开答案
按总长度 4,096 做保守预算。只按提示长度计算，生成到后半程时可能超出可用空间。支持动态分页的引擎可以逐块申请缓存，但仍需要为增长制定调度策略。
:::

## 继续阅读

- [Hugging Face 模型内存估算器](https://huggingface.co/docs/accelerate/en/usage_guides/model_size_estimator)
- [PyTorch CUDA 内存管理](https://pytorch.org/docs/stable/notes/cuda.html#memory-management)
