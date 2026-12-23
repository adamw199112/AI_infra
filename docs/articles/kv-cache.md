---
view: article
order: 11
title: 为什么需要 KV Cache？
description: 从自回归推理推导缓存公式，比较 MHA、GQA 与 MQA 的显存成本。
section: inference
minutes: 7
---

假设模型已经读完 2,000 个 Token，现在又生成了一个。若每一步都把前面两千多个位置重新送入整套网络，绝大部分计算都在重复。KV Cache 让推理引擎保留今后仍然需要的历史信息。

## 为什么只保存 K 和 V

每个注意力层都会把输入投影成查询 Q、键 K 和值 V。可以把当前查询理解为“我要找什么”，键决定哪些位置与它匹配，值提供这些位置要贡献的信息。

在因果掩码下，追加新的 Token 不会改变历史位置已经看过的内容。固定权重、位置定义与推理设置后，历史 K 和 V 可以重复使用。新位置只需要自己的查询去匹配历史和当前的键，历史查询在标准增量解码中不会再次使用。

```mermaid
graph LR
    A[历史 K V] --> C[完整键值]
    B[当前 K V] --> C
    C --> D[当前注意力]
    E[当前 Q] --> D
```

这项优化省去了大量重复投影和前馈计算，但完整注意力下，新查询仍需访问历史键值。上下文越长，缓存容量和每步要读的字节数也会增加。

## 从一个 Token 推导

假定各层相同，层数为 $L$，每层有 $H_{kv}$ 个键值头，头维度为 $D$，每个元素占 $b$ 字节。每层要保存一份 K 和一份 V，因而每个 Token 共占 $2LH_{kv}Db$ 字节。

若有 $B$ 条独立序列，每条已缓存 $S$ 个位置，总缓存量为

$$
M_{\mathrm{KV}}=2\,L\,H_{kv}\,D\,b\,S\,B
$$

实际请求长度各异时，把 $SB$ 换成各序列已缓存位置数之和。分页分配还可能带来尾块浪费，前缀共享则可能减少重复存储。

## 实验：对比三种头数

固定 32 个查询头。标准多头注意力 MHA 也用 32 个 KV 头。分组查询注意力 GQA 让多个查询头共享一组键值。多查询注意力 MQA 则让所有查询头共享一组。

```python
layers, head_dim, size = 32, 128, 2
tokens, batch = 4096, 1
for name, heads in (("MHA", 32), ("GQA", 8), ("MQA", 1)):
    per_token = 2 * layers * heads * head_dim * size
    cache = per_token * tokens * batch
    print(name, per_token / 1024, cache / 2**30)
assert cache == 64 * 2**20
```

| 配置 | 每个 Token | 单条 4,096 Token 序列 |
| --- | --- | --- |
| MHA 32 头 | 512 KiB | 2 GiB |
| GQA 8 头 | 128 KiB | 0.5 GiB |
| MQA 1 头 | 16 KiB | 64 MiB |

KV 头数是模型结构的一部分。要部署已有模型，先查配置里的 `num_key_value_heads` 和头维度。不能随意把推理设置里的头数改小并假设模型行为保持相同。

## 自测

在 [KV Cache 计算器](../labs/kv-cache.md) 选择 8 个 KV 头，其他维度沿用示例。若有 8 条等长序列，每条达到 8,192 个 Token，需要多少缓存？

::: details 展开答案
每个 Token 128 KiB，8,192 个位置占 1 GiB，八条合计 8 GiB。这个数字尚未计入权重、激活、运行时或缓存管理开销。
:::

## 继续阅读

- [Hugging Face 的缓存机制](https://huggingface.co/docs/transformers/en/cache_explanation)
- [GQA 论文](https://arxiv.org/abs/2305.13245)
- [vLLM 与 PagedAttention 论文](https://arxiv.org/abs/2309.06180)
