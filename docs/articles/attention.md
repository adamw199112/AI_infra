---
view: article
order: 25
title: 从零实现标准 Attention
description: 跟踪 Q、K、V 的张量形状，用 PyTorch 对比显式因果注意力与 SDPA。
section: attention
level: 基础
minutes: 12
---

> 先读 [第 9 课 · Transformer](./transformer.md) 和 [第 22 课 · 手写高性能 Softmax](./triton-softmax.md)

如果在一句话末尾改一个字，前面每个位置的表示都变化了，应该先检查什么？对自回归语言模型，未来位置不能影响已经计算的历史位置。我们先写一个看得见完整权重矩阵的实现，作为后续优化的参照。

## 给每个维度一个名字

```mermaid
graph LR
    A[查询与键点积] --> B[缩放与遮蔽] --> C[按行归一化] --> D[加权汇总 V]
```

设批量为 $B$，头数为 $H$，序列长度为 $N$，每头维度为 $D$。本课只讨论等长的多头自注意力，Q、K、V 都为 $[B,H,N,D]$。线性投影常先产生 $[B,N,HD]$，拆出头再转置中间两维。转置可能产生非连续视图，后续手写内核要核对步长。

|表达式|形状|最后一维表示|
|---|---|---|
|Q|B × H × N × D|每个查询的特征|
|转置后的 K|B × H × D × N|每个键的位置|
|分数 S 与概率 P|B × H × N × N|供当前查询选择的位置|
|输出 O|B × H × N × D|V 的加权特征|

$$
S=QK^\top/\sqrt{D},\quad P=\mathrm{softmax}(S+M),\quad O=PV
$$

当点积的各项近似独立、方差接近 1，求和后的方差会随 D 增长，除以平方根能让尺度更稳定。因果掩码在 $j>i$ 的地方加负无穷。Softmax 沿最后一维归一化，即每个查询独立选择可见的键。

## 实验 · 用手能核对的首行

取两个二维向量组成 Q 和 K，第一行只能看见自己，第二行能看见两个位置。把 V 设成差异明显的两个向量，方便检测未来信息泄漏。

```python
from math import exp, sqrt, isclose
q = k = [[1.,0.],[0.,1.]]
v = [[2.,4.],[10.,20.]]
out = []
for i, query in enumerate(q):
    s = [sum(x*y for x,y in zip(query,key))/sqrt(2)
         for key in k[:i+1]]
    z = [exp(t-max(s)) for t in s]
    p = [t/sum(z) for t in z]
    out.append([sum(w*row[d] for w,row in zip(p,v)) for d in range(2)])
    assert isclose(sum(p),1.)
print(out)
assert out[0] == v[0] and 7 < out[1][0] < 8
```

输出首行为 [2,4]，第二行的第一项约为 7.36。把最后一个值向量放大 100 倍，首行仍然完全不变。让所有 Q 变成零向量，则每行对可见位置做均值，适合识别掩码方向写反的错误。

## 在 PyTorch 里保留参考实现

```py
import math
import torch

def attention(q, k, v):
    n = q.shape[-2]
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
    future = torch.ones((n, n), device=q.device, dtype=torch.bool).triu(1)
    p = scores.masked_fill(future, -torch.inf).softmax(dim=-1)
    return p @ v, p
```

运行 [examples/attention.py](https://github.com/adamw199112/AI_infra/blob/main/examples/attention.py) 对照 PyTorch 的 `scaled_dot_product_attention`。脚本使用 CPU、固定随机种子 7、两个样本与四个头，分别测试长度 1、5、33。检查输出误差之外，额外断言未来位置权重为零、各行权重和为 1。

## 容易忽视的掩码语义

`masked_fill` 中 True 表示要覆盖，SDPA 的布尔 attn_mask 中 True 表示允许参与计算。把同一张布尔表直接交给两处会得到相反结果。示例用 `is_causal=True` 避免混淆。若存在左填充、全遮蔽行或增量解码中的历史偏移，必须独立确定可见区间，并定义空行的输出策略。

完整概率矩阵便于排错，却占用 $BHN^2$ 个元素。下一课先解决一行太长时如何在不同块之间统一概率尺度。

## 自测

**基础题** 为什么不能沿倒数第二维做 Softmax？

::: details 查看推导
那会让每个键在所有查询间分配权重。每个查询的输出不再是它所见值向量的凸组合，因果解码的行语义也被改变。
:::

**进阶题** 若已有 100 个历史位置，当前仅 1 个查询，应直接套用 1 × 101 的左上角三角掩码吗？

::: details 查看解法
不能。第一个查询的绝对位置是 100，应能看到键 0 到 100。要显式考虑历史偏移或使用支持相应对齐语义的内核。
:::

## 代码与延伸阅读

- [本课的 Python 练习](https://github.com/adamw199112/AI_infra/blob/main/examples/lessons/25_attention.py) · 只需 Python 3.10 或更高版本
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [PyTorch SDPA 文档](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)
