---
view: article
order: 27
title: 图解 FlashAttention 的核心原理
description: 跟着一块查询移动，逐轮更新分子与分母，解释 IO 复杂度和反向重计算。
section: attention
level: 挑战
minutes: 11
---

> 先读 [第 25 课 · 从零实现标准 Attention](./attention.md) 和 [第 26 课 · Online Softmax 是如何推导出来的？](./online-softmax.md)

一段 8,192 Token 的上下文，若显式保留单头的完整 FP16 分数矩阵，会占 128 MiB。头维为 64 时，这个头的输出却只需 1 MiB。中间结果比最终结果大 128 倍。怎样计算同样的注意力，同时让中间分数只在片上短暂停留？

## 给一个查询块安排工作

```mermaid
graph LR
    A[固定一块 Q] --> B[读入 K 和 V] --> C[更新行状态] --> D[写回输出]
```

把 Q 按行切成查询块。一个程序保留一块查询，逐步读取 K、V 的对应片段。每轮先算小分数矩阵，应用缩放和掩码，再更新每一行的状态。块结束时丢弃临时分数。全部键处理完后只需写回归一化输出，训练场景还可以保存每行的对数归一化常数。

对一行查询，已处理的最大值为 m，相对分母为 $\ell$，尚未归一化的加权向量为 $u$。新分数块为 s，令 $m'=\max(m,\max s)$，$\alpha=e^{m-m'}$，$p_j=e^{s_j-m'}$。于是

$$
\ell'=\alpha\ell+\sum_j p_j,\qquad
u'=\alpha u+\sum_j p_j V_j,\qquad O=u'/\ell'
$$

只缩放分母会让旧值在分子中占比过大。只缩放分子又会让所有输出整体偏小。把 V 的每个元素都设成 1 是最便宜的检查，任何具有合法键的行都必须输出 1。

## 实验 · 重放动画里的四步

固定八个缩放后的分数与八个标量值。按每块两列处理，再以一次性 Softmax 加权和为参照。

```python
from math import exp, isclose
s = [1,2,0,4,3,-1,5,2]
v = [2,4,6,8,3,7,1,5]
m,l,u = -float("inf"),0.,0.
for k in range(0,len(s),2):
    new = max(m,*s[k:k+2])
    alpha = exp(m-new)
    p = [exp(x-new) for x in s[k:k+2]]
    u = alpha*u + sum(w*y for w,y in zip(p,v[k:k+2]))
    l = alpha*l + sum(p)
    m = new
    print(m,round(l,4),round(u,4),round(u/l,4))
w = [exp(x-max(s)) for x in s]
ref = sum(x*y for x,y in zip(w,v))/sum(w)
assert isclose(u/l,ref)
```

四轮最大值依次为 2、4、4、5。第二轮与第四轮的旧贡献必须缩小，第三轮旧贡献保持不变。在动画中把列数改为 7，观察最后一个位置被屏蔽后，分子和分母哪一个变化更大。再把每块列数改为 4，最终输出只应出现舍入级差异。

## 节省了哪一层存储的流量

稠密注意力仍需考虑所有合法的查询与键对，计算量依然是 $O(N^2D)$。改变的是片外数据交换。显式实现仅写出再读入分数矩阵就涉及 $2N^2$ 个元素，若再物化概率矩阵还会继续增加。分块实现消除这两份完整中间量，同时不同查询块可能重复读取 K、V。

若每个查询块有 $B_r$ 行，简单模型中扫描 K、V 的代价约为 $2ND\lceil N/B_r\rceil$ 个元素。片上容量以元素数 S 计，在适用的分块范围内取 $B_r$ 与 $S/D$ 同阶，就得到 $O(ND+N^2D^2/S)$ 量级的访问估算。实际流量还取决于缓存、因果裁剪与分块顺序。不要把线性额外存储误解成线性计算时间。

## 反向传播为什么愿意重算

训练时可保存输出和每行的 $m+\log\ell$。反向按需重算相应的 $QK^\top$ 片段，减去保存的对数归一化常数再取指数，恢复局部概率。多做一部分矩阵运算换取减少写回和读取。若使用 dropout，还必须一致地复现随机掩码。本课的模拟只覆盖前向过程。

[打开FlashAttention 动画，逐项对照结果 →](../labs/flash.md)

## 自测

**基础题** 单头 4,096 × 4,096 的 FP16 分数矩阵占多少？

::: details 查看推导
元素数 16,777,216，乘 2 字节等于 32 MiB。若同时保存概率矩阵还要额外一份同量级空间。
:::

**进阶题** 为什么把查询块放得尽可能大未必最快？

::: details 查看解法
较大的块可以减少重复扫描，却会扩大累加器与临时分数的片上空间。若导致寄存器溢出或驻留块过少，收益可能被抵消。需要固定形状测多个候选。
:::

## 代码与延伸阅读

- [本课的 Python 练习](https://github.com/adamw199112/AI_infra/blob/main/examples/lessons/27_flash_attention.py) · 只需 Python 3.10 或更高版本
- [FlashAttention 原论文](https://arxiv.org/abs/2205.14135)
- [FlashAttention-2 的并行与工作划分](https://arxiv.org/abs/2307.08691)
