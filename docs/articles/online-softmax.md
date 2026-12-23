---
view: article
order: 26
title: Online Softmax 是如何推导出来的？
description: 把任意长度的分数块压缩成最大值与相对分母，再用同一公式合并两个块。
section: attention
level: 进阶
minutes: 13
---

> 先读 [第 22 课 · 手写高性能 Softmax](./triton-softmax.md) 和 [第 25 课 · 从零实现标准 Attention](./attention.md)

把一行分数拆成两块，分别求 Softmax，再把两份结果拼起来，得到的概率总和是 2。简单地再除以 2 也有问题。若后一块有一个远大于前面所有分数的值，它理应拿走大部分权重。

## 为一个块保存两个数

```mermaid
graph LR
    A[块内最大值] --> B[统一指数基准] --> C[重缩放旧分母] --> D[合并状态]
```

令集合 A 中的最大值为 $m_A$，相对于它的指数和为 $\ell_A=\sum_{i\in A}e^{x_i-m_A}$。A 的原始指数和可以在数学上写成 $e^{m_A}\ell_A$。实际计算不需要恢复这个很可能溢出的量。

把另一块 B 接进来，先取 $m=\max(m_A,m_B)$。把两个分母都写到以 m 为基准的坐标下。对于 A 内任意一项，有 $e^{x_i-m}=e^{x_i-m_A}e^{m_A-m}$。把与 i 无关的因子提出来，得到合并公式。

$$
\ell = \ell_A e^{m_A-m} + \ell_B e^{m_B-m}
$$

两个修正因子都不大于 1。新最大值和旧最大值相等时，旧分母原样保留。新最大值更大时，旧分母的每个贡献都要缩小相同比例。空初态可以记为负无穷与 0，但第一次有效更新必须具有有限最大值。

## 实验 · 在最大值跳变处暂停

沿用动画中的前四个分数。第一块为 [1,2]，第二块为 [0,4]。在看代码输出之前，先猜旧分母会缩小几倍。

```python
from math import exp, isclose
def state(xs):
    m = max(xs)
    return m, sum(exp(x-m) for x in xs)
def merge(left,right):
    a,s = left
    b,t = right
    m = max(a,b)
    return m, s*exp(a-m)+t*exp(b-m)
x = [1.,2.,0.,4.]
a,b = state(x[:2]), state(x[2:])
m,l = merge(a,b)
p = [exp(v-m)/l for v in x]
print(a,b,m,l,p)
assert isclose(l,state(x)[1]) and isclose(sum(p),1.)
assert isclose(merge(b,a)[1],l)
```

第一块最大值 2，分母约 1.3679。第二块最大值 4，分母约 1.0183。旧块的修正因子是 $e^{-2}$，约 0.1353。合并分母约为 1.2034，最后一项得到约 0.831 的概率。若直接把两个分母相加，最后一项只剩约 0.419，检查所有概率之和会发现错误。

## 更新分母为何还需要再读一次输入

在线处理得到的是 m 和分母。若客户端要拿到所有概率，较早的概率会被后面出现的更大分数改变。可先扫描整行求最终状态，再扫描一次输出概率。也可以暂存足够信息，代价是额外空间。只维护两个数无法从头重建原向量。

注意力最终需要的是加权和。若把权重乘上值向量后再求和，分子也服从相同的修正公式。这样每行额外保存一个长度为 D 的向量即可。下一课将用这一点避开完整的概率矩阵。

## 合并顺序与边界

精确实数运算下，两种合并顺序最终都等价于对同一集合求最大值与指数和。浮点数中舍入路径不同，应检查容差。被掩码完全遮蔽的块直接跳过，避免负无穷减负无穷。若一整行都没有合法键，先决定业务对空行的约定。

[打开 FlashAttention 动画，跟踪分母与分子的更新 →](../labs/flash.md)

## 自测

**基础题** 若新块最大值小于当前最大值，哪边需要修正？

::: details 查看推导
旧块因子等于 1，新块需要乘小于 1 的因子。只有两个局部最大值恰好相同才能直接相加。
:::

**进阶题** 怎样把逐元素在线算法改成并行树归约？

::: details 查看解法
每个叶子提供局部状态，再两两调用 merge，直到只剩一个状态。空块带有效标志并直接返回非空状态。用不同分组与整行高精度结果比较误差。
:::

## 代码与延伸阅读

- [本课的 Python 练习](https://github.com/adamw199112/AI_infra/blob/main/examples/lessons/26_online_softmax.py) · 只需 Python 3.10 或更高版本
- [Online normalizer calculation for softmax](https://arxiv.org/abs/1805.02867)
- [Triton Puzzles 第 8 题](https://github.com/adamw199112/Triton-Puzzles/blob/main/Triton-Puzzles.ipynb)
