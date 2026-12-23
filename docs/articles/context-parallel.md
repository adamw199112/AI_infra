---
view: article
order: 50
title: 上下文并行怎样合并不同卡上的注意力？
description: 将一行注意力拆到多张卡，利用局部输出和对数归一化常数恢复全局结果，检验因果掩码与空分片。
section: long-context
level: 挑战
minutes: 14
---

> 先读 [第 26 课 · Online Softmax 是如何推导出来的？](./online-softmax.md)、[第 33 课 · 图解 Ring AllReduce 的每一轮通信](./ring-allreduce.md) 和 [第 49 课 · 滑动窗口怎样改变可见范围和缓存容量？](./sliding-window.md)

两张卡各持有一段历史键值，对同一个查询分别给出标量输出 2 和 10。可以取平均得到 6 吗？如果第二段历史在全局注意力中占了 80% 的概率，正确答案应当是 8.4。负责合并的设备如何知道每一段该占多少？

## 沿序列维度切开历史

```mermaid
graph LR
    A[同一查询] --> B[前段键值]
    A --> C[后段键值]
    B --> D[按局部概率质量合并]
    C --> D
    D --> E[全局输出]
```

上下文并行把同一条序列的不同位置分配给不同设备。以第 48 课的全局注意力为例，8,192 个位置的 KV 共 1 GiB。若两张卡各保存 4,096 个位置、所有层和所有 KV 头，且没有复制，常驻缓存各占 512 MiB。每个位置仍保留原始逻辑编号，以便计算位置编码和掩码。

新查询需要访问两段历史。一种方法是把查询发到持有键值的各张卡，再汇总结果。下面只研究一个查询头的一行。假设查询已经送达各卡，每个合法键只出现一次，注意力没有 dropout，各卡使用一样的缩放和掩码规则。

## 局部输出还缺一个数

令 $s_j$ 为缩放并加完偏置后的分数，$v_j$ 为值向量，$I_r$ 为分片 r 中通过掩码的位置。对每个非空分片，先求局部最大值 $m_r$ 和稳定的相对分母 $d_r$。

$$
m_r=\max_{j\in I_r}s_j,\qquad
d_r=\sum_{j\in I_r}e^{s_j-m_r}
$$

分片发送局部 Softmax 加权输出 $o_r$ 以及对数归一化常数 $z_r$，后者也称 logsumexp 或 LSE。

$$
o_r=\frac{\sum_{j\in I_r} e^{s_j-m_r}v_j}{d_r},
\qquad z_r=m_r+\log d_r
$$

原始指数和等于 $e^{z_r}$，它决定这个分片在所有键中占多少概率质量。为了避免大分数溢出，合并时取 $a=\max_r z_r$，让每一项都减去同一个基准。

$$
o=\frac{\sum_r e^{z_r-a}o_r}{\sum_r e^{z_r-a}}
$$

把局部输出代回分子，分片内的分母正好消去，剩下所有合法键的加权和乘以同一个 $e^{-a}$。分母也有这个公因子，所以结果与完整注意力一致。浮点归约次序变化时，允许有小的舍入差异。

## 实验 · 给未来位置一个特别大的分数

六个位置分到三张卡，每卡两个。查询下标为 2，只能看见 0、1、2。给位置 3 到 5 故意设置远大于合法值的分数。如果每张卡都从下标 0 重新计算因果掩码，未来值会泄漏进结果。

```python
from math import exp, isclose, log

scores = [1000., 1000., 1000. + log(8), 9000., 9000., 9000.]
values = [1., 3., 10., -99., -99., -99.]

def partial(indices, query):
    ids = [j for j in indices if j <= query]
    if not ids:
        return None
    m = max(scores[j] for j in ids)
    weights = [exp(scores[j] - m) for j in ids]
    d = sum(weights)
    out = sum(w * values[j] for j, w in zip(ids, weights)) / d
    return out, m + log(d)

def merge(parts):
    valid = [p for p in parts if p is not None]
    if not valid:
        return None
    a = max(z for out, z in valid)
    mass = [exp(z - a) for out, z in valid]
    return sum(w * p[0] for w, p in zip(mass, valid)) / sum(mass)

blocks = [range(0, 2), range(2, 4), range(4, 6)]
pieces = [partial(block, 2) for block in blocks]
print(pieces, merge(pieces))
assert pieces[2] is None and isclose(merge(pieces), 8.4)
assert merge([None, None]) is None
for q in range(6):
    ref = partial(range(6), q)[0]
    for order in (blocks, blocks[::-1]):
        assert isclose(merge([partial(b, q) for b in order]), ref)
```

对下标 2 的查询，把所有有效分数同时减去 1,000，前三个键的未归一化权重依次为 1、1、8。第一张卡的局部输出是 $(1+3)/2=2$，第二张卡只有一个合法键，输出 10。合并时两张卡的概率质量分别为 20% 和 80%。即使第一张卡的键更多，它的贡献也更小。

第三张卡没有可见键，直接跳过即可。若对全掩码块求最大值再相减，可能产生负无穷减负无穷。整行都没有合法键时，实验返回 `None` 表示无定义。真实内核需与调用方约定空行输出以及哪些位置不参与后续计算。

## 两种数据移动方式

在逐步解码里，每次每头只有一个新查询。假设头维 128，局部输出和 LSE 都用 FP32，每个非空分片的这份结果只包含 $129\times4=516$ 字节。把同一 KV 头的 4,096 个位置全部传过来，按 BF16 计算则需要 $2\times4096\times128\times2=2$ MiB。前一个数字还没有计入分发查询、汇总和同步，多个查询头又可能共享同一个 KV 头。实际通信量要按完整布局计算。

若采用集合通信实现合并，可以先对各卡的 LSE 做最大值归约，再将缩放后的输出分子和分母拼起来做求和归约。两轮之间有依赖，短序列或小批量时同步时间可能抵消节省。也可以把各卡的局部结果直接发给负责该查询的卡。

预填充时查询很多。Ring Attention 让查询块留在本卡，键值块沿环移动，各卡用在线更新累计结果。此时需要考虑计算与传输能否重叠。对因果注意力，按连续位置等长切分查询还会让末段工作量偏大，因为后面的查询能看到更多键。两种实现都应先与单卡结果做容差对照，再测通信和耗时。

[打开 FlashAttention 动画，观察同一行如何累计不同键值块 →](../labs/flash.md)

## 自测

**基础题** 两个分片分别有 2 和 6 个合法键，所有分数相等。局部输出为 2 和 10，合并后是多少？

::: details 查看推导
每个键占总概率的八分之一。分片权重为四分之一和四分之三，输出为 $2/4+10\times3/4=8$。只有各分片指数和相同，直接平均才普遍成立。
:::

**进阶题** 两张卡为方便访问都保留了相同的前缀。若两边都将这段前缀算进局部结果，会发生什么？

::: details 查看解法
重叠位置的指数项和带权值都被计算两次，相当于提高了前缀相对于其余位置的权重。可指定唯一参与归约的分片，在其他副本上屏蔽这些位置。测试时给重复前缀和未重复尾部不同的值，避免全相同的值掩盖错误。
:::

## 代码与延伸阅读

- [本课的 Python 练习](https://github.com/adamw199112/AI_infra/blob/main/examples/lessons/50_context_parallel.py) · 只需 Python 3.10 或更高版本
- [PyTorch 的 Flash-Decoding 分片与归约](https://pytorch.org/blog/flash-decoding/)
- [Ring Attention 的块传输与计算重叠](https://arxiv.org/abs/2310.01889)
- [在线归一化算法](https://arxiv.org/abs/1805.02867)
