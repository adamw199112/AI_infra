---
view: article
order: 30
title: 图解 PagedAttention 与 KV Cache 分页
description: 从逻辑位置找到物理页，跟踪两个请求共享完整前缀、追加 Token 和释放块的过程。
section: engine
level: 进阶
minutes: 11
---

> 先读 [第 11 课 · KV Cache](./kv-cache.md) 和 [第 29 课 · 一次请求在 vLLM 中经历了什么？](./vllm-request.md)

一个请求预计最多生成 4,096 个 Token，实际 90 个就结束了。如果到达时按最大长度保留连续显存，很多位置始终不会写入。如果按实际长度扩容，又可能遇到相邻空间被占。PagedAttention 把逻辑连续和物理存储分开处理。

## 从第 9 个 Token 找到地址

```mermaid
graph LR
    A[Token 位置] --> B[逻辑块和偏移] --> C[查询块表] --> D[读取物理槽位]
```

设每个块可以存放 B 个 Token，逻辑位置 t 从 0 开始。逻辑块号为 $\lfloor t/B\rfloor$，块内偏移为 $t\bmod B$。块表为每个请求保存逻辑块号到物理块号的映射。内核按块表查找历史键值，计算时仍保持正确的逻辑位置。

|逻辑块|物理块|Token 下标|
|---|---|---|
|0|P5|0 到 3|
|1|P1|4 到 7|
|2|P7|8 到 11|

取 B=4，第 9 个 Token 的下标是 8，查到 P7 的偏移 0。以展平的逻辑槽位计为 28。实际显存地址还要考虑层、键和值、头数、元素宽度以及内核布局。页号本身不能直接当字节地址。

## 两个请求怎样安全共享

演示模型里，A 与 B 有相同的首个完整块，后续内容不同。共享块只读，引用数为 2。各自的未满尾块独立分配，写入时不影响另一条请求。A 完成以后共享页仍有一个使用者，此时不能将其作为可覆盖空间发给 C。

vLLM v0.11.2 中，阅读 [KVCacheManager.allocate_slots](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/core/kv_cache_manager.py#L218) 时重点看已有块、命中块和新增需求。向下跟进 BlockPool 观察引用与空闲队列。生产实现的零引用页仍可能保留可命中的旧前缀，在被重新利用前提供复用机会。

## 实验 · 比较逻辑块数与唯一物理块数

先为两个请求构造不连续块表。访问一项、统计引用，然后释放 A。

```python
from collections import Counter
tables = {"A":[5,1,7], "B":[5,3]}
refs = Counter(p for row in tables.values() for p in row)
def slot(key,t,size=4):
    page,offset = divmod(t,size)
    return tables[key][page]*size+offset
assert slot("A",8)==28 and slot("A",0)==slot("B",0)
print(len(refs),refs)
released = []
for p in tables.pop("A"):
    refs[p] -= 1
    if refs[p]==0:
        released.append(p)
assert released == [1,7] and refs[5] == 1
print(released, slot("B",4))
```

两个块表有 5 项，实际只占 4 个不同的物理块。A 结束后可重新分配 P1 和 P7，B 的第 5 个 Token 仍在 P3 的偏移 0。打开模拟器，关闭前缀复用后重做一遍，比较同一时刻可用页数。

## 页越小一定越好吗

对独占的长度 L 请求，末块浪费为 $\lceil L/B\rceil B-L$，最多 B−1 个槽位。小块减少内部碎片，也让前缀匹配更细，但块表更长、元数据与间接索引更多。大块对连续访问可能更友好，短请求却更容易用不满。页大小需要结合支持的注意力后端、真实长度分布和缓存命中情况评估。

分页缓解显存分配与碎片问题。一次完整上下文的解码仍要访问所需历史 K、V。用长上下文做基准时应同时看显存容量与每步读取的带宽。

[打开KV Cache 分页模拟器，逐项对照结果 →](../labs/pages.md)

## 自测

**基础题** 若块大小为 16，长度 33 的独占请求需要几块？

::: details 查看推导
3 块，48 个槽位中有 15 个暂未使用。它们可由同一请求继续追加。
:::

**进阶题** 为什么释放请求后，观察到的设备已分配显存可能完全不降？

::: details 查看解法
引擎常预先保留一整块 KV 池。请求结束改变池内的可分配页和引用数，不一定把显存退给设备驱动。应结合引擎的空闲块指标检查。
:::

## 代码与延伸阅读

- [本课的 Python 练习](https://github.com/adamw199112/AI_infra/blob/main/examples/lessons/30_paged_attention.py) · 只需 Python 3.10 或更高版本
- [PagedAttention 论文](https://arxiv.org/abs/2309.06180)
- [分配新物理块](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/core/block_pool.py#L269)
- [释放块与更新引用](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/core/block_pool.py#L349)
- [结束请求时归还缓存](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/core/kv_cache_manager.py#L335)
