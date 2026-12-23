---
view: article
order: 32
title: Prefix Caching 与推理性能调优
description: 比较冷缓存、重复前缀和不同前缀，联合分析命中 Token 比例、TTFT 与缓存容量。
section: engine
level: 挑战
minutes: 13
---

> 先读 [第 16 课 · 如何科学地对大模型进行压测？](./load-testing.md) 和 [第 30 课 · 图解 PagedAttention 与 KV Cache 分页](./paged-attention.md) 和 [第 31 课 · Continuous Batching 与 Chunked Prefill](./continuous-batching.md)

几十个请求都把同一份文档放在开头，只有最后的问题不同。服务每次都需要重新计算完整文档吗？想测出前缀缓存的收益，先确认输入到底共享了多少个可复用的 Token。

## 可以复用的边界在哪里

```mermaid
graph LR
    A[分词与分块] --> B[匹配连续前缀] --> C[引用已计算页] --> D[计算剩余位置]
```

自回归模型中，前面内容不会受未来问题影响。若模型、上下文、位置、适配器等相关条件一致，已经算好的完整前缀块可以直接复用。某段文字出现在不同的上文之后，即使字面完全相同，也不能简单共享那段隐藏状态。聊天模板、空格、时间戳和分词边界都可能改变首个不同的 Token。

固定看 vLLM v0.11.2 的 [get_computed_blocks](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/core/kv_cache_manager.py#L176)。这一版本在普通生成路径中把最长命中限制在请求长度减 1，保留取得 logits 所需的计算。再考虑整块对齐，即使两条提示完全相同，也可能需要重算整个末块。启用某些提示对数概率需求时还可能跳过读取缓存。

## 实验 · 先手算命中上限

假定使用标准全注意力、单组缓存、块大小 16，已有 A 的完整前缀，且未被淘汰。构造完全相同、只改最后一项和第一项不同三种输入。

```python
from itertools import takewhile
def reusable(old,new,block=16):
    same = sum(1 for _ in takewhile(lambda pair: pair[0]==pair[1],zip(old,new)))
    limit = min(same,max(0,len(new)-1))
    return limit//block*block
a = list(range(64))
tests = [a, a[:-1]+[99], [99]+a[1:], a+[100]]
hits = [reusable(a,b) for b in tests]
print(hits)
assert hits == [48,48,0,64]
```

相同的 64 Token 输入最多复用 48 个位置。若原文后追加一个问题 Token，则原来的四块全部能复用。这个例子也说明按“有过命中的请求数”计算的比例无法描述节省的工作量。

## 在本机做一组可复核的实验

在第 15 课服务命令末尾增加 `--enable-prefix-caching --block-size 16`，等服务就绪后运行[测量脚本](https://github.com/adamw199112/AI_infra/blob/main/examples/prefix_probe.py)。使用单个空闲实例，关闭其他流量。脚本仅访问本机 8000 端口，预热后依次执行两组各 12 条请求。每条使用 512 个前缀位置与 1 个变化的末尾 ID，固定输出上限与采样方式。

```bash
python examples/prefix_probe.py
```

脚本把首个非空文本事件记为客户端首字，单列每组第一条与后 11 条的中位数。再以 `--no-enable-prefix-caching` 重启同版本服务做关闭对照。不同轮次交换组顺序，必要时重启实例消除热缓存。合成 Token 只用于控制形状，实际收益还要在真实提示分布下重测。

## 怎样解释统计量

从 /metrics 读取前后两次的命中与查询计数，用增量之比计算 Token 命中率。若两组标签不同、进程重启、计数尚未刷新或分母为零，应标记本轮无效。假设每条查询都记录 513 个位置，第一条冷启动，其余 11 条各命中 512 个，则教学上限为 $5632/6156$，约 91.5%。这是一项预测，脚本输出才是本机观测。

高命中主要减少重复 Prefill。若输出很长，Decode 占了主要时间，总时延下降可能很小。把检索结果、动态日期等尽量放到稳定前缀后面时，要先证明模板语义不变。跨租户服务应保留恰当的隔离边界，并按服务策略限制共享。

[打开KV Cache 分页模拟器，逐项对照结果 →](../labs/pages.md)

## 自测

**基础题** 相同文本换了聊天模板，为什么缓存可能完全失效？

::: details 查看推导
模板可能在起始处插入新的角色 Token。比较渲染并分词后的 ID 序列，找到第一个差异所在的块。
:::

**进阶题** 命中率上升，TTFT 也上升，怎样排查？

::: details 查看解法
先比排队时间、并发和输入总长度，再比未命中 Token 数。长提示即使比例高也可能剩下大量未命中位置，还要看实例路由、抢占和是否有其他流量污染计数器。
:::

## 代码与延伸阅读

- [本课的 Python 练习](https://github.com/adamw199112/AI_infra/blob/main/examples/lessons/32_prefix_caching.py) · 只需 Python 3.10 或更高版本
- [限制最长命中并取得已计算块](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/core/kv_cache_manager.py#L196)
- [缓存完整块](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/core/block_pool.py#L196)
- [前缀查询和命中计数器](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/metrics/loggers.py#L518)
