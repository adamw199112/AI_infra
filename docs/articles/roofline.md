---
view: article
order: 6
title: 看懂 FLOPS、带宽与计算强度
description: 用 Roofline 模型算出一段程序的理论性能上限。
section: optimization
minutes: 7
---

两块 GPU 的峰值算力相差一倍，实际跑某个算子却几乎一样快。一个常见原因是，算术单元在等数据。Roofline 模型用两项硬件指标和一个程序特征，帮助我们判断哪项资源先到极限。

## 先把三个量分开

| 名称 | 单位 | 问题 |
| --- | --- | --- |
| 浮点运算量 $F$ | FLOP | 总共做了几次运算 |
| 计算性能 $P$ | FLOP/s | 每秒完成几次运算 |
| 显存带宽 $B$ | Byte/s | 每秒能从显存读写多少字节 |

工程里常用 FLOPS 表示每秒浮点运算次数。一次融合乘加执行一次乘法和一次加法，通常记为 2 FLOP。对比不同设备时，要核对数据精度、矩阵指令支持情况以及是否启用了结构化稀疏。

**计算强度** $I$ 是总运算量除以经过指定存储层的字节数 $Q$。这一课把边界放在显存和片上缓存之间。若改用 L2 的流量，就要配套使用 L2 的带宽。

$$
I=\frac{F}{Q},\qquad P\leq\min(P_{\mathrm{peak}},B I)
$$

## 找到曲线的拐点

假设某种计算精度的峰值为 120 TFLOP/s，显存带宽为 2 TB/s。两个数都用十进制的万亿为单位，直接相除可得拐点为 60 FLOP/Byte。

```mermaid
graph LR
    A[计算强度] --> B{低于拐点}
    B -->|是| C[关注数据复用]
    B -->|否| D[关注计算效率]
```

对于计算强度为 20 的算子，显存供给的上限是 40 TFLOP/s。把峰值算力提到 240，带宽不变，上限仍为 40。如果复用数据，把显存流量减半，强度升到 40，上限随之提高到 80。

## 实验：估算最快需要多久

```python
operations = 2e12       # FLOP
traffic = 100e9         # 字节
peak, bandwidth = 120e12, 2e12
intensity = operations / traffic
limit = min(peak, intensity * bandwidth)
time_ms = operations / limit * 1000
print(intensity, limit / 1e12, time_ms)
assert time_ms == 50
```

计算本身至少需要约 16.7 毫秒，搬运数据至少需要 50 毫秒。即使两者完美重叠，耗时也不会低于两项中的较大值。在 [Roofline 实验](../labs/roofline.md) 拖动强度，观察橙点何时进入水平部分。

## 从上限回到实测

若实测用时 100 毫秒，实际吞吐量就是 20 TFLOP/s，只达到上述上限的一半。下一步应核对真实访存字节数、合并访问效率、并发和同步开销。这个简化模型只能指出潜在的约束，不能直接证明运行时发生了什么。

## 自测

如果某算子计算强度为 100 FLOP/Byte，显存带宽翻倍后，这个模型给出的上限会怎样变化？

::: details 展开答案
翻倍前带宽所支持的性能为 200 TFLOP/s，已经超过算力上限。翻倍后整体上限仍为 120 TFLOP/s。若实测有明显改善，应重新检查所用强度、带宽和峰值假设。
:::

## 继续阅读

- [Roofline 模型技术报告](https://www.osti.gov/biblio/1407078)
- [NVIDIA Nsight Compute 的 Roofline 图表](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#roofline-charts)
