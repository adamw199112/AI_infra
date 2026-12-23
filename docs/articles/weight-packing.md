---
view: article
order: 37
title: 把权重压到 INT4，真实存储能省多少？
description: 亲手把两个权重装进一个字节，再把分组尺度、尾部填充和未量化参数加回账本。
section: quant
level: 基础
minutes: 12
---

> 先读 [第 7 课 · 权重与显存](./model-memory.md) 和 [第 14 课 · 从 Hugging Face 模型文件读懂模型结构](./model-files.md)

一个 7B 模型有 70 亿个参数。换成 4 位，直接除以二得到 35 亿字节。为什么工程师仍会追问量化格式、分组大小和保留了哪些层？从一行只有八个数字的权重开始，就可以看出差额从哪里来。

## 先约定数字的含义

```mermaid
graph LR
    A[浮点权重] --> B[分组与缩放] --> C[整数编码] --> D[打包字节] --> E[读取并还原]
```

以一个线性层为例，权重矩阵有 M 行、K 列，每行产生一个输出通道。把同一行沿 K 方向切成小组，每组共享一个正尺度 s。这里采用对称、零点为零的数学表示，用 −7 到 7 表示 15 个等间距等级。最大绝对值映射到 7，故意空出一个编码。其他格式可能使用全部 16 个等级，甚至使用非均匀码表。

$$
s=\max_i |w_i| / 7,\qquad
q_i=\operatorname{clip}(\operatorname{round}(w_i/s),-7,7),\qquad
\hat w_i=sq_i
$$

全零组把尺度设为 1，整数全部为零。解码后仍然精确得到零。这里约定遇到中点向偶数舍入。W4A16 中 W 指权重，A 指激活。仅看到这个名称，还无法判断矩阵乘法内部用什么类型累加，或者是否会先展开完整的浮点权重。

## 一行权重的物理布局

为了让负数也能放进一个无符号半字节，先存 `q + 7`。相邻两个编码按先低后高的顺序组合。选择 q 为 −7 和 7 时，两个编码为 0 和 14，打包的十六进制字节就是 E0。读取时低四位做掩码，高四位右移，解码后分别减 7。

不同实现可能把多行交错存放，以便向量化读取。复制别人的权重文件之前，先确认通道次序、组方向、尺度类型、零点约定和打包顺序。能加载文件只检查了其中一小部分。

## 实验 · 两个半字节能否还原

下面用一份独立的尺度和一个偶数长度的分组。把尺度也实际序列化成小端半精度浮点数。

```python
import struct

w = [-1.75, 1.75, .51, -.49, 0., .74, -.74, .26]
scale = max(map(abs, w))/7 or 1.
header = struct.pack("<e", scale)
s, = struct.unpack("<e", header)
codes = [min(7, max(-7, round(x/s))) + 7 for x in w]
data = bytes(a | (b << 4) for a,b in zip(codes[::2], codes[1::2]))
unpacked = [c for b in data for c in (b & 15, b >> 4)]
restored = [(c-7)*s for c in unpacked]
print(data.hex(), len(data)+len(header), restored)
assert data[0] == 0xe0 and unpacked == codes
assert max(abs(x-y) for x,y in zip(w,restored)) <= s/2
```

输出的第一字节是 e0。8 个权重占 4 字节，尺度再占 2 字节，共 6 字节。和 16 字节的 FP16 原向量相比，实际压缩倍数为 2.67。打包与拆包完全可逆，舍入已经发生在取得整数之前。

## 如何估算整层

假设 K 能被偶数分组长度 G 整除，每组一个 FP16 尺度，无额外零点。一个权重平均占 $0.5+2/G$ 字节。取一层 4,096 × 4,096 权重，结果如下。

|表示|整数或浮点数据|附加尺度|总大小|
|---|---:|---:|---:|
|FP16|32 MiB|0|32 MiB|
|INT4，每 128 个一组|8 MiB|0.25 MiB|8.25 MiB|
|INT4，每 32 个一组|8 MiB|1 MiB|9 MiB|

若每行末尾按完整组填充，应先把 K 向上取整到 G 的倍数。若采用紧凑尾组，就要按每组实际长度向上取整计算字节，再加尺度。这两种格式的账不能混用。

## 从存储预算到显存预算

逐个列出线性层、词嵌入、归一化、偏置和输出头的实际存储方式。共享权重只计算底层存储一次。运行时再单列 KV Cache、工作区和重排副本。若加载器先把 INT4 还原为 FP32 常驻，磁盘省下的空间并不会等比例反映在运行显存中。

[第 43 课的代码](https://github.com/adamw199112/AI_infra/blob/main/examples/inference/run.py) 实际执行打包和解包，之后以还原权重做前向。它适合核对数据体积和精度。若要评估速度，还需要选定真正消费压缩表示的内核。

[打开量化误差实验室，逐项对照结果 →](../labs/quantization.md)

## 自测

**基础题** 一行 130 个权重，按 128 个一组并把最后一组补满，要多少字节？

::: details 查看推导
两组一共 256 个整数码，装入 128 字节。两个 FP16 尺度共 4 字节，合计 132 字节。若采用紧凑尾组，则为 65 加 4，共 69 字节。
:::

**进阶题** 把 FP16 变为 INT4，为什么有可能让一次很小的矩阵乘更慢？

::: details 查看解法
节省的读流量很小，提取整数码、广播尺度和数据重排却有固定成本。测同一输入的端到端时间时，还应把加载转换和稳态内核时间分别记录。
:::

## 代码与延伸阅读

- [本课的 Python 练习](https://github.com/adamw199112/AI_infra/blob/main/examples/lessons/37_weight_packing.py) · 只需 Python 3.10 或更高版本
- [TorchAO 量化实现与示例](https://github.com/pytorch/ao)
- [Python struct 的二进制格式](https://docs.python.org/3/library/struct.html)
