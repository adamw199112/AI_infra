---
view: article
order: 43
title: CPU 实测，INT4 的正确率相同意味着什么？
description: 训练一个双层 Transformer，实测五种权重表示的字节数、困惑度、正确率与预测一致率。
section: inference-project
level: 进阶
minutes: 12
---

> 先读 [第 37 课 · 把权重压到 INT4，真实存储能省多少？](./weight-packing.md) 和 [第 39 课 · 读懂 GPTQ 和 AWQ 的优化目标](./gptq-awq.md)

我们拿到两份成绩单。原模型在 975 个位置答对了 921 次，一种 INT4 配置也答对了 921 次。可以直接替换原模型吗？这次用一个能在普通 CPU 上训练的微型任务复查每一项。

## 设计一个不依赖外部模型的任务

```mermaid
graph LR
    A[生成训练序列] --> B[训练浮点基线] --> C[打包再还原] --> D[统一评估] --> E[按预算决策]
```

词表是 0 到 31。任取起点，每一步加 1、2、3 或 5 中的某个固定步长，超过 31 就按 32 取余。例如从 28 开始、步长为 3，可以得到 28、31、2、5。每行含 41 个数。模型每次读入前 40 个位置，根据已见的真实前缀预测下一项。

32 个起点和 4 个步长共生成 128 条序列。起点加步长能被 5 整除的 25 条作为测试集，其余 103 条用于训练。切分只隔离起点与步长的组合，序列之间仍有重叠片段。这是为了展示评估流程设计的合成任务，不能衡量自然语言理解能力。

第一个位置只知道起点，不能唯一确定步长。训练使用全部目标，评估时对每行跳过这个有歧义的预测，保留后面 39 个位置，总数为 $25\times39=975$。各版本都看到相同的真实前缀，避免早期一次预测错误改变后续输入。

## 配置和复现

实验运行于 Linux x86-64、Intel Xeon Platinum 8573C、Python 3.12.14、PyTorch 2.8.0+cpu。PyTorch 计算线程数为 1，随机种子 37。两层因果 Transformer 有 4 个头、隐藏宽度 64、前馈宽度 128，共 73,216 个参数。AdamW 学习率 0.003，每批 16 条，训练 300 步。

在仓库根目录创建独立环境。命令会同时生成本课与下一课的数据，首次安装依赖需要联网。之后运行无需下载权重或语料。

```bash
python3.12 -m venv .venv-inference
source .venv-inference/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy==1.26.4
python examples/inference/run.py > my-run.json
```

[完整实验程序](https://github.com/adamw199112/AI_infra/blob/main/examples/inference/run.py) 和 [原始 JSON 记录](https://github.com/adamw199112/AI_infra/blob/main/examples/inference/results.json) 随课程一起提供。

## 实验 · 从计数重算百分比

每个候选都从同一份训练完成的模型复制。仅压缩线性层的权重，嵌入、偏置和归一化参数保持 FP32。整数码实际装入字节，尺度存为 FP16。程序检查拆包后的码，再还原成 FP32 做前向。先只用标准库复算两个同分结果。

```python
from math import exp
positions = 25*39
rows = [
    ("FP32", 292864, 921, 0, 0.19625301659107208),
    ("INT4-G16", 64768, 921, 12, 0.20338569581508636),
]
for name, size, correct, changed, nll in rows:
    print(name, size/1024, correct/positions, 1-changed/positions, exp(nll))
assert rows[0][2] == rows[1][2] and rows[1][3] > 0
assert rows[0][1]/rows[1][1] > 4.5
```

|权重表示|数据 KiB|困惑度|正确率|和 FP32 一致率|
|---|---:|---:|---:|---:|
|FP32|286.00|1.2168|94.46%|100.00%|
|INT8 逐行|89.81|1.2165|94.36%|99.90%|
|INT4 逐行|56.81|1.2439|93.44%|98.46%|
|INT4 组长 32|59.13|1.2314|94.15%|98.36%|
|INT4 组长 16|63.25|1.2255|94.46%|98.77%|

## 四列指标给出不同答案

数据列来自张量实际编码字节数与未量化参数之和，不含文件头、激活、打包临时副本和运行库。组长 16 时数据缩小约 4.52 倍。此处浮点基线为 FP32，且没有测量低位内核的运行速度。

正确率看预测是否等于真实标签，一致率看是否等于原模型的选择。组长 16 时有 12 个位置改变选择，其中可能有由错到对、由对到错，或在两个错误选项之间切换。只凭两份总分无法还原三类计数。困惑度是平均负对数似然的指数，真实标签的概率变动也会影响它。即使最大的那个分数没换位置，概率质量仍可能改变。

## 给出一个可以推翻的决策

给本实验设定数据体积最多 64 KiB，困惑度相对基线增加不超过 1%，逐项一致率至少 98.5%。在这张表中，INT4 组长 16 满足三项。将一致率要求提高到 99%，则所有容量达标的候选都会落选。

这是一次固定种子的结果。要判断差异能否推广，应重新划分样本并换多个训练种子，独立核对质量。若关心生成时的累计偏移，还需做自由生成对照。下节将固定浮点模型，只改变解码策略。

[打开量化误差实验室，逐项对照结果 →](../labs/quantization.md)

## 自测

**基础题** 为什么这里不将模型权重体积的缩小倍数写成加速倍数？

::: details 查看推导
程序解包后使用 FP32 计算，测到的是表示大小和数值改变。测算实际提速还需在目标硬件运行对应的量化内核，并把数据转换纳入计时。
:::

**进阶题** 如何直接数出由对变错的次数？

::: details 查看解法
保存浮点和量化的逐位置预测与标签。先选出浮点预测等于标签的位置，再在其中统计量化预测不等于标签的数目。另行统计由错变对和两边都错误但选择不同的位置，三项之和应为 12。
:::

## 代码与延伸阅读

- [本课的 Python 练习](https://github.com/adamw199112/AI_infra/blob/main/examples/lessons/43_quantization_benchmark.py) · 只需 Python 3.10 或更高版本
- [PyTorch 交叉熵](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html)
- [PyTorch 可复现性说明](https://docs.pytorch.org/docs/stable/notes/randomness.html)
