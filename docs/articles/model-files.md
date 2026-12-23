---
view: article
order: 14
title: 从 Hugging Face 模型文件读懂模型结构
description: 解析 config.json、Safetensors 文件头和权重索引，分清参数个数与磁盘字节数。
section: deploy
level: 基础
minutes: 13
---

> 先读 [第 7 课 · 权重与显存](./model-memory.md) 和 [第 9 课 · Transformer](./transformer.md)

准备部署一个标称 7B 的模型，文件列表里却有四份权重和几十个配置项。四个文件是否意味着至少需要四张卡？在下载全部权重之前，可以先通过一层网络的形状把问题拆开。

## 在配置里找到宽度和层数

```mermaid
graph LR
    A[模型配置] --> B[张量形状] --> C[分片索引] --> D[存储预算]
```

打开固定修订的 `config.json`。先确认 `model_type` 和 `architectures`，查对应的模型实现。以常见的稠密解码器为例，记隐藏宽度为 $H$，查询头数为 $h_q$，键值头数为 $h_{kv}$，头维为 $d$，中间层宽度为 $I$。有显式 `head_dim` 时优先读它，不能一律用 $H/h_q$ 猜测。

|矩阵|常见存储形状（输出维在前）|参数数目|
|---|---|---|
|Q 投影|$(h_qd,H)$|$Hh_qd$|
|K、V 两个投影|各为 $(h_{kv}d,H)$|$2Hh_{kv}d$|
|输出投影|$(H,h_qd)$|$Hh_qd$|
|门控前馈层|两个上投影、一个下投影|$3HI$|

把每层权重乘以 `num_hidden_layers`，再加词表、归一化、可选偏置和输出层。对于共享输入输出嵌入的实现，词表矩阵只计一次。混合专家模型要先列出所有专家的常驻权重，再另外估算一次推理激活的专家数。

## 从总数追到一块张量

`model.safetensors.index.json` 的 `weight_map` 把参数名映射到文件名。文件分片是便于存储与传输的安排，运行时的张量并行度由引擎另行决定。每个 Safetensors 文件开头 8 字节以小端无符号整数编码头长度，后续 JSON 描述 dtype、shape 和相对数据区起点的半开区间。

## 实验 · 只解析一段文件头

构造一个缩小的 BF16 查询矩阵，检查区间字节数能否和维度相互印证。例子故意不创建权重数据区。

```python
import json, math, struct
config = json.loads('{"hidden_size":64,"num_attention_heads":4,'
                    '"num_key_value_heads":2,"intermediate_size":160}')
h, q = config["hidden_size"], config["num_attention_heads"]
kv, mid = config["num_key_value_heads"], config["intermediate_size"]
d = h // q
layer = 2*h*d*(q+kv) + 3*h*mid
header = {"q_proj.weight": {"dtype":"BF16", "shape":[q*d,h],
                            "data_offsets":[0,8192]}}
raw = json.dumps(header).encode()
prefix = struct.pack("<Q",len(raw)) + raw
size, = struct.unpack("<Q",prefix[:8])
tensor = json.loads(prefix[8:8+size])["q_proj.weight"]
start, end = tensor["data_offsets"]
print(layer, tensor, 8+size+start)
assert end-start == 2*math.prod(tensor["shape"])
assert layer == 43008
```

四个注意力投影共 12,288 个参数，三个前馈投影共 30,720 个。Q 占 4,096 个参数，也就是 8,192 字节。把键值头数增加到 4，观察哪些矩阵会变大。这里的估算不含偏置和归一化层。

## 真正的仓库怎样核账

1. 记录模型 ID 和不可变修订号，读取配置和索引。若模型没有索引，检查是否只有单个权重文件。
2. 用官方 Safetensors 库打开可信文件的元信息，逐个核对张量名、形状、数据类型和偏移量。上面的程序只用于理解布局，面对外部文件还需验证头长度、边界与数据完整性。
3. 汇总每个分片的数据区大小，检查与索引的总字节数是否一致。量化模型可能包含比例因子、零点和打包后的整数，直接把文件大小除以 2 会误算。
4. 给运行时单独列账。加载过程中可能做类型转换或重排，常驻权重之外还需要 KV、激活、临时工作区和运行库。把账面值同空载、加载后、满负载三次显存快照对照，定位差额。

分词器文件决定字符串如何映射到 ID。聊天模板可能插入角色标记，输入长度也会随之改变。只更换权重而沿用其他版本的模板，可能在接口成功返回的同时悄悄损害输出质量。

[打开显存计算器，逐项对照结果 →](../labs/memory.md)

## 自测

**基础题** 键值头数从 2 变为 4，每层多多少参数？

::: details 查看推导
K、V 各增加 2 × 16 × 64 个参数，共多 4,096 个。Q 和输出投影保持原状。
:::

**进阶题** 若词表有 32,000 项，宽度为 64，改用独立输出头会增加多少 BF16 存储？

::: details 查看解法
忽略偏置，增加 2,048,000 个参数，合 4,096,000 字节，约 3.91 MiB。还要确认加载器是否真正共享了原先的存储。
:::

## 代码与延伸阅读

- [本课的 Python 练习](https://github.com/adamw199112/AI_infra/blob/main/examples/lessons/14_model_files.py) · 只需 Python 3.10 或更高版本
- [Hugging Face 分片检查点](https://huggingface.co/docs/transformers/en/models)
- [Safetensors 文件格式](https://github.com/huggingface/safetensors#format)
