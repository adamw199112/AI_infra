---
view: article
order: 36
title: 深入理解 DeepSpeed ZeRO 的三个阶段
description: 逐项核算参数、梯度与优化器状态，结合通信和瞬时峰值做一次八卡训练规划。
section: collective
level: 挑战
minutes: 11
---

> 先读 [第 35 课 · 从零实现一个 PyTorch DDP 训练程序](./ddp.md) 和 [第 34 课 · NCCL、NVLink、PCIe 与 RDMA 怎么配合？](./gpu-interconnect.md) 和 [第 7 课 · 权重与显存](./model-memory.md)

计划在 8 张各有 24 GiB 显存的卡上训练一个 7B 稠密模型。有人估算每卡权重只需 1.63 GiB，认为肯定能放下。另一份预算却写着每卡要 104 GiB。两人可能都算对了某一项，但还没有回答训练能否启动。

## 先统一每个参数的字节数

```mermaid
graph LR
    A[每卡完整副本] --> B[分片优化器] --> C[分片梯度] --> D[按需收集参数]
```

用一个明确的混合精度 Adam 教学配置。每个参数包含 2 字节低精度权重、2 字节低精度梯度、4 字节 FP32 主权重以及两个 4 字节优化器矩。把主权重与两个矩合并记为 12 字节优化器相关状态。合计 16 字节。若实际使用 FP32 梯度、没有独立主权重或不同优化器，必须替换假设。

令 P 为参数个数，N 为数据并行组大小。表格只计算理想均匀分片后的持久模型状态，忽略对齐、激活、通信桶、分配器与临时收集。

|方案|低精度参数|梯度|优化器相关状态|
|---|---:|---:|---:|
|普通 DDP|2P|2P|12P|
|ZeRO-1|2P|2P|12P/N|
|ZeRO-2|2P|2P/N|12P/N|
|ZeRO-3|2P/N|2P/N|12P/N|

## 计算前后需要交换什么

第一阶段让各卡只负责一部分优化器状态。每张卡更新归自己管理的分片后，需要让其他副本得到更新参数。第二阶段还把梯度按负责范围分散，常用 Reduce-Scatter 把归约结果送到相应持有者。其余卡不必持续保存完整梯度。

第三阶段进一步切分参数。当某一层要执行时，按需收集其参数，计算结束后根据复用策略释放或暂留。反向再次用到同一层时可能要重新收集。较大的预取窗口可以隐藏等待，也会让更多完整层同时处于显存中。通信量需要按实际收集次数、桶、重叠和持久化策略分析。

## 实验 · 给 7B 模型做预算

假设参数数为十进制 70 亿，结果换算为二进制 GiB。分别计算 4 卡、8 卡、16 卡。

```python
P = 7_000_000_000
def state_gib(n):
    per_param = [16, 4+12/n, 2+14/n, 16/n]
    return [b*P/2**30 for b in per_param]
for n in [4,8,16]:
    print(n, [round(x,2) for x in state_gib(n)])
ddp,z1,z2,z3 = state_gib(8)
assert z3 < 24 < z2 < z1 < ddp
peak_example = z3 + 6 + 3 + 2.5
print("hypothetical peak GiB",round(peak_example,2))
assert peak_example > 24
```

八卡时四档依次约为 104.31、35.86、24.45、13.04 GiB。即使没有任何激活，ZeRO-2 也已经超过 24 GiB。ZeRO-3 在这组假设下只给其他开销留下约 10.96 GiB。若同一时刻还需 6 GiB 激活、3 GiB 临时收集和 2.5 GiB 其他缓冲，峰值约为 24.54 GiB，依然放不下。

## 用实验决定分片策略

从可复现的小批量出发，分别记录加载后、前向峰值、反向峰值和首次优化器更新后的显存。Adam 状态可能延迟创建，所以只跑前向并不能代表训练。下面给出要放入已有 DeepSpeed 训练配置的片段，完整训练还需模型、批量和优化器设置。

```json
{
  "zero_optimization": {
    "stage": 3,
    "overlap_comm": true,
    "contiguous_gradients": true
  }
}
```

如果峰值主要由激活造成，先缩小微批量或尝试激活检查点。若峰值来自参数收集，检查最大单层、预取规模和通信桶。CPU 或 NVMe 卸载可以释放设备空间，同时引入额外传输，应把吞吐量与等待时间一起记录。

## 结课实战 · 给出一份可复核的建议

复用上一课的全局批量和指标口径，写出一张有条件的选型表。列出状态预算、峰值余量、主要通信路径、每步耗时、每秒有效样本和数值校验。对上面的 8 × 24 GiB 场景，先把 ZeRO-3 作为候选，再验证激活与临时缓冲能否压进余量。只有同时满足正确性、显存和吞吐目标，配置才可以进入长时间训练。

[打开Ring AllReduce 模拟器，逐项对照结果 →](../labs/ring.md)

## 自测

**基础题** 为什么单纯增加数据并行卡数无法使 ZeRO-1 的每卡常驻状态趋近零？

::: details 查看推导
当 N 增大，优化器相关项缩小，但每卡依然保留 2P 权重与 2P 梯度。这个配置下极限为 4P 字节。
:::

**进阶题** 如果梯度改用 FP32，八卡 ZeRO-3 的持久状态会增加多少？

::: details 查看解法
每参数多 2 字节，分到 8 张卡，每卡多 70 亿 × 2 / 8 字节，约 1.63 GiB。还要重新评估通信缓冲的实际类型。
:::

## 代码与延伸阅读

- [本课的 Python 练习](https://github.com/adamw199112/AI_infra/blob/main/examples/lessons/36_zero.py) · 只需 Python 3.10 或更高版本
- [ZeRO 论文](https://arxiv.org/abs/1910.02054)
- [DeepSpeed ZeRO 配置说明](https://deepspeed.readthedocs.io/en/latest/zero3.html)
- [DeepSpeed 显存估算方法](https://deepspeed.readthedocs.io/en/latest/memory.html)
