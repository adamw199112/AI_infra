---
view: article
order: 21
title: Triton 入门，用 Python 写第一个 GPU 算子
description: 从 program_id、指针偏移和 Mask 出发，用 4 个程序处理 1,003 个元素。
section: triton
level: 基础
minutes: 18
---

> 先读 [第 17 课 · 从零编写第一个 CUDA Kernel](./cuda-vector-add.md) 和 [第 19 课 · GPU 访存优化实战](./memory-access.md)

上一组课程里，我们给每个 CUDA 线程分配一个输出。换到 Triton，一行 `tl.arange(0, 256)` 就能写出 256 个位置。这是否意味着底层恰好启动了 256 个线程？

## 先画程序负责的区域

```mermaid
graph LR
    A[主机启动网格] --> B[程序编号] --> C[成组加载] --> D[掩码写回]
```

Triton 的一个 program instance 处理一块数据，程序员描述块上的运算和地址，编译器决定这些元素怎样分布到线程、向量指令和寄存器。启动时给出的 grid 指定实例数。`num_warps` 影响每个实例的并行资源，与块内元素数可以分别选择。这里的代码由编译器生成设备程序，Python 主机负责准备参数和提交任务。

给两个连续的一维张量 X、Y 做加法，输出 Out。记块宽为 $B$，程序编号为 $p$，局部位置为 $j$。对应全局下标为 $i=pB+j$。把 $i$ 加到类型化指针上时偏移以元素为单位。一个 FP16 元素占两字节，手动再乘 2 就会跨过隔壁的值。

## 有效位置决定能否访问

先算 `keep = i < n`，将它同时交给两个 load 和一个 store。无效位置的加载值由 other 指定。在逐元素运算中无效结果最终不会写回。在归约运算中，填充值还必须符合运算的单位元。求和填 0，最大值归约要考虑负无穷。

`tl.where` 可以在已经得到的值之间选择。把越界加载塞进其中一个分支，仍可能执行该加载。真正阻止访存的是 `tl.load` 或 `tl.store` 本身的 mask。

## 实验 · 精确定位尾块

用纯 Python 构造一个和 Triton 一样的地址集合。保留下标序列来检查覆盖次序，避免只比总和而漏掉一次重复访问。

```python
n, width = 1003, 256
seen = []
for p in range((n+width-1)//width):
    idx = [p*width+j for j in range(width)]
    valid = [i for i in idx if i<n]
    print(p, valid[0], valid[-1], len(valid))
    seen.extend(valid)
assert seen == list(range(n))
assert len(valid) == 235
```

最后一个实例从 768 开始，235 个位置有效。把块宽改成 128，最后一个实例从 896 开始，有效长度为 107。两次都应当覆盖相同的输出集合。这个实验沿编号顺序枚举，设备可以任意顺序执行这些独立实例。

## 从正确走到快

在三种块宽下比较同一输入，分别记录有效输出、编译耗时和稳态耗时。块宽过小会增加实例数，过大可能增加寄存器压力。把首次 JIT 编译分开，因为在线服务的冷启动和每天重复数百万次的内核执行对应两种不同的成本。

## 读代码并复现

```py
@triton.jit
def add_kernel(X, Y, Out, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    keep = i < n
    x = tl.load(X + i, mask=keep, other=0.0)
    y = tl.load(Y + i, mask=keep, other=0.0)
    tl.store(Out + i, x + y, mask=keep)
```

对照 CUDA 版本看第一个下标如何从单个整数变成向量。BLOCK 是编译期常量，宿主按向上取整设置网格。示例固定为 256，输入和输出均为连续 FP16 数组。

[完整程序与 PyTorch 对照](https://github.com/adamw199112/AI_infra/blob/main/examples/gpu/kernels.py) 包含输入构造、误差断言和可选计时。在仓库根目录运行，环境配置见 [examples](https://github.com/adamw199112/AI_infra/tree/main/examples)。第一条命令只检查计算，第二条命令需要兼容的 NVIDIA GPU。

```bash
TRITON_INTERPRET=1 python examples/gpu/kernels.py add
python examples/gpu/kernels.py add --bench
```

**配套练习** 打开 [Triton Puzzles 笔记本](https://github.com/adamw199112/Triton-Puzzles/blob/main/Triton-Puzzles.ipynb)，先做第 1、2 题，再在第 4 题把掩码扩展到两个维度。

[打开GPU 线程调度模拟器，逐项对照结果 →](../labs/warps.md)

## 自测

**基础题** 为什么输出长度不整除块宽时不能只给 store 加掩码？

::: details 查看推导
越界的输入在写回之前就已经被读取。即使 store 正确屏蔽，也无法补救非法读取。
:::

**进阶题** 输入是二维矩阵的第 3 列视图，需要怎样调整地址？

::: details 查看解法
从这一列的起始指针出发，使用逻辑行号乘真实行步长，再分别处理各输入和输出的步长。简单示例只接受连续张量。
:::

## 代码与延伸阅读

- [本课的 Python 练习](https://github.com/adamw199112/AI_infra/blob/main/examples/lessons/21_triton_intro.py) · 只需 Python 3.10 或更高版本
- [Triton 官方向量加法教程](https://triton-lang.org/main/getting-started/tutorials/01-vector-add.html)
