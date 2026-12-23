---
view: article
order: 79
title: AOTAutograd 要给反向图留下什么？
description: 手算一个有两个输出的向量雅可比积，比较保存掩码、保留激活与重新计算，再核对 PyTorch 生成的前后向图。
section: inductor
level: 进阶
minutes: 15
---

> 先读 [第 77 课 · TorchDynamo 捕获计算图](./dynamo-graph.md) 和 [第 78 课 · 输入形状与守卫](./shape-guards.md)

一个 Python 函数只返回一条 FP32 数组。开启梯度后，在编译日志里却读到 `return (relu, le)`，其中 `le` 是一条布尔数组。为什么编译器要多返回它？调用者能看到它吗？从一个只有三个算子的例子开始。

## 谁在调用前向图和反向图

```mermaid
graph LR
    A[捕获的张量计算] --> B[构造前向与反向联合图]
    B --> C[前向图]
    B --> D[反向图]
    C --> E[用户输出]
    C --> F[供反向使用的值]
    F --> D
    G[上游梯度] --> D
    D --> H[输入梯度]
```

在常见的 `torch.compile` 训练路径中，TorchDynamo 捕获一段张量计算。AOTAutograd 借助自动求导追踪它对应的梯度计算，把前向和反向的依赖放在一起分析，再决定如何分开执行。这样后端可以分别优化两张图，并让前向提供反向所需的值。

这里的 AOT 强调能在实际反向执行之前得到反向计算的表示。它不要求整个 Python 训练程序在启动前就编译完。后端可能到第一次求梯度时才编译反向内核。数据加载、优化器更新以及其他图段也可能留在编译区间外。

运行前向图时，框架只把用户约定的结果交还调用者，并为自动求导保存额外状态。等调用者提供上游梯度，自动求导引擎才能执行对应的反向计算。日志中前向图的返回值因而可能比原函数多。

## 手算一份上游梯度

给定向量 $x$，所有运算都逐元素执行。先算 $u=2x$、$v=u+1$，最后得到 $y=\max(v,0)$。本例只考虑有限输入，在 $v=0$ 处采用 PyTorch ReLU 的反向约定，导数取零。

假设下游损失传回 $g_y=\partial L/\partial y$。每个位置的输入梯度为

$$
g_x=2\,g_y\,\mathbf{1}_{v>0}
$$

如果调用者还拿到 $u$，并直接从这条输出路径传回一份梯度 $g_u$，它会与 ReLU 路径的梯度在乘法处汇合。

$$
g_x=2\left(g_y\,\mathbf{1}_{v>0}+g_u\right)
$$

这里的 $g_u$ 只表示第二个输出收到的那份上游梯度。若把它误当作包含 ReLU 路径的总梯度，再相加就会算重。在矩阵记号中，这种从输出方向的权重得到输入梯度的操作称为向量雅可比积（VJP）。反向计算可以直接得到结果，无需构造完整的雅可比矩阵。

|输入 x|中间值 v|输出 y|上游梯度 $g_y$|只返回 y 的 $g_x$|额外返回 u，且 $g_u=0.25$|
|---:|---:|---:|---:|---:|---:|
|−1|−1|0|−2|0|0.5|
|−0.5|0|0|3|0|0.5|
|0|1|1|−4|−8|−7.5|
|0.5|2|2|5|10|10.5|

第二行尤其重要。ReLU 路径在零处没有传回梯度，另一条路径仍能贡献 0.5。

## 实验 · 保留一个判断结果，还是重算一次

一种方案在前向时留下布尔掩码，标明哪些位置应阻断梯度。另一种方案在反向时从原始输入重新计算这个判断。下面用标准库核对两条路径，并用线性损失的中心差分检查平滑位置。

```python
x = [-1.0, -0.5, 0.0, 0.5]
dy = [-2, 3, -4, 5]
du = [0.25] * len(x)
y = [max(2*t + 1, 0) for t in x]
blocked = [t <= 0 for t in y]

def vjp(mask, extra):
    return [2 * ((0 if stop else g) + h)
            for stop, g, h in zip(mask, dy, extra, strict=True)]

saved = vjp(blocked, du)
recomputed = vjp([2*t + 1 <= 0 for t in x], du)
assert saved == recomputed == [0.5, 0.5, -7.5, 10.5]
assert vjp(blocked, [0]*4) == [0, 0, -8, 10]

def loss(t, i):
    return dy[i] * max(2*t + 1, 0) + du[i] * (2*t)

eps = 2**-12
for i, t in enumerate(x):
    slope = (loss(t+eps, i) - loss(t-eps, i)) / (2*eps)
    print(i, saved[i], slope)
    if t != -0.5:
        assert slope == saved[i]
    else:
        assert slope == 3.5 and saved[i] == 0.5
```

在 $x=-0.5$ 的位置，左右两侧斜率分别是 0.5 和 6.5。中心差分跨过折点，给出两者平均值 3.5。这个点没有唯一的数学导数，应单独核对框架约定。例中的其他位置远离折点，输入和步长都可用二进制精确表示。

## 算一算反向之前需要保留多少数据

把数组放大到 262,144 个元素。FP32 每个元素 4 字节，一条数组占 1 MiB。若每个布尔值占 1 字节，一条掩码占 256 KiB。只考虑反向取回判断依据的几种选择。

|保留的依据|对应张量大小|反向还要做什么|
|---|---:|---|
|前向结果 y|1 MiB|比较 y 是否大于零|
|布尔掩码|256 KiB|直接用掩码选择梯度|
|原始输入 x|1 MiB|重算乘法、加法和判断|

张量大小不等于新增分配。若调用者本来就会一直持有 y，保存它的引用可能无需额外复制。若 x 原本可以很早释放，为了重算而保留 x 反倒可能提高峰值。比较策略时还要看这些值在哪个时刻能释放，哪些计算能和别的操作融合。

编译器可以通过对联合图分区，在保存数据和重算部分节点之间做取舍。某些分区器会优先考虑便宜的逐点计算。随机数状态、别名、原地修改和算子成本都会限制可选方案。手动激活检查点则由程序选择重算区域，两种机制可能一起生效。

## 在真实的 AOT 图里找到掩码

[完整实验程序](https://github.com/adamw199112/AI_infra/blob/main/examples/compiler/inductor.py)使用 CPU 和 `backend="inductor"`，需要 PyTorch 和可用的 C++ 工具链。[下一课](./inductor-fusion.md)给出环境和生成代码的检查方法。先从仓库根目录运行下面的命令，查看图的输入和返回值。命令给这次编译单独分配临时缓存目录，避免命中旧缓存后看不到图记录。

```bash
TORCHINDUCTOR_CACHE_DIR="$(mktemp -d)" TORCHINDUCTOR_COMPILE_THREADS=1 \
  OMP_NUM_THREADS=1 TORCH_LOGS=aot_graphs,output_code \
  python3 examples/compiler/inductor.py 2> inductor.log
grep -E 'Forward graph|Backward graph|aten.le.Scalar|aten.where.self|return \(' inductor.log
```

本次在 PyTorch 2.8.0+cpu 上，先运行两个不求梯度的前向，再测试需要梯度的单输出和双输出版本。在训练的单输出图中可以读到以下依赖，已省略类型标注和无关节点。

```text
le = torch.ops.aten.le.Scalar(relu, 0)
return (relu, le)
```

反向图接收 `le` 与 `tangents_1`。后者是调用者通过 `torch.autograd.grad` 传入的上游梯度。图中 `aten.where.self` 在掩码为真时选零，其余位置选上游梯度，然后乘 2。双输出前向返回 `(relu, mul, le)`，反向还要接收另一份上游梯度。Python 调用者仍然只拿到 y 和 u。

这是该版本、该后端和这组输入下观察到的分区。其他配置可能保留不同张量。遇到错误时，可依次用 `backend="eager"` 检查 Dynamo 捕获，用 `"aot_eager"` 检查自动求导图，再用 `"inductor"` 检查生成代码。比较时每次都要运行求梯度的路径。

## 自测

**基础题** 如果两个输出都要用，但第二个输出的上游梯度全是零，输入梯度会变化吗？

::: details 查看推导
不会。令公式中的 $g_u=0$ 就回到单输出情形。但调用者仍需要拿到 u，前向仍可能多写一条完整数组。
:::

**进阶题** 看见掩码占 256 KiB，可以断言比保留 y 少用了 768 KiB 峰值内存吗？

::: details 查看解法
还要看 y 是否因其他用途继续保留，以及峰值发生的时刻。若 y 本来就必须存在，额外保存一个掩码可能会增加占用。应比较两种方案的实际张量生命周期与峰值。
:::

## 代码与延伸阅读

- [本课的 Python 练习](https://github.com/adamw199112/AI_infra/blob/main/examples/lessons/79_aot_autograd.py) · 只需 Python 3.10 或更高版本
- [PyTorch 2.8 编译训练与前后向图分区](https://docs.pytorch.org/docs/2.8/torch.compiler_faq.html)
- [torch.autograd.grad 的输入与向量雅可比积](https://docs.pytorch.org/docs/2.8/generated/torch.autograd.grad.html)
- [PyTorch 关于激活检查点与最小割分区的说明](https://pytorch.org/blog/activation-checkpointing-techniques/)
