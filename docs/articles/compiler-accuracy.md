---
view: article
order: 83
title: 编译前后输出相同，梯度也一定相同吗？
description: 用同一组输入对照 eager 与 Inductor，检查转置视图和边界值。构造前向值相同、反向梯度不同的负例，检验测试能否发现错误。
section: compile-eval
level: 实战
minutes: 14
---

> 先读 [第 79 课 · AOTAutograd 的反向图](./aot-autograd.md)、[第 80 课 · 逐点融合](./inductor-fusion.md) 和 [第 82 课 · 优化顺序](./mlir-passes.md)

同事给出一个等价改写。原函数是 `torch.relu(2*x + 1)`，新函数是 `torch.clamp_min(2*x + 1, 0)`。试了 1 万个随机输入，前向结果全都一样。这个改写能直接用于训练吗？

先拿一个精心挑选的数来试。令 $x=-0.5$，两边进入激活函数前的值正好是 0。在 PyTorch 2.8.0 的 CPU 实验里，两个函数都返回 0。对输入求导，前者给出 0，后者给出 2。

## 在拐点处，前向值没法决定梯度

记 $z=2x+1$。当 $z<0$，输出在附近恒为零。当 $z>0$，输出在附近等于 $z$。在 $z=0$ 处左右导数不同，数学上没有唯一导数。自动微分系统需为反向传播选择一个约定。

对输入的梯度还要乘上 $z$ 对 $x$ 的导数 2。令上游传入的梯度为 1，手算三行。

|输入 x|激活前 z|两者的输出|ReLU 的输入梯度|clamp_min 的输入梯度|
|---:|---:|---:|---:|---:|
|−0.75|−0.5|0|0|0|
|−0.50|0|0|0|2|
|−0.25|0.5|0.5|2|2|

这组负例是我们**主动换了算子**。它用来检验测试是否足够敏感。实际编译验收要保持源函数不变，分别跑 eager 和编译版。若只抽连续分布的随机数，很容易错过恰好等于阈值的样本。

```mermaid
graph TD
    A[同一份输入与上游梯度] --> B[原函数直接执行]
    A --> C[原函数编译执行]
    B --> D[对照输出和输入梯度]
    C --> D
    E[故意更换拐点约定] --> F[确认测试能抓到错误]
    D --> G[记录输入与容差]
    F --> G
```

## 不要让所有位置都乘以 1

多维输出 $y$ 的梯度测试需要指定上游向量 $v$。可以先把它们加权成一个标量 $L=\sum_i v_i y_i$，再求 $\partial L/\partial x$，这就是向量雅可比积。PyTorch 的 `torch.autograd.grad(y, x, grad_outputs=v)` 可以直接完成这一步。

如果只比较 `y.sum()`，上游向量的每个分量都等于 1。假设某次错误改写把两个输出位置的梯度交换了，两个 1 对调后依然是 1。换成不相等的权重，就有机会发现问题。一次向量雅可比积只检查一个方向，重要的算子可以再试多个方向或分别检查每个输出。

### 用标准库复现负例

这次把权重依次设为 1、2、3。先预测中心点的梯度差，再运行程序。`close` 的第二个参数固定是参考值。

```python
from math import isfinite

def close(actual, reference, atol=1e-6, rtol=1e-5):
    return (isfinite(actual) and isfinite(reference)
            and abs(actual - reference) <= atol + rtol * abs(reference))

def value_and_vjp(x, weight, use_clamp):
    z = 2 * x + 1
    active = z >= 0 if use_clamp else z > 0
    return max(z, 0), 2 * weight if active else 0

xs = [-0.75, -0.5, -0.25]
for weight, x in enumerate(xs, start=1):
    y, grad = value_and_vjp(x, weight, False)
    other, other_grad = value_and_vjp(x, weight, True)
    assert close(other, y)
    print(x, y, grad, other_grad)
    assert close(other_grad, grad) == (x != -0.5)

assert close(1000.005, 1000)
assert not close(0.005, 0)
assert not close(float("nan"), 0)
```

```text
-0.75 0 0 0
-0.5 0.0 0 4
-0.25 0.5 6 6
```

第二行的差变成了 4，因为该位置的权重是 2。若把第二个样本删掉，这个故意改错的版本就能通过剩下两次检查。

## 为每项误差指定参考值

用 $r$ 表示参考值，$a$ 表示待测值。对有限浮点数，逐元素检查

$$
|a-r| \leq \mathrm{atol} + \mathrm{rtol}\,|r|
$$

本例取绝对容差 $10^{-6}$、相对容差 $10^{-5}$。当参考值为 1000 时，误差 0.005 仍在界内。参考值为零时，同样的误差就会失败。不能只看一组张量的最大相对误差，也不能只比较总和。一个位置偏大、另一个位置偏小，总和可能恰好相同。

先核对形状、类型和设备，再检查数值。这个函数的测试输入应该只产生有限值，因此遇到 NaN 或无穷值就立刻报错。若目标函数允许特殊值，例如掩码位置有负无穷，应为这些位置单独写出规则。低精度、长归约和不同累加顺序还需要单独制定误差预算。

## 在 CPU 上验证真正的编译结果

按[运行说明](https://github.com/adamw199112/AI_infra/blob/main/examples/README.md#第七期编译器实验)准备环境，运行[完整检查程序](https://github.com/adamw199112/AI_infra/blob/main/examples/compiler/accuracy.py)。

```bash
OMP_NUM_THREADS=1 python examples/compiler/accuracy.py
```

程序先用原始 ReLU 函数分别做 eager 和 `torch.compile`，逐项检查前向值与输入梯度。它对两次计算分别建立自动微分图，用 `autograd.grad` 返回梯度，避免复用累积在 `.grad` 中的旧值。最后单独执行负例，确认梯度差存在。

```text
contiguous (2, 3) (3, 1) forward + gradient OK
transposed (3, 2) (1, 3) forward + gradient OK
singleton (1, 3) (3, 1) forward + gradient OK
x=-0.5: same value 0.0 gradients 0.0 2.0
```

括号里依次是形状和步幅。转置后，沿第一维移动一次只需跨过一个元素，第二维则要跨三个。若先对输入调用 `contiguous()` 再测试，就把原本想验证的布局抹掉了。

这些记录说明，在本次三个输入上，Inductor 编译原函数的结果通过了检查。它们不能保证任意形状和精度都正确。部署前应再覆盖业务里的典型形状、极端值和真实布局。若只在编译版出错，可依次尝试 `backend="eager"`、`"aot_eager"` 和 `"inductor"`，记录从哪一层开始出现差异，保留最小输入。

## 自测

::: details 既然在 x = −0.5 时梯度不同，可以用中心差分判定哪一边有错吗？
不可以。对称取样时，左侧斜率为 0，右侧为 2，中心差分会得到 1。这个点不可导，中心差分无法裁决框架该采用哪种反向约定。测试编译器时，应对照原函数在相同版本下的 eager 行为。
:::

::: details 代码只做推理，还需要检查这些训练梯度吗？
先明确部署接口。如果函数保证只在无梯度模式下使用，验收可以聚焦输出、布局、输入是否被修改以及数值边界。若同一个算子也用于训练，就要为训练路径另测梯度。
:::

::: details 为什么最后一行的梯度差是 2，手算代码的第二行却是 4？
完整脚本的负例只传入一个元素，权重从 1 开始。手算代码把拐点放在第二个位置，权重为 2。输入相同，上游梯度不同。
:::

## 代码与延伸阅读

- [第 83 课标准库练习](https://github.com/adamw199112/AI_infra/blob/main/examples/lessons/83_compiler_accuracy.py)
- [PyTorch 自动微分对不可导函数的处理](https://docs.pytorch.org/docs/stable/notes/autograd.html#gradients-for-non-differentiable-functions)
- [torch.testing.assert_close 的比较规则](https://docs.pytorch.org/docs/stable/testing.html#torch.testing.assert_close)
- [PyTorch 2.8 的自动微分公式](https://github.com/pytorch/pytorch/blob/v2.8.0/tools/autograd/derivatives.yaml)
- [下一课 · 计算编译开销需要多少次调用才能收回](./compile-cost.md)
