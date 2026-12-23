---
view: article
order: 78
title: 输入只改了批大小，为什么 torch.compile 又编译了一次？
description: 回放八次输入，检查守卫如何选择已有的图版本。用真实 CPU 日志比较静态形状、动态形状和数据类型切换。
section: dynamo
level: 进阶
minutes: 14
---

> 先读 [第 77 课 · TorchDynamo 捕获 FX 图](./dynamo-graph.md) 和 [第 23 课 · 张量形状与逐行归一化](./triton-rmsnorm.md)

给同一个函数依次送入批大小为 2、4、2 的三个张量。静态形状配置下，第一次调用让后端处理图 1，第二次产生图 2。第三次又运行图 1。为什么新图出现后，旧图还在？

## 先看复用需要满足什么条件

沿用上一课的 `compute(x)`，它执行加一、乘二和 ReLU。固定 CPU、连续布局、输入形状 $(B,16)$ 和 `float32`，只改变第一维 $B$。所有调用都用 `fullgraph=True`，把分析范围限定在同一个完整捕获区域。

Dynamo 为一段 Python 代码保存的执行版本带有一组适用条件，称为守卫（guards）。这些条件可以涉及张量的数据类型、设备、维数、尺寸、步长、是否需要梯度，还可能涉及 Python 常量和全局状态。下次调用时，如果某个版本的全部必要条件都满足，就能复用它。

```mermaid
graph LR
    A[新输入] --> B[检查已有版本的守卫]
    B --> C[有匹配版本]
    C --> D[执行已有函数]
    B --> E[没有匹配版本]
    E --> F[尝试生成新版本]
```

回到开头的三次调用。第三次的 $B=2$ 不符合第二个版本的形状要求，但仍符合第一个版本。某一组守卫失败，只排除了这一组对应的版本。当没有任何已有版本适用，才需要考虑重新捕获。真实系统还可能受到重编译次数上限等约束。

## 预测八次调用会怎样分组

`dynamic=False` 让本例按具体尺寸生成版本。`dynamic=True` 尽量用符号尺寸表达可变化的维度。本次简单逐元素函数的日志显示，第一张动态图允许 $B\ge 2$，而 $B=1$ 会单独生成版本。大小为 1 的维度会影响广播等运算的语义，编译器可能对它做专门处理。

先按这个观察构造一个教学模型。批大小顺序固定为 2、4、2、8、4、1、1、6，每种配置独立从空缓存开始。编号只在同一列内比较。

|第几次调用|批大小|静态版图编号|动态版图编号|动态版的决策|
|---:|---:|---:|---:|---|
|1|2|1|1|首次捕获|
|2|4|2|1|复用已有范围|
|3|2|1|1|复用已有范围|
|4|8|3|1|复用已有范围|
|5|4|2|1|复用已有范围|
|6|1|4|2|为单样本生成版本|
|7|1|4|2|复用单样本版本|
|8|6|5|1|回到第一张图|

静态版收到了 5 次后端请求，包括首次捕获和 4 次重编译。动态版有 2 次后端请求，包括首次捕获和 1 次重编译。两者都完成了 8 次前向。只有在这个单区域、每次捕获只交出一张图的实验中，才可以这样从后端计数反推重编译次数。

[打开编译缓存回放，先预测第 6 次，再核对第 8 次选中的版本 →](../labs/guards.md)

## 实验 · 给形状条件再加上数据类型

下面的标准库程序用字典表示缓存。静态模式记录确切的 $B$，动态模式把所有大于等于 2 的输入映射到同一标签，另给 1 一个标签。两种模式都把数据类型加入键。这里假设所有输入都是正批量、同设备、同布局且第二维恒为 16。

```python
batches = [2, 4, 2, 8, 4, 1, 1, 6]

def replay(dynamic, mixed):
    versions, totals, runs = {}, [], []
    for step, b in enumerate(batches, 1):
        dtype = "float64" if mixed and step in (5, 6) else "float32"
        shape = "B>=2" if dynamic and b >= 2 else b
        key = (dtype, shape)
        if key not in versions:
            versions[key] = len(versions) + 1
        totals.append(len(versions))
        runs.append(versions[key])
    return totals, runs

for mixed in (False, True):
    for dynamic in (False, True):
        print(mixed, dynamic, *replay(dynamic, mixed))

assert replay(False, False)[1] == [1, 2, 1, 3, 2, 4, 4, 5]
assert replay(True, False)[1] == [1, 1, 1, 1, 1, 2, 2, 1]
assert replay(False, True)[0][-1] == 7
assert replay(True, True)[1] == [1, 1, 1, 1, 2, 3, 4, 1]
```

混合输入时，第 5 次的 $B=4$ 早已出现过，但这是第一次出现 `float64`。动态版先为双精度且 $B\ge 2$ 的输入建立图 2。第 6 次变成双精度的单样本，得到图 3。第 7 次仍是单样本，但回到了单精度，需要图 4。第 8 次则又能用图 1。

这里把守卫简化为离散键，是为了能手算每次选择。实际守卫可以表达范围和维度之间的关系，例如要求矩阵乘的两个内维相等。不能把字典里的两档尺寸推广到所有 PyTorch 程序。

## 用真实的后端计数检查预测

按上一课准备环境。在仓库根目录运行[同一份 CPU 程序](https://github.com/adamw199112/AI_infra/blob/main/examples/compiler/capture.py)。`--brief` 隐藏图的节点列表，`--mixed` 只把形状实验的第 5、6 次调用换为双精度。程序对每次前向都核对数据类型、形状和数值。

```bash
python examples/compiler/capture.py --brief
python examples/compiler/capture.py --brief --mixed
```

以下摘自 Python 3.12.14、PyTorch 2.8.0+cpu 的两次运行。`cumulative` 是累计交给后端的图数，`run_ids` 是本次实际执行的图编号。每个配置开始前重置编译器状态，各自从编号 1 开始。

```text
batch=2,4,2,8,4,1,1,6 float64_calls=none
dynamic=False cumulative=1,2,2,3,3,4,4,5 run_ids=1,2,1,3,2,4,4,5
dynamic=True cumulative=1,1,1,1,1,2,2,2 run_ids=1,1,1,1,1,2,2,1
```

```text
batch=2,4,2,8,4,1,1,6 float64_calls=5,6
dynamic=False cumulative=1,2,2,3,4,5,6,7 run_ids=1,2,1,3,4,5,6,7
dynamic=True cumulative=1,1,1,1,2,3,4,4 run_ids=1,1,1,1,2,3,4,1
```

在这两组输入和这个函数上，逐次执行顺序与练习相符。若改用其他算子、版本或后端，出现不同的捕获数时，优先检查实际日志。

## 定位到底是哪一条守卫失败

```bash
TORCH_LOGS="guards,recompiles,dynamic" python examples/compiler/capture.py --brief
TORCH_LOGS="recompiles" python examples/compiler/capture.py --brief --mixed
```

`guards` 列出生成版本时记录的条件。`recompiles` 给出再次编译的原因。`dynamic` 可以帮助追踪符号尺寸和约束。日志通常写到标准错误，先按函数名 `compute` 找到对应的编译记录，再对照调用顺序查看以下片段。

|本机日志中的条件或提示|怎么读|
|---|---|
|`size mismatch at index 0. expected 2, actual 4`|静态版原先绑定第一维为 2，这次传入 4|
|`2 <= L['x'].size()[0]`|第一次动态捕获允许第一维至少为 2，单样本不满足|
|`L['x'].stride()[0] == L['x'].size()[1]`|行步长要等于列数，即使形状相同，换布局也可能失配|
|`dtype mismatch. expected Float, actual Double`|候选图要求单精度，实际传入双精度|

例如取形状 $(2,32)$ 的连续张量，并用 `x[:, ::2]` 每隔一列取一次值。视图形状是 (2, 16)，但步长是 (32, 2)，不满足表中的行步长条件。若要测试这种变化，应单独跑一组对照，保持形状和数据类型不变。若考虑用 `contiguous()` 规整输入，还要测量额外拷贝的代价。

## 怎样选择动态策略

PyTorch 2.8 的 `dynamic=None` 是默认选项，通常先按静态形状尝试捕获，遇到尺寸变化引发的重编译时再尝试把变化的维度动态化。本课为了隔离变量，明确比较 `False` 和 `True`，没有测试这一自动策略。

若函数中有 `if x.shape[0] > 4` 这样的路径选择，即使启用动态形状，也可能需要分别处理两个区间。先收集真实输入的形状、步长和类型分布，按日志找高频失配，再比较自动策略、显式动态和有限形状分桶。评价时分开记录首次调用延迟、稳态吞吐、尾延迟及填充开销。自定义后端计数较少，尚不足以判断哪种配置的端到端延迟更低。

本课只观察前向捕获。训练还要让反向计算拿到正确的中间值。[第 79 课](./aot-autograd.md) 会把 ReLU 前的计算换成先乘二再加一，核对哪些数据必须从前向传给反向。读图时留意顺序变化，ReLU 的分界点也从 $x=-1$ 移到了 $x=-0.5$。

## 自测

**基础题** 默认序列结束后，再提交形状为 (8, 16) 的同布局单精度输入，两种模式各执行哪个编号？

::: details 查看推导
静态版复用图 3，动态版复用图 1。两种模式的累计后端请求数都不变。最近一次执行的编号不一定就是下一次会命中的编号。
:::

**进阶题** 如果只把第 5 次改为双精度，第 6、7 次都保持单精度，动态教学模型一共需要几张图？

::: details 查看解法
共 3 张。第一张给单精度且批大小至少为 2 的输入，第二张给第 5 次的双精度输入，第三张给第 6、7 次的单精度单样本。未遇到双精度单样本，就不必提前为它建立版本。
:::

## 代码与延伸阅读

- [第 78 课 Python 练习](https://github.com/adamw199112/AI_infra/blob/main/examples/lessons/78_shape_guards.py)
- [PyTorch 2.8 的 torch.compile 参数与缓存行为](https://docs.pytorch.org/docs/2.8/generated/torch.compile.html)
- [动态形状与守卫模型](https://docs.pytorch.org/docs/2.8/torch.compiler_dynamic_shapes.html#the-guard-model)
- [PyTorch 编译器重编译排查指南](https://docs.pytorch.org/docs/2.8/torch.compiler_troubleshooting.html#recompilation)
- [Dynamo 如何检查符号整数](https://docs.pytorch.org/docs/2.8/torch.compiler_dynamo_deepdive.html#guards-on-symbolic-ints)
