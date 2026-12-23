---
view: article
order: 77
title: torch.compile 第一次调用时，TorchDynamo 捕获了什么？
description: 用 CPU 上的自定义后端打印 FX 图，拆开首次捕获、重复执行与图中断，再用 fullgraph 定位被排除的 Python 函数。
section: dynamo
level: 基础
minutes: 14
---

> 先读 [第 21 课 · Triton 入门](./triton-intro.md) 和 [第 65 课 · 内核时间与整步耗时](./nsight-timeline.md)

同一段张量运算连续执行两次。第一份程序只让后端处理了一张图，第二份程序在第一次调用时就交出了两张图。两份程序的输出逐元素相同。能否仅凭图的数量判断发生了重编译？

先把输入固定为形状 (2, 16) 的 CPU 张量。只改动一个地方，让中间的一次乘法明确留给普通 Python 调用路径处理。观察编译器在乘法前后分别交出了什么。

## 从 Python 函数到可调用的图

在 PyTorch 的即时执行模式（eager）下，程序运行到一次张量操作时就调用相应的实现。`torch.compile(fn)` 会返回一个包装过的可调用对象。对本课这类普通函数，创建包装对象时还没有收到真实输入，第一次调用才触发针对这条执行路径的捕获。

```mermaid
graph LR
    A[包装函数] --> B[传入真实张量] --> C[追踪执行路径] --> D[交出 FX 图] --> E[运行后端返回的函数]
```

TorchDynamo 介入 Python 的帧执行过程，分析字节码，跟踪与张量计算有关的操作，把能捕获的区域表示为 FX 图。FX 用节点表示输入、运算和返回值，节点之间的引用说明谁依赖谁。后端收到一个 `GraphModule` 和示例输入，返回一个可调用对象，供这条路径执行。

普通用户常用默认后端 TorchInductor。为了单独观察捕获过程，本课换成一个只打印图、计数并调用 `gm.forward` 的后端。它执行的是 FX 图中描述的 PyTorch 操作。实验没有生成优化后的 GPU 内核，也没有测量加速比。

## 一次只改动乘法的位置

[完整实验程序](https://github.com/adamw199112/AI_infra/blob/main/examples/compiler/capture.py) 使用以下两个版本。对任意一个输入元素 $x$，两者都计算 $\max(0,2(x+1))$。

```py
def compute(x):
    return torch.relu((x + 1.0) * 2.0)

@torch.compiler.disable
def eager_scale(x):
    return x * 2.0

def segmented(x):
    return torch.relu(eager_scale(x + 1.0))
```

普通 Python 辅助函数也可能被 Dynamo 内联。本例显式给 `eager_scale` 添加 `torch.compiler.disable`，刻意设置一个捕获边界，这样可以稳定地观察一次图中断（graph break）。

在允许分段的模式下，Dynamo 可以先交出已经捕获的加法，回到普通执行路径完成被排除的乘法，再从后面的 ReLU 恢复捕获。两张图都要执行，图外的乘法也不能漏掉。若 $x=2$，第一张图交出 3，乘法算出 6，第二张图才拿到正确的输入。

## 实验 · 从事件记录还原执行过程

下面只用标准库。假设有两类事件，`build` 表示后端收到一个图并返回一个函数，`run` 表示调用已返回的函数。另用 `eager` 标出捕获区域外的运算。把两次调用合在一起，分别数清后端收到几张图、图函数执行几次，并核对最终结果。

```python
ops = {"add": lambda x: x + 1, "mul": lambda x: x * 2,
       "relu": lambda x: max(0, x)}

def replay(regions):
    cache, events, answers = {}, [], []
    for x in (2, -3):
        for name, steps in regions:
            if name == "eager":
                events.append("eager")
            else:
                if name not in cache:
                    cache[name] = steps
                    events.append("build")
                assert cache[name] == steps
                events.append("run")
            for op in steps:
                x = ops[op](x)
        answers.append(x)
    print(events, answers)
    return events.count("build"), events.count("run"), answers

whole = [("A", ["add", "mul", "relu"])]
split = [("A", ["add"]), ("eager", ["mul"]), ("B", ["relu"])]
assert replay(whole) == (1, 2, [6, 0])
assert replay(split) == (2, 4, [6, 0])
```

这个练习已经给出了区域划分，并假设相同名称的图一定可以复用。它演示计数方法。真实的 Dynamo 会根据执行路径决定在哪处分段，还要检查一个缓存版本是否适合当前调用。

## 在 CPU 上读取实际的 FX 图

使用 Python 3.12 和 PyTorch 2.8.0 的 CPU 版，在仓库根目录运行以下命令。已有相同环境时可以直接运行最后一行。脚本不下载模型和数据集。

```bash
python3.12 -m venv .venv-compiler
source .venv-compiler/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python examples/compiler/capture.py
```

先读输出的 `whole` 部分。以下是本次运行中第一张图的主体。`placeholder` 是输入位置，`call_function` 的 `target` 是要调用的函数。沿参数列表里的名称往回找，可以看出 ReLU 依赖乘法，乘法又依赖加法。

```text
graph():
    %l_x_ : torch.Tensor [num_users=1] = placeholder[target=L_x_]
    %add : [num_users=1] = call_function[target=operator.add](args = (%l_x_, 1.0), kwargs = {})
    %mul : [num_users=1] = call_function[target=operator.mul](args = (%add, 2.0), kwargs = {})
    %relu : [num_users=1] = call_function[target=torch.relu](args = (%mul,), kwargs = {})
    return (relu,)
```

再读 `segmented`。第一张图的最后一行变为 `return (add,)`。第二张图里只有一个输入和一次 `torch.relu` 调用。乘法没有出现在任一图里，但实验逐次把结果与未包装的 `compute(x)` 对照，零容差检查通过。

## 为什么要给捕获和执行各放一个计数器

脚本每次收到 `GraphModule` 时分配一个编号，随后让返回的函数在每次运行时记下该编号。每组实验开始前用 `torch.compiler.reset()` 清理编译器状态，重新建立计数器。同组的两次调用之间保留缓存。以下摘自 Python 3.12.14、PyTorch 2.8.0+cpu、单计算线程的运行结果。

```text
whole before_first_call=0
whole cumulative=1,1 run_ids=1,1
segmented before_first_call=0
segmented cumulative=2,2 run_ids=1+2,1+2
```

`cumulative` 记录每次调用结束时后端累计收到了几张图。`run_ids` 用逗号分隔不同调用，单次调用内按顺序列出图编号。`1+2` 表示先运行图 1，再运行图 2。第二次调用时两个版本的累计计数都保持不变，说明本例的两张图来自首次调用的两个区域。图数也不能直接换算成最终的设备内核数。

## 用 fullgraph 把边界变成可定位的报错

把 `segmented` 的编译选项改为 `fullgraph=True`，要求这次捕获覆盖整个函数。遇到被禁用的辅助函数时，PyTorch 2.8.0 抛出 `Unsupported`。脚本专门捕获这一个预期异常，随后继续执行下一课的形状实验。异常类所在的内部模块和提示文字可能随 PyTorch 版本变化。

```bash
TORCH_LOGS="graph_breaks" python examples/compiler/capture.py --brief
```

先在日志中找 `Graph break in user code` 和用户代码行号，再看提示提到的函数。这里会定位到调用 `eager_scale` 的那一行。若还想保留辅助函数，可以只移除它上方的装饰器，再单独用 `fullgraph=True` 尝试捕获。复用脚本做这个改动时，应同时去掉 `check_fullgraph` 对预期报错的断言。

实际程序中，先用小输入和 `backend="eager"` 缩小问题范围，再判断是否要把日志、文件处理等工作挪出计算区域。即使一个函数能整图捕获，换一个批量也可能需要新版本。下一课将保持函数不变，只改变输入条件。

## 自测

**基础题** 分段版本在相同输入条件下再调用三次，若缓存始终命中，后端累计收到几张图？图函数总共执行几次？

::: details 查看推导
五次调用都使用原来的两个区域。后端仍只收到两张图，图函数共执行 10 次，另外还有五次图外乘法。
:::

**进阶题** 开启 `fullgraph=True` 后能成功运行，是否足以证明三次张量运算融合成了一次内核调用？

::: details 查看解法
它只验证当前执行路径能整图捕获。本课的后端也能收到完整图，却仍然调用 FX 模块中的各个操作。判断融合需要检查实际代码生成结果及执行记录。
:::

## 代码与延伸阅读

- [第 77 课 Python 练习](https://github.com/adamw199112/AI_infra/blob/main/examples/lessons/77_dynamo_graph.py)
- [CPU 图捕获与计数程序](https://github.com/adamw199112/AI_infra/blob/main/examples/compiler/capture.py)
- [PyTorch 2.8 的 TorchDynamo 工作原理](https://docs.pytorch.org/docs/2.8/torch.compiler_dynamo_overview.html)
- [FX 的 Graph 与 GraphModule](https://docs.pytorch.org/docs/2.8/fx.html)
- [自定义后端的输入与返回值](https://docs.pytorch.org/docs/2.8/torch.compiler_custom_backends.html)
- [torch.compiler.disable 的捕获边界](https://docs.pytorch.org/docs/2.8/generated/torch.compiler.disable.html)
