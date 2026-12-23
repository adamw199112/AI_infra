---
view: article
order: 82
title: 先消除加零，为什么能少做一次乘法？
description: 改变三条重写规则的顺序，检查 MLIR 中哪些乘法可以合并，再用 mlir-opt 和 CPU 执行器对照三条管线的输出。
section: mlir
level: 实战
minutes: 17
---

> 先读 [第 81 课 · 怎样读懂一段 MLIR 的类型和数据依赖？](./mlir-ssa.md)

同一个函数，两条编译管线都做了规范化和公共子表达式消除。为什么一条留下两次乘法，另一条只留一次？先在 [MLIR 优化顺序实验](../labs/passes.md) 里试着交换前两步，再对照真实编译器的输出。

## 一次替换让两条指令变得相同

回到 [rewrite.mlir](https://github.com/adamw199112/AI_infra/blob/main/examples/compiler/rewrite.mlir) 的三行关键代码。`%zero` 是常量零。两条乘法读入的第一个 SSA 值不同。

```text
%a = arith.addi %x, %zero : i32
%b = arith.muli %a, %x : i32
%c = arith.muli %x, %x : i32
```

公共子表达式消除（CSE）可以复用之前已经算出的结果。若只比较操作和输入，就算我们知道 `%a` 和 `%x` 的数值相等，第一轮 CSE 也无法匹配这两条乘法。

```mermaid
graph LR
    A[两次乘法的输入不同] --> B[消除加零]
    B --> C[两次乘法的输入相同]
    C --> D[复用第一次乘法的结果]
    D --> E[清理无用操作]
```

先把 `%a` 的所有使用替换成 `%x`，原来定义 `%a` 的操作就可以删除。现在 `%b` 与 `%c` 具有相同的操作、类型、属性和输入。因为 `%b` 的定义支配 `%c` 的所有使用点，可以把 `%out = arith.addi %b, %c` 改写成 `%out = arith.addi %b, %b`，删掉第二条乘法。

最后做死代码删除（DCE）。从返回的 `%out` 往前找，只需要 `%b` 和入口参数 `%x`。`%unused` 和 `%zero` 都没有使用者，计算它们也没有可观察的副作用，可以一起删除。若某个操作会写内存，即便返回值无人使用，也要先判断这次写入是否可被观察。

## 三条规则各扫一遍

为了观察每个步骤的影响，网页实验将三条规则拆开。`zero` 只处理第二个输入为 `%zero` 的加法，`cse` 只匹配输入顺序相同的表达式，`dce` 根据返回值反向追踪依赖。只统计 `arith` 操作，计入常量，排除函数和返回。

|教学模型中的顺序|操作数目变化|末尾仍有几次乘法|再做什么有用|
|---|---|---|---|
|`zero → cse → dce`|6 → 5 → 4 → 2|1|三条规则都无法继续简化|
|`cse → zero → dce`|6 → 6 → 5 → 3|2|再做一次 `cse`|
|`dce → zero → cse`|6 → 5 → 4 → 3|1|再做一次 `dce`，删除常量零|

后两行操作总数相同，剩下的工作不同。第一次做 DCE 时，`%a` 还在读取 `%zero`，所以第三行末尾会剩下一个刚刚失去使用者的常量。

## 用 Python 复现并检查每一步

本例只有一个块、一个返回值、一种类型和一个已知为零的常量，所有操作都没有副作用。下面用有序元组模拟指令，`aliases` 记录被替换的结果名，`seen` 记录此前可以复用的表达式。每一步都检查输出，便于找到首次产生错误的规则。

```python
original = [
    ("zero", "constant"), ("a", "addi", "x", "zero"),
    ("b", "muli", "a", "x"), ("c", "muli", "x", "x"),
    ("unused", "addi", "x", "x"), ("out", "addi", "b", "c"),
]

def apply(code, rule):
    kept = []
    if rule == "dce":
        live = {"out"}
        for row in reversed(code):
            if row[0] in live:
                kept.append(row)
                live.update(row[2:])
        return kept[::-1]

    aliases, seen = {}, {}
    for name, op, *inputs in code:
        args = tuple(aliases.get(arg, arg) for arg in inputs)
        key = (op, *args)
        if rule == "zero" and op == "addi" and args[1] == "zero":
            aliases[name] = args[0]
        elif rule == "cse" and key in seen:
            aliases[name] = seen[key]
        else:
            seen[key] = name
            kept.append((name, *key))
    return kept

def evaluate(code, x):
    values = {"x": x % 2**32}
    for name, op, *args in code:
        if op == "constant":
            result = 0
        else:
            a, b = (values[arg] for arg in args)
            result = a + b if op == "addi" else a * b
        values[name] = result % 2**32
    return values["out"]

print(evaluate(original, 32768))
for order, expected in [
    ("zero cse dce", [6, 5, 4, 2]),
    ("cse zero dce cse", [6, 6, 5, 3, 2]),
    ("dce zero cse dce", [6, 5, 4, 3, 2]),
]:
    code = original
    counts = [len(code)]
    for rule in order.split():
        code = apply(code, rule)
        counts.append(len(code))
        for x in [0, 1, -7, 32768, 46341, 65536, 2147483647, -2147483648]:
            assert evaluate(code, x) == 2 * x * x % 2**32
    assert counts == expected and code == [
        ("b", "muli", "x", "x"), ("out", "addi", "b", "b")]
    print(order, counts)
```

这里的 `arith.addi` 与 `arith.muli` 都没有附加溢出标志，只保留结果的低 32 位。对所有 `i32` 输入，`x + 0` 与 `x` 位模式相同，因此原式 `(x + 0) × x + x × x` 和改写后的 `x × x + x × x` 都等于 `2 × x × x` 对 `2³²` 取模。这个推导覆盖全部输入，几个测试值用来检查实现。

取 `x = 32768`，答案的最高位为 1。Python 按非负余数打印 `2147483648`，网页实验按有符号整数显示 `-2147483648`，两者的位模式一致。若运算带有 `nsw` 或 `nuw` 标志，就要额外检查溢出时的语义。浮点数还涉及有符号零、舍入和 NaN，不能照搬这里的整数规则。

## 换成真正的 MLIR 管线

以下命令在仓库根目录运行，使用 Debian 的 `mlir-19-tools`，实测版本为 LLVM 19.1.7。可以逐次检查 `arith.muli` 的行数以及每行读取的输入。

```bash
file=examples/compiler/rewrite.mlir
mlir-opt-19 "$file" --cse
mlir-opt-19 "$file" --canonicalize
mlir-opt-19 "$file" --cse --canonicalize
mlir-opt-19 "$file" --canonicalize --cse
```

|传给 `mlir-opt-19` 的选项|剩余 `arith` 操作|其中的乘法|
|---|---:|---:|
|无|6|2|
|`--cse`|5|2|
|`--canonicalize`|3|2|
|`--cse --canonicalize`|3|2|
|`--canonicalize --cse`|2|1|

第一条命令已经删去了没人使用的 `%unused`。第二条命令在消除加零的同时清理了无用的操作。真实的 pass 可以组合多种变换，规范化还会反复应用可用的折叠规则和重写模式，直到收敛或达到限制。不同版本的可用规则可能不同。

最后一条命令在本次验证中打印了下面的模块。即使名字全变了，也能从第二行算术操作读出它复用了同一个乘积。

```text
module {
  func.func @twice_square(%arg0: i32) -> i32 {
    %0 = arith.muli %arg0, %arg0 : i32
    %1 = arith.addi %0, %0 : i32
    return %1 : i32
  }
}
```

## 把三条管线的结果放到 CPU 上执行

`mlir-opt` 能检查表示是否合法，却无法仅凭类型正确就确认输出符合原意。下面在内存里给这个特定模块追加一个无参数的 `@main`，把输入常量传给 `@twice_square`，再把模块降到 LLVM 方言，交给 CPU 执行器。三列分别对应不添加这两项优化、先规范化、先做 CSE。三列都经过相同的后续转换和代码生成。

```bash
python3 - <<'PY'
from pathlib import Path
from subprocess import check_output

source = Path("examples/compiler/rewrite.mlir").read_text()
prefix = source.rsplit("}", 1)[0]
entry = """  func.func @main() -> i32 {
    %v = arith.constant VALUE : i32
    %r = func.call @twice_square(%v) : (i32) -> i32
    return %r : i32
  }
}
"""
lower = ["--convert-arith-to-llvm", "--convert-func-to-llvm",
         "--reconcile-unrealized-casts"]
for x in [0, 1, -7, 32768, 46341, 65536, 2147483647, -2147483648]:
    program = prefix + entry.replace("VALUE", str(x))
    results = []
    for passes in [[], ["--canonicalize", "--cse"], ["--cse", "--canonicalize"]]:
        ir = check_output(["mlir-opt-19", *passes, *lower], input=program, text=True)
        value = check_output(["mlir-cpu-runner-19", "-e", "main",
                              "-entry-point-result=i32"], input=ir, text=True)
        results.append(int(value) % 2**32)
    assert results == [2 * x * x % 2**32] * 3
    print(x, results)
PY
```

实跑的 8 个输入、3 条管线共 24 次执行全部通过。比如 `46341` 的一行是 `46341 [9266, 9266, 9266]`。这只能验证所选输入的返回值。后续编译阶段也可能合并乘法，不能从这里的 MLIR 操作数直接推算 CPU 用时。

[下一课把正确性检查扩展到编译后的模型输出](./compiler-accuracy.md)。

## 自测

**基础题** 按 `dce → zero → cse` 执行后还有三条算术操作。哪一条可以继续删除，为什么第一步没删掉它？

::: details 查看推导
常量 `%zero` 可以删除。最初 `%a` 读取它，`%b` 又依赖 `%a`，因此从返回值能一直追溯到它。第二步消除加零以后，这条依赖路径才消失。
:::

**进阶题** 两个分支各算了一次 `x × x`，能否直接把右分支的乘法替换为左分支的结果？

::: details 查看解法
不能直接复用。走右分支时可能没有执行左分支的乘法。若两个输入在分支之前都可用，且提前计算无副作用、安全又划算，可以考虑把公共乘法移到同时支配两条分支的位置。
:::

## 代码与延伸阅读

- [本课的 Python 练习](https://github.com/adamw199112/AI_infra/blob/main/examples/lessons/82_mlir_passes.py) · 只需 Python 3.10 或更高版本
- [MLIR 实验输入](https://github.com/adamw199112/AI_infra/blob/main/examples/compiler/rewrite.mlir) · 工具实验另需 [mlir-19-tools](https://packages.debian.org/trixie/mlir-19-tools)
- [MLIR 官方教程 · 使用 mlir-opt](https://mlir.llvm.org/docs/Tutorials/MlirOpt/)
- [规范化如何工作](https://mlir.llvm.org/docs/Canonicalization/) 和 [MLIR 优化与转换列表](https://mlir.llvm.org/docs/Passes/)
- [arith 方言的整数运算与溢出约定](https://mlir.llvm.org/docs/Dialects/ArithOps/)
