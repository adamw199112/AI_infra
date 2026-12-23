---
view: article
order: 81
title: 怎样读懂一段 MLIR 的类型和数据依赖？
description: 从一个 i32 函数认识方言、操作、SSA 值、块与区域，用 mlir-opt 检查错误，区分 MLIR 的 LLVM 方言和 LLVM IR。
section: mlir
level: 进阶
minutes: 14
---

> 先读 [第 80 课 · Inductor 算子融合](./inductor-fusion.md) 和 [第 24 课 · 手写 Triton 矩阵乘法](./triton-gemm.md)

编译器打印的代码里，`%x`、`%arg0`、`%0` 和 `@twice_square` 各代表什么？为什么一个值能被读取两次，却不能在同一作用域里再定义一次？先读一段只有一个函数的中间表示，再把它交给真正的编译器检查。

## 从返回值向前读

```mermaid
graph LR
    A[入口参数] --> B[加上零]
    B --> C[第一处乘法]
    A --> C
    A --> D[第二处乘法]
    C --> E[相加并返回]
    D --> E
```

打开仓库中的 [rewrite.mlir](https://github.com/adamw199112/AI_infra/blob/main/examples/compiler/rewrite.mlir)。这里特意留下了一个没有画进依赖图的加法。

```text
module {
  func.func @twice_square(%x: i32) -> i32 {
    %zero = arith.constant 0 : i32
    %a = arith.addi %x, %zero : i32
    %b = arith.muli %a, %x : i32
    %c = arith.muli %x, %x : i32
    %unused = arith.addi %x, %x : i32
    %out = arith.addi %b, %c : i32
    return %out : i32
  }
}
```

从 `return` 开始，返回值 `%out` 由 `%b` 与 `%c` 相加得到。`%b` 读取了 `%a` 与 `%x`，而 `%a` 又来自 `%x` 与零。沿这些依赖回溯，最终会到达函数入口参数和常量。`%unused` 没有出现在这条链上，后面会讨论何时能安全删除它。

|记号|如何阅读|
|---|---|
|`@twice_square`|函数符号，可供其他操作按符号名引用|
|`%x`|函数入口块接收的一个参数|
|`%b =`|把操作产生的结果命名为一个 SSA 值|
|`arith.muli`|`arith` 方言中的整数乘法操作|
|`: i32`|这行乘法的两个输入和结果都是 32 位整数|

MLIR 的方言（dialect）定义一组操作、类型或属性及相应的语义。这里 `func` 管理函数和返回，`arith` 描述算术。`i32` 是内建的 signless 整数类型，位宽为 32，类型本身不选定有符号或无符号解释。例如比较相同的位模式时，要看比较操作使用有符号还是无符号谓词。

## SSA 值在哪里定义

SSA 是静态单赋值。每个值都有唯一的定义，可以来自一个操作的结果，也可以来自一个块的参数。一个值可以被多个操作读取，也能像 `%x` 在第二处乘法中那样，在同一操作里出现两次。要表示更新，可以创建新结果，让后续操作改读新值。

函数操作拥有一个区域（region），区域里有基本块（block），块里按顺序放操作。这个函数只有一个入口块，末尾由 `func.return` 结束。函数参数就是入口块参数。在多块控制流里，分支还可以把值传到目标块的参数。

对这种控制流区域，一个值的定义必须支配它的使用点。直观地说，沿任何能到达使用点的执行路径，都应该先得到这个值。同一块中引用尚未执行的操作结果就违反了这条规则。若一个值只在某条分支中定义，另一条分支也能到达汇合点，就不能在汇合点无条件读取它。可以让两条分支分别把值传给同一个汇合块参数。

## 实验 · 写一个单块检查器

下面把每条指令简化为结果名、类型、输入名列表。只处理本例的常量和同类型二元整数运算。用字典记住已有定义，用计数器统计被引用的次数，最后把返回值也计作一次使用。

```python
from collections import Counter

rows = [
    ("zero", "i32", ()),
    ("a", "i32", ("x", "zero")),
    ("b", "i32", ("a", "x")),
    ("c", "i32", ("x", "x")),
    ("unused", "i32", ("x", "x")),
    ("out", "i32", ("b", "c")),
]

def check(ops):
    types, uses = {"x": "i32"}, Counter()
    for result, dtype, inputs in ops:
        if result in types:
            raise ValueError("redefined")
        for name in inputs:
            if name not in types:
                raise ValueError("undefined")
            if types[name] != dtype:
                raise ValueError("type mismatch")
            uses[name] += 1
        types[result] = dtype
    if types.get("out") != "i32":
        raise ValueError("invalid return")
    uses["out"] += 1
    return [name for name in types if not uses[name]]

assert check(rows) == ["unused"]
for row in [("a", "i32", ("x", "x")), ("b", "i32", ("c", "x")),
            ("b", "i64", ("a", "x"))]:
    try:
        check(rows[:2] + [row] + rows[3:])
    except ValueError as err:
        print(err)
    else:
        raise AssertionError("invalid row accepted")
```

三个反例依次触发重定义、使用尚未定义的值、类型不匹配。这个检查器没有解析 MLIR，也没有验证多块控制流。它能帮助我们预测真正的工具会在哪里拒绝输入。

## 用编译器核实判断

以下命令在 Debian 13 的 `mlir-19-tools` 包上验证，`mlir-opt-19 --version` 显示 Debian LLVM 19.1.7。在仓库根目录运行。其他发行版的工具可能叫 `mlir-opt`，请先核对版本。

```bash
mlir-opt-19 --version
mlir-opt-19 examples/compiler/rewrite.mlir
mlir-opt-19 examples/compiler/rewrite.mlir --mlir-print-op-generic
```

默认输出会重新命名许多 SSA 值，例如 `%x` 变成了 `%arg0`。只要所有引用同步改变，数据依赖就没有变化。通用打印形式能看到入口块 `^bb0(%arg0: i32)`，以及简写 `return` 背后的 `"func.return"`。还可找到 `"arith.muli"` 的操作类型 `(i32, i32) -> i32`，即两个输入、一个输出。

以下命令只修改标准输入中的文本，原始文件保持不变。把 `%b` 的输入换成下一行才定义的 `%c`，预期命令以非零状态退出。

```bash
sed 's/%b = arith.muli %a, %x/%b = arith.muli %c, %x/' examples/compiler/rewrite.mlir | mlir-opt-19
```

实跑诊断包含 `operand #0 does not dominate this use`。这里的 `#0` 是乘法的第一个操作数。不能只检查文件中是否存在名为 `%c` 的定义，还要看它在这里能否使用。

## 降低抽象层次时，表示发生了什么变化

Lowering 将操作转换为更接近目标执行环境的表示。下面先把算术和函数转换为 MLIR 的 LLVM 方言，再把结果送给翻译工具。第一条命令方便检查中间结果，第二条打印 LLVM IR。

```bash
mlir-opt-19 examples/compiler/rewrite.mlir --convert-arith-to-llvm --convert-func-to-llvm --reconcile-unrealized-casts
mlir-opt-19 examples/compiler/rewrite.mlir --convert-arith-to-llvm --convert-func-to-llvm --reconcile-unrealized-casts | mlir-translate-19 --mlir-to-llvmir
```

在第一份输出中，`llvm.func` 和 `llvm.mul` 仍是 MLIR 操作，使用 MLIR 的区域和块。第二份出现 `define i32 @twice_square` 和 `mul i32`，此时已经进入 LLVM IR。转换过程中也可能顺便折叠简单表达式。要生成目标机器指令，还需要后端代码生成。

## 与 PyTorch 的编译栈怎样对应

`torch.compile` 的常见路径中，TorchDynamo 提取 FX 图，TorchInductor 在后端调度和生成代码。某些 GPU 算子会生成 Triton 内核。Triton 编译器使用自己的 MLIR 方言，其他算子可能调用现成库，CPU 路径也可能生成 C++。因此，读懂本例有助于辨认编译器打印的操作和依赖，但不能假设每个 FX 节点都对应一条 `arith` 指令，更不能据此数出 GPU 内核启动次数。

[下一课将用同一个函数比较几种优化顺序](./mlir-passes.md)。

## 自测

**基础题** 若把 `%b` 的名字改成 `%left`，还应修改哪里？函数符号需要改吗？

::: details 查看推导
还要把定义 `%out` 的第一个输入改为 `%left`，确保引用仍指向同一个结果。函数符号 `@twice_square` 可保持不变。
:::

**进阶题** 若两条路径中只有一条会计算 `%a`，为什么不能在两条路径汇合后直接引用 `%a`？

::: details 查看解法
走另一条路径时没有执行产生 `%a` 的操作，定义没有支配使用点。可以让两个分支各自提供类型相同的值，传给汇合块的参数，再从该块参数读取。
:::

## 代码与延伸阅读

- [本课的 Python 练习](https://github.com/adamw199112/AI_infra/blob/main/examples/lessons/81_mlir_ssa.py) · 只需 Python 3.10 或更高版本
- [MLIR 语言参考](https://mlir.llvm.org/docs/LangRef/)
- [func 方言中的函数、调用和返回](https://mlir.llvm.org/docs/Dialects/Func/)
- [从 MLIR 转到 LLVM IR](https://mlir.llvm.org/docs/TargetLLVMIR/)
- [PyTorch 编译器概览](https://docs.pytorch.org/docs/2.8/torch.compiler.html)和 [Triton 的 MLIR 方言](https://triton-lang.org/main/dialects/dialects.html)
- [Debian 13 的 mlir-19-tools 软件包](https://packages.debian.org/trixie/mlir-19-tools)
