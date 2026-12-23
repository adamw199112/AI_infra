---
view: article
order: 63
title: Triton GEMM 怎样给输出块重新编号？
description: 用一维 program ID 画出行优先和分组顺序，检查不满一组的尾行，再数清连续四个程序访问的不同输入块。
section: triton-tuning
level: 进阶
minutes: 14
---

> 先读 [第 24 课 · 手写 Triton 矩阵乘法](./triton-gemm.md) 和 [第 62 课 · 分块转置](./tiled-transpose.md)

一张矩阵乘法的输出网格有 5 行、4 列。前四个程序依次算第一行，或者先算左上角的四个块，算术工作量相同。但固定一个 K 切片后，前者会用到 5 个不同的输入块，后者只用到 4 个。怎样改写程序编号，既获得这样的复用机会，又保证最后一行没有漏算？

## 一维编号怎样定位二维输出

```mermaid
graph LR
    A[一维程序编号] --> B[定位行组] --> C[计算组内行列]
    C --> D[沿归约维读取输入] --> E[写回唯一输出块]
```

令 $A$ 为 $M\times K$，$B$ 为 $K\times N$。每个 Triton 程序负责一块 $B_M\times B_N$ 的输出，沿 K 维每轮处理 $B_K$ 个元素。行块数 $R=\lceil M/B_M\rceil$，列块数 $C=\lceil N/B_N\rceil$。启动一维网格，共 $R C$ 个程序，`tl.program_id(0)` 给出从 0 开始的编号 p。

先设 $M=320,N=256,K=32$，块尺寸为 64、64、32。输出网格恰有 20 块。行优先编号用 `p // C` 求行，`p % C` 求列。下表的格子里填的是负责该输出块的程序编号。

|输出块行|列 0|列 1|列 2|列 3|
|---|---:|---:|---:|---:|
|0|0|1|2|3|
|1|4|5|6|7|
|2|8|9|10|11|
|3|12|13|14|15|
|4|16|17|18|19|

现在设置 `GROUP_SIZE_M = 2`，把相邻两行编成一组。组内先沿行方向走完这一列，再去下一列。完整的组覆盖 8 个程序，最后只有一行。

|输出块行|列 0|列 1|列 2|列 3|
|---|---:|---:|---:|---:|
|0|0|2|4|6|
|1|1|3|5|7|
|2|8|10|12|14|
|3|9|11|13|15|
|4|16|17|18|19|

## 末组要用实际高度

用 G 表示每组计划覆盖的行数。先按完整组跨度 $GC$ 定位组的第一行 $r_0$，同时得到组内编号 u。实际高度 h 不能超过剩余行数。

$$
r_0=\left\lfloor\frac{p}{GC}\right\rfloor G,\quad
u=p\bmod(GC),\quad h=\min(G,R-r_0)
$$

组内每 h 个编号填满一列。用余数求行偏移，用商求列。

$$
r=r_0+(u\bmod h),\qquad c=\left\lfloor\frac{u}{h}\right\rfloor
$$

代入编号 17，得到第一行 4，组内编号 1，实际高度 1。应写第 4 行、第 1 列。若始终按高度 2 计算，会得到第 5 行、第 0 列。输出掩码可能拦住这次越界写入，但不会替你补上漏算的有效块。

为什么按实际高度就能完整覆盖？每组的有效 u 从 0 到 $hC-1$，每个坐标都有唯一的反向编号 $u=ch+(r-r_0)$。各组负责的行互不重叠，合在一起刚好是整个输出网格。分组改变输出块和程序之间的对应关系，所有程序仍各自完成整段 K 归约。

## 实验 · 先核对映射，再数不同的输入块

在固定的第 t 个 K 切片里，输出块 $(r,c)$ 读取 $A_{r,t}$ 和 $B_{t,c}$。因此只需统计选中的输出块涉及多少种行号、多少种列号。下面还会检查组高超过总行数和最后一组不足的情况。

```python
from itertools import product

def mapping(rows, cols, group):
    result = []
    for p in range(rows * cols):
        block, inner = divmod(p, group * cols)
        first = block * group
        height = min(group, rows - first)
        col, offset = divmod(inner, height)
        result.append((first + offset, col))
    return result

def footprint(coords):
    return len({r for r, c in coords}), len({c for r, c in coords})

for rows, cols, g in product(range(1, 10), range(1, 8), (1, 2, 3, 8, 16)):
    expected = list(product(range(rows), range(cols)))
    assert sorted(mapping(rows, cols, g)) == expected

row = mapping(5, 4, 1)
grouped = mapping(5, 4, 2)
for order in (row, grouped):
    print(order[:4], footprint(order[:4]))
assert footprint(row[:4]) == (1, 4)
assert footprint(grouped[:4]) == (2, 2)
assert grouped[16:] == [(4, j) for j in range(4)]
assert footprint(row) == footprint(grouped) == (5, 4)
```

对开头 4 个程序，行优先读取 1 个不同的 A 块、4 个不同的 B 块。分组后是 2 个 A 块和 2 个 B 块。两者都是 4 次 A 块读取加 4 次 B 块读取。假设输入是 FP16，完整 A 块和 B 块各占 4 KiB，去掉重复块后分别覆盖 20 KiB 和 16 KiB。

把观察范围扩到全部 20 个程序，两种顺序都覆盖 5 个 A 块和 4 个 B 块。分组影响的是相近编号之间能复用哪些数据。GPU 可能交错调度不同编号，缓存还要容纳其他程序的访问。不能由 20 KiB 到 16 KiB 的变化推断 L2 命中率、显存流量或耗时的降幅。

[打开 GEMM 分组实验，先看前四个编号，再把起始编号调到 16 →](../labs/grouped.md)

## 从规则网格换到真实边界

保持相同块尺寸，把 M、N、K 改为 287、227、77。行列块数仍为 5 和 4，归约要执行 3 轮。最后一块只有 $287-4\times64=31$ 行和 $227-3\times64=35$ 列有效。K 方向末轮只有 13 项有效。

这里有两种独立的边界。**组的尾部**通过实际高度保证编号正确。**矩阵的尾部**通过加载和写回掩码保证数据正确。A 读取时同时检查行与 K，B 检查 K 与列，越界部分补零。写回只检查行和列。组高为 1 时，配套程序直接走行优先分支。

[完整 Triton 程序](https://github.com/adamw199112/AI_infra/blob/main/examples/gpu/grouped_gemm.py)把组高参数命名为 `GROUP`。在[第 21 至 28 课的解释器环境](https://github.com/adamw199112/AI_infra/tree/main/examples)中，从仓库根目录执行下面的命令即可验证映射和尾块。

```bash
TRITON_INTERPRET=1 python examples/gpu/grouped_gemm.py
```

解释器逐个处理程序，适合检查结果。下一课会把组高和输出块高度组成四个候选，在计时前先让它们通过相同的数值检查。

## 自测

**基础题** 同一个 5 行、4 列的输出网格，改用 G=3。编号 15 负责哪一块？

::: details 查看推导
完整组跨度为 12。第二组从第 3 行开始，只剩 2 行。组内编号 3 除以 2，商为 1，余数为 1，因此负责第 4 行、第 1 列。
:::

**进阶题** 若 $B_M=128$、$B_N=64$、$B_K=32$，相同的前四个编号是否还能少覆盖 4 KiB？假设至少两行四列且块都完整。

::: details 查看解法
每个 A 块占 8 KiB，每个 B 块占 4 KiB。行优先覆盖 $8+4\times4=24$ KiB，分组覆盖 $2\times8+2\times4=24$ KiB。不同块的数量减少了，但块的大小不同，总字节数相同。
:::

## 代码与延伸阅读

- [本课的 Python 练习](https://github.com/adamw199112/AI_infra/blob/main/examples/lessons/63_grouped_gemm.py) · 只需 Python 3.10 或更高版本
- [Triton 官方矩阵乘法教程](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html)
- [tl.program_id 的定义](https://triton-lang.org/main/python-api/generated/triton.language.program_id.html)
- [Triton 解释器与调试工具](https://triton-lang.org/main/programming-guide/chapter-3/debugging.html)
