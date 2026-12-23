---
view: article
order: 84
title: torch.compile 要调用多少次才能收回编译开销？
description: 拆开包装、首次调用与预热后的耗时，用 CPU 原始记录估算累计收益。再加入一次重编译，比较首次领先与持续领先。
section: compile-eval
level: 实战
minutes: 16
---

> 先读 [第 78 课 · 形状守卫与图复用](./shape-guards.md) 和 [第 83 课 · 数值与梯度验收](./compiler-accuracy.md)

运行同一个逐点函数，直接执行一次约 280 微秒，编译后稳定下来只需约 92 微秒。假设这个进程只处理一万次调用就退出，哪种方案更早完成？

还缺一个数据。在这次 CPU 记录里，从开始包装函数到拿到第一个结果，编译路径耗费了约 18.9 秒。稳定阶段每次省下不到 0.2 毫秒，一万次只能省下约 1.89 秒。这个短任务选择直接执行更划算。

## 第一次调用里已经有一次执行

对同一个函数、相同的输入形状，记录四个时间。先给直接执行路径预热，避免把公共初始化都算到某个算子里。

|量|如何测量|教学数据|
|---|---|---:|
|$E$|直接执行的稳态单次耗时|120 μs|
|$W$|编译版预热后的单次耗时|40 μs|
|$P$|调用 `torch.compile(fn)` 返回包装对象的耗时|500 μs|
|$F$|包装完成后首次调用至拿到输出|7,540 μs|

编译版处理 $N$ 次调用，先用掉 $P+F$，之后还有 $N-1$ 次。把首次多付的开销记为 $C=P+F-W$，此例为 8,000 μs。它可能包含加载代码、查缓存、编译或其他一次性初始化。仅凭这组计时无法分解出编译器内部每个阶段的耗时。

$$
T_{\mathrm{eager}}=N E,\qquad
T_{\mathrm{compiled}}=P+F+(N-1)W=C+N W
$$

要求编译版累计时间**严格更短**。如果 $E>W$ 且 $C\geq 0$，最小调用次数为

$$
N_{\min}=\left\lfloor\frac{C}{E-W}\right\rfloor+1
$$

一次节省 80 μs，前 100 次刚好打平，第 101 次才开始领先。如果 $E\leq W$，这个模型中没有任何正整数调用次数能带来累计优势。

## 又编译一次，领先会消失吗？

考虑第 121 次调用遇到新形状，需要再付一次 8,000 μs。为了单独看清额外成本，假设新旧版本的稳态耗时相同。真实服务中形状改变通常还会改变执行时间。

```mermaid
graph LR
    A[首次付出额外开销] --> B[第 100 次打平]
    B --> C[第 101 次开始领先]
    C --> D[第 121 次重编译]
    D --> E[第 200 次再次打平]
    E --> F[第 201 次重新领先]
```

[在编译成本计算器里打开「第 121 次再付一次 C」](../labs/compile-cost.md)，保持调用次数为 160。第一次领先仍在第 101 次，但持续领先推迟到了第 201 次。将两次开销从一开始都算进去，能算对后一个答案，却会漏掉前一次短暂的领先。

|累计调用|直接执行|编译版，含第 121 次重编译|累计节省|
|---:|---:|---:|---:|
|100|12.00 ms|12.00 ms|0|
|120|14.40 ms|12.80 ms|1.60 ms|
|121|14.52 ms|20.84 ms|−6.32 ms|
|160|19.20 ms|22.40 ms|−3.20 ms|
|201|24.12 ms|24.04 ms|0.08 ms|

下面的练习在每个检查点单独计费，前半段使用整数微秒，最后用整数纳秒复算本课的 CPU 记录。网页导出的 CSV 也采用纳秒。

```python
def total(n, eager=120, warm=40, extra=8000, repeat=False):
    charges = 1 + int(repeat and n >= 121)
    return n * eager, n * warm + charges * extra

for n in [100, 101, 120, 121, 160, 200, 201]:
    direct, compiled = total(n, repeat=True)
    print(n, direct, compiled, direct - compiled)

assert total(100) == (12000, 12000)
assert total(160) == (19200, 14400)
assert total(160, repeat=True) == (19200, 22400)
assert total(201, repeat=True) == (24120, 24040)

# The measured case uses integer nanoseconds.
e, w, c = 280440, 91746, 18884768000
n = c // (e - w) + 1
assert (n - 1) * (e - w) <= c < n * (e - w)
print(n, n * (e - w) - c)
```

如果需要同时服务多种输入，先从[编译缓存回放](../labs/guards.md)找出哪些调用需要新版本。分别测量各类输入的 $E_i$、$W_i$，只在真正发生额外开销的时刻加上 $C_i$。把每一步节省的时间相加，就能处理稳态耗时不同的情况。不要把新形状的数量直接当成编译次数。

## CPU 实测 · 保留每轮数据

沿用第 80 课的 `relu(x * 2 + 1)`，只返回最终结果。示例使用 Linux x86-64、Xeon Platinum 8573C、Python 3.12.14、PyTorch 2.8.0+cpu 和单个 PyTorch 计算线程。每次输入相同的 262,144 个 FP32 元素，禁用梯度，输入构造放在计时外。

按[环境说明](https://github.com/adamw199112/AI_infra/blob/main/examples/README.md#第七期编译器实验)安装依赖。在新进程中使用空的 Inductor 缓存目录，避免刚做过的代码生成实验直接复用磁盘产物。这个操作不会清空系统的文件缓存。

```bash
TORCHINDUCTOR_CACHE_DIR="$(mktemp -d)" TORCHINDUCTOR_COMPILE_THREADS=1 OMP_NUM_THREADS=1 \
  python examples/compiler/benchmark.py --csv rounds.csv
```

[计时程序](https://github.com/adamw199112/AI_infra/blob/main/examples/compiler/benchmark.py)先核对首次编译版输出和参考值。两条路径各再预热 10 次，计时 20 轮，每轮每种实现连续执行 100 次。奇数轮先跑直接执行，偶数轮先跑编译版，以减轻固定顺序的影响。每轮用总耗时除以 100，最后取 20 个轮均值的中位数。

[这次运行的摘要](https://github.com/adamw199112/AI_infra/blob/main/examples/compiler/cpu-run.txt)与[20 轮原始记录](https://github.com/adamw199112/AI_infra/blob/main/examples/compiler/cpu-rounds.csv)都保存在仓库中。

```text
wrap_ms=2410.251 first_ms=16474.609
eager_us=280.440 warm_us=91.746 extra_us=18884768
first_strictly_faster_call_count = 100082
```

选择实验中的「载入第 84 课 CPU 记录」，可以看到第 100,081 次还差 83,786 纳秒，第 100,082 次累计省下 104,908 纳秒。这是对记录取整后的**模型交点**。脚本没有连续实跑十万次来验证该交点。轮均值会波动，一次初始编译的测量也有偶然性，工程决策只宜把它读成约十万次这个量级。

### 如何写出可复查的结论

假定部署进程每次只活一万次调用，且都能复用同一个版本。按本次记录，直接执行约 2.80 秒，编译版约 19.80 秒。进程如果长时间运行，结论可能改变。下结论之前还应确认三件事。

1. **进程多久重启一次。** 统计每次启动到退出的调用数分布，再分别测量空缓存和可复用缓存下的首次开销。
2. **首批请求能等多久。** 即便累计时间占优，一次长时间的编译停顿仍可能使在线服务超时。测一下预热移到接流量之前时，实例何时才能就绪。
3. **计时是否覆盖真实工作。** 本例测同步 CPU 前向。换到 GPU 时，主机提交完成并不代表设备执行完成。端到端时钟需在合适的边界同步设备，设备事件单独用来测相应流上的工作。仅测设备事件容易漏掉主机编译等待。

## 自测

::: details 第一次调用共花 7,540 μs，再加包装时间 500 μs，为什么 C 只有 8,000 μs？
公式中的 N × W 已经给第一次调用分配了 40 μs。必须减掉这一份，才有 C + W = P + F。直接把 P + F 当成 C 会重复计费。
:::

::: details 只计划调用 160 次，关掉和打开第 121 次重编译，结论有什么不同？
关掉时编译版用 14.4 ms，比直接执行省 4.8 ms。打开后编译版用 22.4 ms，反而多用 3.2 ms。两次都曾在第 101 次领先。
:::

::: details 为什么不能拿这份 CSV 直接报告线上请求的 P99？
每条记录是 100 次连续调用的平均耗时，单次慢请求已经被平均掉了。它也没有包含服务排队、网络、重启和真实输入分布。线上 P99 需要保留每个请求从送达至完成的单独记录。
:::

## 代码与延伸阅读

- [第 84 课标准库练习](https://github.com/adamw199112/AI_infra/blob/main/examples/lessons/84_compile_cost.py)
- [PyTorch 编译排查指南](https://docs.pytorch.org/docs/stable/torch.compiler_troubleshooting.html)
- [PyTorch 基准测量工具](https://docs.pytorch.org/docs/stable/benchmark_utils.html)
- [回顾第 65 课 · 内核快了，整步为什么没有同样加速？](./nsight-timeline.md)
