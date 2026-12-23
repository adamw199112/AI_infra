---
view: article
order: 64
title: Triton 调参时，怎样证明一个配置值得保留？
description: 从四组 GEMM 候选出发，核对网格、尾块和数值误差，设计预热、反向复测与按形状选择配置的实验。
section: triton-tuning
level: 挑战
minutes: 15
---

> 先读 [第 18 课 · 深入理解 Warp 调度与 Occupancy](./warp-occupancy.md)、[第 20 课 · 用 Nsight Systems 和 Compute 定位瓶颈](./nsight.md) 和 [第 63 课 · Triton GEMM 怎样给输出块重新编号？](./grouped-gemm.md)

同一个矩阵乘法，配置甲每次处理 64 行，配置乙处理 128 行。乙启动的程序少了近一半，为什么仍可能更慢？如果只在整齐的方阵上跑一次，两者还可能在非整除输入上给出不同答案。先写清通过条件，再决定该信哪一组数字。

## 一次只改变一个因素

```mermaid
graph LR
    A[固定形状与精度] --> B[列出候选] --> C[检查覆盖与误差]
    C --> D[预热与换序计时] --> E[按形状复测]
```

沿用第 63 课的连续行主序矩阵。输入为 FP16，累加和输出为 FP32。固定 $B_N=64$、$B_K=32$，每个程序使用 4 个 Warp，`num_stages=2`。只改变输出块高度 $B_M$ 和行组高度 G。G=1 对应行优先，G=2 对应两行一组。

计时形状取 $M=2049,N=1537,K=1025$，故意让三个维度都有尾块。每个程序沿 K 执行 33 轮。下表全由形状推导。

|配置|输出块高度|组高|输出网格|程序数|逻辑累加器元素数 / 程序|
|---|---:|---:|---|---:|---:|
|甲|64|1|33 × 25|825|4,096|
|乙|64|2|33 × 25|825|4,096|
|丙|128|1|17 × 25|425|8,192|
|丁|128|2|17 × 25|425|8,192|

比较甲与乙，保持块形状相同，只改变程序编号方式。比较甲与丙，保持行优先，改变块高度。直接比较甲与丁，无法分清两项变化分别贡献了多少。

## 哪些条件能提前筛选配置

**先检查合法性。** 本内核用 `tl.arange` 生成块内坐标，采用满足其约束的二次幂块宽。点积指令还受输入类型、块形状和目标架构影响。对每组候选重新计算网格，编译或启动失败的配置应记录失败原因，不能填入一条零耗时记录。

**再估算资源。** 每程序 4 个 Warp，在 NVIDIA GPU 上共 128 个线程。若只把输出累加元素均摊，甲平均每线程 32 个 FP32 元素，丙有 64 个。指针、掩码、预取和矩阵指令的数据布局还会影响寄存器用量。实际占用应读编译报告或设备计数器。大块增加复用机会，也可能减少同一时刻能驻留的程序数。

**最后检查形状。** 令 R、C 为行列块数，T 为归约块数。将所有边缘块都按完整块计，数学上有效的乘加占比为

$$
\eta=\frac{MNK}{(R B_M)(C B_N)(T B_K)}
$$

本例中甲、乙约为 90.46%，丙、丁约为 87.80%。这个比值刻画补齐尺寸造成的空位。掩码可以阻止越界读写，实际指令与访存行为还取决于编译器和硬件，不能把这个比值直接当成 GPU 利用率。

## 实验 · 最快的样本能否入选

先用标准库练习筛选流程。代码中的耗时都是**人为构造的无量纲教学数值**，与配套 Triton 程序的实测无关。每个候选有一个正确性标志和两轮各三个样本。以甲为基准，这次约定两轮中位数都至少改善 3% 才替换基准。

```python
from statistics import median

# (BM, GROUP): correct, forward round, reverse round
samples = {
    (64, 1): (True,  [99, 100, 103], [101, 99, 100]),
    (64, 2): (True,  [94, 96, 95],   [96, 95, 97]),
    (128, 1): (False, [80, 84, 82],  [85, 82, 83]),
    (128, 2): (True,  [90, 91, 93],  [99, 100, 104]),
}
base = (64, 1)
times = {cfg: (median(x), median(y))
         for cfg, (ok, x, y) in samples.items() if ok}
eligible = [base]
for cfg, rounds in times.items():
    ratios = [t / ref for t, ref in zip(rounds, times[base])]
    print(cfg, rounds, ratios)
    if max(ratios) <= 0.97:
        eligible.append(cfg)
winner = min(eligible, key=lambda cfg: max(times[cfg]))
assert winner == (64, 2)
assert (128, 1) not in times
```

丙的样本很快，但结果不正确。丁第一轮中位数是 91，换序后变成 100，未通过两轮门槛。乙两轮分别为 95 和 96，相对基准减少 5% 和 4%。若没有候选通过，就保留已验证的基准。真实项目应根据重复实验的自然波动和维护成本设定门槛。两轮各三个样本只适合演示选择逻辑。

## 在硬件计时前验证每个候选

[完整程序 grouped_gemm.py](https://github.com/adamw199112/AI_infra/blob/main/examples/gpu/grouped_gemm.py)对四个候选使用同一组输入。随机种子为 63，输入为标准正态采样后除以 8。参考结果用 PyTorch 将两份 FP16 输入转为 FP32 再做矩阵乘，在 CUDA 侧关闭参考乘法的 TF32 路径。

每次启动前用 NaN 填满输出，防止上个候选留下的正确值掩盖漏写。逐元素比较时采用 `atol=5e-4`、`rtol=5e-4`，即允许的绝对差为 $0.0005+0.0005\lvert y_{\rm ref}\rvert$。程序遇到不一致立即停止。这个阈值只用于本组输入，换精度、输入尺度或 K 长度后需要重新评估。

|检查形状 M × N × K|重点|
|---|---|
|1 × 1 × 1|几乎整块都应被屏蔽|
|129 × 67 × 35|越过行、列和归约块边界|
|287 × 227 × 77|复查上一课的尾组和三种尾块|
|320 × 256 × 32|对照上一课的完整 64 行块与单轮归约|

在[配套环境](https://github.com/adamw199112/AI_infra/tree/main/examples)运行。第一条使用 CPU 解释器。后两条在安装兼容 CUDA 版 PyTorch 与 Triton 的 NVIDIA GPU 环境中执行，确保没有设置 `TRITON_INTERPRET`。

```bash
TRITON_INTERPRET=1 python examples/gpu/grouped_gemm.py
python examples/gpu/grouped_gemm.py
python examples/gpu/grouped_gemm.py --bench
```

在 PyTorch 2.8.0+cpu、Triton 3.4.0 和 NumPy 1.26.4 下，解释器的 16 组小形状检查通过。四个候选还通过了针对 NVIDIA sm_80 的离线编译。以上检查不能验证设备启动、真实硬件数值或性能，本课没有给出 GPU 实测排名。

## 怎样看预热和计时输出

`--bench` 会先在 4 个小形状和计时形状上核对全部配置，再用 `triton.testing.do_bench` 分别测量。第一轮按甲、乙、丙、丁，第二轮按相反顺序。输出已预分配，计时函数里只启动 Triton 内核。输入构造、参考计算、误差断言和首次编译都在测试段之外。

- `warmup=50` 和 `rep=250` 表示预热与测量的目标毫秒数。Triton 3.4.0 先估计单次运行时间，再换算循环次数。
- 每行依次输出耗时的 p20、p50 和 p80，单位为毫秒。对比两轮各自的 p50，再看 p20 到 p80 的范围和顺序变化。这个跨度描述样本分布，不能当作中位数的置信区间。
- 该版本的计时工具在测量迭代间执行缓存清理。真实应用若连续重复读取相同权重，还应按实际调用顺序测量。设备事件反映的是设备时间，客户端请求还要经历调度与数据传输。

如需换算有效吞吐，取 $2MNK/(t_{\rm ms}\times10^9)$ 得到每秒万亿次浮点运算。分子使用原始形状，因为比较的是完成同一个任务的速度。保存 GPU 型号、驱动、CUDA、PyTorch 与 Triton 版本、输入形状、精度和两轮完整输出，让他人可以复核。

## 何时引入自动调优

手动筛掉错误配置后，可以把剩余项写成 `triton.Config`，由 `triton.autotune` 按 M、N、K 搜索。若块高度跟随候选变化，启动网格也要从当前配置推导。首次搜索会重复运行内核，完整覆盖输出的程序可以重复调用，带累加副作用的程序则要为每个候选恢复初始状态。

同一服务有许多不同长度时，按每个形状搜索可能拖慢冷启动。先记录线上常见形状的比例，对高频形状做独立复测，并保留低频形状可用的正确基准。最后在 [第 65 课的 Nsight 时间线](./nsight-timeline.md)上检查这个内核是否真的影响请求完成时间。

## 自测

**基础题** 把 128 行块对应的 425 个程序直接用到 64 行块的配置上，会少启动多少个？为什么数值检查前要重填 NaN？

::: details 查看推导
需要 825 个程序，少了 400 个。未覆盖的输出若恰好保留上一轮的正确结果，错误可能被隐藏。重填 NaN 后，未覆盖处无法与有限的参考值通过比较。
:::

**进阶题** 一个配置在稳态每次节省 0.02 ms，首次搜索额外花 600 ms。忽略其他开销，同一个形状要调用多少次才有净收益？

::: details 查看解法
累计节省时间必须超过搜索成本。30,000 次刚好抵消，至少 30,001 次才开始有正收益。若每次新进程都重新搜索，需按单个进程实际能复用的次数重算。
:::

## 代码与延伸阅读

- [本课的 Python 练习](https://github.com/adamw199112/AI_infra/blob/main/examples/lessons/64_kernel_tuning.py) · 只需 Python 3.10 或更高版本
- [Triton Config 参数](https://triton-lang.org/main/python-api/generated/triton.Config.html)
- [Triton 自动调优与重置参数](https://triton-lang.org/main/python-api/generated/triton.autotune.html)
- [Triton do_bench 计时接口](https://triton-lang.org/main/python-api/generated/triton.testing.do_bench.html)
