---
view: article
order: 62
title: 让 CUDA 转置内核正确处理 1,000 × 1,024 的矩阵
description: 用三个 CUDA 内核比较跨行写、共享内存重排与填充。追踪最后八行，验证每个输出都读到了正确的输入。
section: cuda-kernels
level: 进阶
minutes: 16
---

> 先读 [第 19 课 · GPU 访存优化实战](./memory-access.md) 和 [第 61 课 · Warp 与线程块的两级求和](./block-reduce.md)

一个转置内核在 1,024 阶方阵上完全正确，把输入缩短 24 行却开始写错数据。哪里最值得检查？先写下转置前后的行宽，再跟踪最后一个元素由谁读入、由谁写回。最后才比较性能。

## 方阵隐藏了两个不同的步长

令输入有 $H$ 行、$W$ 列，输出有 $W$ 行、$H$ 列。两者都按行紧密排列，使用互不重叠的 FP32 缓冲区。输入第 $r$ 行第 $c$ 列转置后的地址关系为

$$
\mathrm{dst}[cH+r]=\mathrm{src}[rW+c]
$$

本课默认 $H=1000$、$W=1024$。输入元素 (3, 5) 位于字下标 3077，输出元素 (5, 3) 位于字下标 5003。若写回时误用了输入行宽，就会写到 5123。在方阵上，两种计算恰好给出相同下标。

```mermaid
graph LR
    A[输入按行读] --> B[写入共享块] --> C[全块同步] --> D[按列读共享块] --> E[输出按行写]
```

## 同一个线程块，三种写法

[完整 CUDA 程序](https://github.com/adamw199112/AI_infra/blob/main/examples/gpu/transpose.cu) 的三种写法都让线程块覆盖 32 行、32 列。块尺寸固定为 `dim3(32, 8)`，一个 Warp 恰好对应一行线程。线程坐标为 $(x,y)$，沿行方向的偏移 $j$ 依次取 0、8、16、24。一个完整块中每个线程搬四个元素。

记输入块左上角坐标为 $(r_0,c_0)$，分别等于 `32 * blockIdx.y` 和 `32 * blockIdx.x`。朴素版本直接读取 $(r_0+y+j,c_0+x)$，随后将行列互换写回。相邻线程读相邻的数，写入时却隔着 $H$ 个字。

两个分块版本先把输入放进共享内存。下面截取关键步骤，编译期常量 `stride` 取 32 或 33，坐标与尺寸均非负，地址运算使用宽整数。

```cpp
__shared__ float shared[32][stride];
for (unsigned j = 0; j < 32; j += 8) {
    if (row0 + y + j < height && col0 + x < width)
        shared[y + j][x] = src[(row0 + y + j) * width + col0 + x];
}
__syncthreads();
for (unsigned j = 0; j < 32; j += 8) {
    if (col0 + y + j < width && row0 + x < height)
        dst[(col0 + y + j) * height + row0 + x] = shared[x][y + j];
}
```

写回时，一个 Warp 内的所有线程都在写输出的同一行 $c_0+y+j$。线程的 $x$ 每增加 1，输出列 $r_0+x$ 也增加 1。为做到这一点，写线程读的是共享数组的一列。跨线程的数据交换要求读取和写回之间有块级屏障。

## 先预测第一条写指令

取网格左上角的完整块，第一个 Warp 的 $y=0$，第一轮 $j=0$。设全局缓冲区起点按 32 字节对齐，一个扇区容纳 8 个 FP32 字。共享内存按 32 个 Bank 建模，每个 32 位字按字下标对 32 取余映射。

|内核|lane $i$ 的输出字下标|全局写覆盖的扇区数|读共享内存时同一 Bank 最多处理的不同字数|
|---|---:|---:|---:|
|`transpose_naive`|$1000i$|32|未使用|
|`transpose_tile32`|$i$|4|32|
|`transpose_tile33`|$i$|4|1|

朴素版本要写 128 字节，却在一次 Warp 写操作里触及 32 个扇区，按覆盖范围算只有 $128/(32\times32)=12.5\%$ 的字节有用。分块后覆盖 4 个扇区。这里统计的是这一条访问的地址集合，不能据此声称整张矩阵的实际显存流量必然下降八倍。

共享数组读出的字下标分别为 $32i$ 和 $33i$。前者让 32 个不同字都落在 Bank 0，后者把它们分到 32 个 Bank。多出的一列只改变相邻行的距离，线程不会把填充值写回输出。每块共享内存从 4096 字节增加到 4224 字节，两种写法的全局地址完全相同。

[打开转置访存实验，对比三种内核的扇区与 Bank →](../labs/transpose.md)

## 证明最后八行不会读到未初始化的槽

默认网格横纵方向都是 32 个块。最下面一排块从输入行 992 开始，只剩 8 行。加载时每个线程只需参与 $j=0$ 这一轮。分块写回时，只有 $x=0$ 到 7 的线程对应有效输出列，但它们要执行四轮写入。对左下角块的首个 Warp，第一条分块写指令只写字下标 992 到 999，恰好覆盖一个扇区。

再看右下角的输入元素 (999, 1023)。块原点是 (992, 992)，线程 $(31,7)$ 在 $j=0$ 时将它放入 `shared[7][31]`。写回者换成线程 $(7,7)$，在 $j=24$ 时读取该槽，写入输出 (1023, 999)。

一般地，写回者读 `shared[x][y+j]`，对应的输入位置正是 $(r_0+x,c_0+y+j)$。写回条件恰好检查这两个输入坐标是否有效，因此合法输出需要的共享槽都已写过。若在读阶段根据线程的首次输入坐标提前退出，遇到右侧残块时，某些原本要负责写回的线程会消失。

## 实验 · 给每一份数据带上原下标

下面用输入的线性下标标记数据。每个块单独建立一份共享槽映射，缺失的读取会触发字典查找错误。输出用字节数组标记，保证没有重复写入或漏写。除了默认矩阵，再测试很窄的矩阵和两个维度都带尾块的矩阵。

```python
def verify(h, w, stride):
    written = bytearray(h * w)
    for r0 in range(0, h, 32):
        for c0 in range(0, w, 32):
            shared = {}
            for y in range(8):
                for j in range(0, 32, 8):
                    for x in range(32):
                        r, c = r0 + y + j, c0 + x
                        if r < h and c < w:
                            shared[(y + j) * stride + x] = r * w + c
            for y in range(8):
                for j in range(0, 32, 8):
                    for x in range(32):
                        r, c = c0 + y + j, r0 + x
                        if r < w and c < h:
                            src = shared[x * stride + y + j]
                            assert divmod(src, w) == (c, r)
                            assert not written[r * h + c]
                            written[r * h + c] = 1
    assert all(written)

for h, w in [(1, 1), (1, 33), (33, 1), (32, 32), (35, 37), (1000, 1024)]:
    for stride in (32, 33):
        verify(h, w, stride)
    print(h, w, "OK")
```

对于 35 × 37，右下角块只有 3 行、5 列有效输入。它要写出 5 行、3 列，合计 15 个元素。把分块写回条件故意换成加载条件，再运行程序，观察第一个失败的形状。即便两个方向的有效元素数相同，位置仍可能不同。

## 在 GPU 上验证结果，再读计时

从仓库根目录运行以下命令。需要 NVIDIA GPU、兼容的驱动和 CUDA Toolkit。程序的两个位置参数依次为输入高度、宽度，也可以都省略。

```bash
nvcc -O3 -lineinfo examples/gpu/transpose.cu -o transpose
./transpose 35 37
compute-sanitizer --tool memcheck ./transpose 35 37
./transpose 1000 1024
```

每个版本先预热 5 次，随后用一对 CUDA Event 计时 50 次连续启动，计算单次平均时间。计时前用 NaN 覆盖输出，计时后回读并逐个比较。转置只复制有限的 FP32 数值，所以可以直接检查相等。请先确认三个内核都输出 PASS、退出码为零，并且内存检查没有报错。

有效带宽按 $8HW/t$ 字节每秒计算，其中 $t$ 是单次平均秒数。默认输入每次逻辑读写合计 8,192,000 字节。计时区间不含主机拷贝和校验。反复使用同一对缓冲区可能命中缓存，小矩阵还会受启动间隙影响。比较三个版本时，保留设备、尺寸和计时条件，分别记录结果。本课的扇区数和冲突度来自地址推导，没有将它们换算成硬件实测时间。

即使分块版本的计时更短，整次推理也未必同步加快。[第 65 课](./nsight-timeline.md) 会把这三个内核放回时间线，检查哪些工作在等待转置完成。

## 自测

**基础题** 如果输入高度改为 1,001，分块写入完整的输出第 1 行、列 0 到 31，覆盖几个扇区？

::: details 查看推导
输出行宽是 1,001 个字。这组下标从 1,001 到 1,032，首尾扇区号分别为 125 和 129，共 5 个。相邻线程仍然连续，只是这一行的起点没有对齐扇区边界。
:::

**进阶题** 只有一列的 33 × 1 输入，首块的线程 $(7,0)$ 在加载时读不到数据。它在写回阶段有任务吗？

::: details 查看解法
有。首轮写回的输出坐标为 (0, 7)，它需要读 `shared[7][0]`。这个槽由线程 $(0,7)$ 从输入 (7, 0) 加载。读阶段提前返回会漏写这个结果。
:::

## 代码与延伸阅读

- [本课的 Python 练习](https://github.com/adamw199112/AI_infra/blob/main/examples/lessons/62_tiled_transpose.py) · 只需 Python 3.10 或更高版本
- [三个内核、CUDA Event 计时和逐元素校验](https://github.com/adamw199112/AI_infra/blob/main/examples/gpu/transpose.cu)
- [NVIDIA 的 CUDA 矩阵转置示例](https://developer.nvidia.com/blog/efficient-matrix-transpose-cuda-cc/)
- [CUDA 最佳实践指南的共享内存与 Bank](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#shared-memory-and-memory-banks)
- [CUDA Runtime 的 Event API](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__EVENT.html)
