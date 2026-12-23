---
view: article
order: 61
title: 如何用 Warp Shuffle 把 1,003 个数加成一个数？
description: 让 32 个线程交换寄存器值，再把八个 Warp 的部分和汇到一个线程块，检查尾部补零和块间归约。
section: cuda-kernels
level: 进阶
minutes: 15
---

> 先读 [第 17 课 · 从零编写第一个 CUDA Kernel](./cuda-vector-add.md) 和 [第 18 课 · 深入理解 Warp 调度与 Occupancy](./warp-occupancy.md)

第 17 课把 1,003 个元素分给 4 个线程块，每块 256 个线程。做向量加法时，末尾多出来的 21 个线程可以直接跳过写入。现在让所有线程合作求一个总和。如果这些线程在第一次交换数据前就返回，剩余线程还能读到正确的值吗？

## 先在一个 Warp 内交换寄存器值

```mermaid
graph LR
    A[每线程一个值] --> B[每个 Warp 求和] --> C[共享八个部分和] --> D[首个 Warp 求块和] --> E[再次归约块和]
```

一个 Warp 里有 32 个线程，每个线程在这个 Warp 中的位置叫 lane，编号为 0 到 31。假设所有 lane 都参与，`__shfl_down_sync(mask, v, d)` 可以把当前 lane 右边距离为 $d$ 的线程持有的 `v` 取到本线程。对默认宽度 32，源编号越过右边界时会返回自己的值。下面只让编号小于 $d$ 的 lane 使用取回的值，确保每次参与加法的两个位置都在范围内。

用 1 到 8 演示一个缩小的归约树。同一轮的每个参与者都读取更新前的值。

|本轮距离|参与加法的 lane|更新后的有效前缀|
|---:|---|---|
|4|0 到 3|6、8、10、12|
|2|0 到 1|16、20|
|1|0|36|

把宽度扩到 32，距离依次取 16、8、4、2、1。经过五轮，只有 lane 0 保证拿到完整的和。这里的掩码 `0xffffffffu` 表示 32 个 lane 都参加交换，和每轮执行加法的线程集合是两回事。把 Shuffle 调用放进 `if (lane < d)` 会让一部分仍在掩码中的线程跳过交换。

## 尾块有 235 个数，线程仍有 256 个

输入按顺序取 1 到 1,003。最后一个块从下标 768 开始，前七个 Warp 覆盖 224 个元素。第八个 Warp 的 lane 0 到 10 读到 993 至 1,003，后 21 个 lane 把寄存器设为加法单位元 0。这样最后一个 Warp 仍按相同的五轮交换，lane 0 得到 10,978。

掩码只说明哪些线程参与操作，不能把未参与线程的寄存器自动变成 0。对于这个固定宽度的归约树，保留所有线程、对越界输入补零，就不需要单独设计不满 32 个有效数时的交换路径。

## 跨 Warp 只搬八个数

Shuffle 的范围在一个 Warp 内。每个 Warp 让 lane 0 把部分和写入共享数组的一个独立槽位，八个 Warp 共用 8 个 FP32 元素，即 32 字节。随后全块执行 `__syncthreads()`，保证首个 Warp 读取时，其余 Warp 的写入已经完成且可见。

首个 Warp 的前 8 个 lane 各取一个部分和，后 24 个填零。再次使用同一棵归约树，由 lane 0 把结果写入 `out[blockIdx.x]`。其他七个 Warp 也必须先经过屏障，之后才结束工作。

## 实验 · 逐层检查中间结果

Python 用列表模拟寄存器。每轮切片只保留下一轮还需要的值。分别测试长度为 0、刚好整除和多出一个元素的输入，避免一个常见误判，即仅在完整块上测试后就认为边界正确。

```python
def warp(values):
    assert len(values) == 32
    for d in (16, 8, 4, 2, 1):
        values = [values[i] + values[i + d] for i in range(d)]
    return values[0]

def block(values):
    assert 0 < len(values) <= 256
    padded = values + [0] * (256 - len(values))
    partial = [warp(padded[i:i+32]) for i in range(0, 256, 32)]
    return warp(partial + [0] * 24)

def one_pass(values):
    return [block(values[i:i+256]) for i in range(0, len(values), 256)]

for n in (0, 1, 31, 32, 33, 255, 256, 257, 1003, 65537):
    data = list(range(1, n + 1))
    while len(data) > 1:
        data = one_pass(data)
        if n == 1003:
            print(data)
    total = data[0] if data else 0
    assert total == n * (n + 1) // 2
```

第一遍打印 `[32896, 98432, 163968, 208210]`，第二遍得到 `[503506]`。当长度为 65,537 时，第一遍有 257 个块和，接下来还要经过 257 到 2、2 到 1 两次归约。长度为 0 时直接返回 0，不启动零维网格。

## 在 CUDA 中跑完两遍

下面的程序固定一维块大小为 256，且只处理本课的 1,003 个数。保存为 `block_reduce.cu`，在具备 NVIDIA GPU、兼容驱动与 CUDA Toolkit 的机器上运行 `nvcc -O3 -lineinfo block_reduce.cu -o block_reduce` 和 `./block_reduce`。

```cpp
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

void check(cudaError_t err) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(err));
        std::exit(1);
    }
}

__device__ float warp_sum(float v) {
    unsigned lane = threadIdx.x % 32;
    for (unsigned d = 16; d; d /= 2) {
        float peer = __shfl_down_sync(0xffffffffu, v, d);
        if (lane < d) v += peer;
    }
    return v;
}

__global__ void sum_pass(const float* x, float* out, int n) {
    __shared__ float sums[8];
    unsigned t = threadIdx.x, lane = t % 32, warp = t / 32;
    int i = blockIdx.x * blockDim.x + t;
    float v = warp_sum(i < n ? x[i] : 0.0f);
    if (lane == 0) sums[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float total = warp_sum(lane < 8 ? sums[lane] : 0.0f);
        if (lane == 0) out[blockIdx.x] = total;
    }
}

int main() {
    constexpr int n = 1003, blocks = (n + 255) / 256;
    static_assert(blocks <= 256, "need another pass");
    float host[n], result, *input, *partial;
    for (int i = 0; i < n; ++i) host[i] = i + 1;
    check(cudaMalloc(&input, sizeof(host)));
    check(cudaMalloc(&partial, blocks * sizeof(float)));
    check(cudaMemcpy(input, host, sizeof(host), cudaMemcpyHostToDevice));
    sum_pass<<<blocks, 256>>>(input, partial, n);
    check(cudaGetLastError());
    sum_pass<<<1, 256>>>(partial, input, blocks);
    check(cudaGetLastError());
    check(cudaMemcpy(&result, input, sizeof(float), cudaMemcpyDeviceToHost));
    check(cudaFree(partial));
    check(cudaFree(input));
    std::printf("sum = %.0f\n", result);
    return result == 503506.0f ? 0 : 1;
}
```

第一次调用的四个块彼此独立，各写一个部分和。第二次调用在同一条 CUDA 流中排在第一次之后，读取全部四个结果，并复用已经读完的原输入缓冲区。最后的阻塞回读把结果交给 CPU。若把两次调用合并成一次，并让块 0 在自己的屏障后直接读其他块的结果，会缺少跨块的执行顺序保证。

## 数值检查和性能检查

本例全是小的非负整数，每个部分和都在 FP32 能精确表示的整数范围内，所以可以直接检验是否等于 503,506。Python 实验使用整数，只验证线程映射。换成普通浮点输入后，归约树和串行累加的舍入顺序不同。可以用 `math.fsum` 计算参考值，并结合数据规模与抵消程度设置绝对和相对误差阈值。

做性能对照时，先固定输入和块大小，把每轮都经过共享内存的写法与这里的两级写法比较。记录每个内核的耗时和一次完整求和的耗时。小数组再快的块内归约也要付出第二次启动的成本。

## 自测

**基础题** 长度改为 257 时，第二个块里实际有多少个线程执行第一次 Warp 归约？多少个线程从输入数组读取值？

::: details 查看推导
256 个线程都参与第一次归约，只有线程 0 读取第 257 个数。其余 255 个线程用零参加运算。第二个块的和就是最后一个输入。
:::

**进阶题** 把块大小直接换成 128，保留 `lane < 8` 的读取条件，会在哪里出错？

::: details 查看解法
128 个线程只有 4 个 Warp，只写了共享数组的前 4 个槽。首个 Warp 错读了另外 4 个未初始化的值。应一起修改网格大小和第二级参与读取的槽数，并确保每个 Warp 仍有 32 个线程参与完整掩码的 Shuffle。
:::

## 代码与延伸阅读

- [本课的 Python 练习](https://github.com/adamw199112/AI_infra/blob/main/examples/lessons/61_block_reduce.py) · 只需 Python 3.10 或更高版本
- [CUDA 编程指南的 Warp Shuffle 函数](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html#warp-shuffle-functions)
- [NVIDIA 对 Warp 级原语和参与掩码的说明](https://developer.nvidia.com/blog/using-cuda-warp-level-primitives/)
