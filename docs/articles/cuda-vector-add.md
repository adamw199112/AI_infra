---
view: article
order: 17
title: 从零编写第一个 CUDA Kernel
description: 把向量加法映射到 Grid、Block 和 Thread，检查尾块越界与异步错误。
section: cuda
level: 基础
minutes: 13
---

> 先读 [第 4 课 · GPU 架构](./gpu-architecture.md) 和 [第 5 课 · GPU 存储](./gpu-memory.md)

把两个长度为 1,003 的向量相加，为什么最后 21 个线程不应该碰显存？这个小问题贯穿了 GPU 程序的索引、边界和验证过程。先在纸上完成一次映射，再动手编译。

## 一个线程负责一个输出

```mermaid
graph LR
    A[分配与拷贝] --> B[启动 Grid] --> C[线程定位] --> D[同步与核对]
```

主机端组织输入、分配设备内存并提交一个网格 Grid。网格由多个线程块 Block 组成。块内线程可以通过共享内存和屏障协作。不同块的调度先后由设备决定，不能依赖第 0 块先写好数据再让第 1 块读取。

一维网格中，线程的全局位置等于块编号乘每块线程数，再加块内线程号。假设每块 256 个线程，块 2 的线程 7 对应元素 519。向量加法的三个数组互不重叠，每个输出只有一个写入者，因此无需块内屏障。

```cpp
__global__ void add(const float* a, const float* b, float* c, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) c[i] = a[i] + b[i];
}
```

## 为什么要向上取整

令元素数为 $N$、块大小为 $T$，启动块数为 $\lceil N/T\rceil$。正整数情形可以用 `(N+T-1)/T` 的整数除法实现。只用 `N/T` 会漏掉尾部。若 $N=0$，应直接返回，避免提交零维网格。更长的向量需考虑索引乘法与字节数的整数溢出。

## 实验 · 让每次写入留下痕迹

用 Python 模拟所有合法和越界线程。给每个位置加一个写入计数，即使两个线程碰巧写出相同的数，也能发现重复写入。

```python
n, block = 1003, 256
hits = [0]*n
c = [None]*n
grid = (n+block-1)//block
for b in range(grid):
    for t in range(block):
        i = b*block+t
        if i < n:
            hits[i] += 1
            c[i] = i+2
assert min(hits) == max(hits) == 1
assert c == [i+2 for i in range(n)]
print(grid, grid*block-n, c[-1])
```

得到 4 块、21 个不写入的线程、末元素 1004。最后一块从下标 768 开始，有 235 个有效线程。把长度换成 255、256、257 再跑三次。正好整除的输入常常让边界错误逃过测试。

## 在显卡上执行并定位错误

仓库提供[完整的 CUDA 程序](https://github.com/adamw199112/AI_infra/blob/main/examples/gpu/vector_add.cu)，需要 NVIDIA 驱动、兼容的 CUDA Toolkit 和主机 C++ 编译器。在项目根目录运行。程序将输入放大到 $2^{22}+3$，连续提交 21 次便于后续剖析，最终逐元素检查。

```bash
nvcc -O3 -lineinfo examples/gpu/vector_add.cu -o vector_add
./vector_add
compute-sanitizer --tool memcheck ./vector_add
```

`cudaGetLastError` 紧随启动语句检查提交错误。执行越界可能稍后才暴露，实验程序在回读前显式同步并检查返回码。调试时可以在可疑启动之后增加同步缩小范围，测量吞吐量时再移除不必要的等待。验收条件包括程序输出 PASS、退出码为零，以及内存检查未发现非法访问。

## 从正确性走向带宽

每个 FP32 输出的逻辑流量为两个 4 字节读和一个 4 字节写，只对应一次加法。计时应把一次性分配、主机传输和设备执行分开。反复读取同一组数组可能命中缓存，因此用 $12N/t$ 计算的是有效带宽，不能直接当作实际 HBM 流量。

[打开GPU 线程调度模拟器，逐项对照结果 →](../labs/warps.md)

## 自测

**基础题** 第 3 块中最大的有效线程号是多少？

::: details 查看推导
1,002 减 3 × 256 等于 234。线程号从 0 开始，所以共有 235 个有效线程。
:::

**进阶题** 要在固定网格下处理更大的输入，怎样保证每个位置只写一次？

::: details 查看解法
让线程从自己的全局编号开始，每轮前进 gridDim.x × blockDim.x。不同线程的余数不同，所有下标都有唯一的商和余数。循环计数使用足够宽的整数。
:::

## 代码与延伸阅读

- [本课的 Python 练习](https://github.com/adamw199112/AI_infra/blob/main/examples/lessons/17_cuda_vector_add.py) · 只需 Python 3.10 或更高版本
- [CUDA 编程指南](https://docs.nvidia.com/cuda/cuda-programming-guide/)
- [Compute Sanitizer 手册](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html)
