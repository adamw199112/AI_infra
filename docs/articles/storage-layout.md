---
view: article
order: 97
title: 把小文件装进一个大文件，训练就能读得更快吗？
description: 对同一批变长样本做四种真实文件读取，用偏移索引还原随机顺序，再算清合并请求多读了多少字节。
section: storage-io
level: 实战
minutes: 15
---

> 先读 [第 96 课 · 异步预取](./async-prefetch.md)

同样要读 2 MiB 数据，一份训练集有 256 个小文件，另一份只有一个文件。后者可以少打开 255 次文件。它能少读多少次？要回答这个问题，得先知道采样器想按什么顺序拿到样本。

## 把打开文件和搬运字节分开数

读一个小文件，程序通常需要查找路径、打开文件、读取内容、关闭文件。操作系统的目录项缓存和页缓存可能帮上忙。远端文件系统还可能需要查询元数据、检查权限、请求数据。文件很小时，这些固定开销在总耗时中的占比会升高。

假设串行读取，每次打开和关闭合计花 100 微秒，连续传输速率为 1 GiB/s。256 个文件的开关成本就是 25.6 毫秒，而 2 MiB 数据只需约 1.95 毫秒传完。这是用来判断数量级的假设，真实系统还有读取调用、缓存、并发和预取等因素。

```mermaid
graph LR
    A[采样器给出样本编号] --> B[查询偏移和长度]
    B --> C[合并相邻区间]
    C --> D[读取数据块]
    D --> E[按采样顺序交付]
```

打包时可以把一批样本连续写进一个分片文件，另存一份索引。顺序消费时大块读入，再在内存中切出样本。按编号随机取样时，索引能告诉我们要跳到文件的什么位置。两条路径都可以复用同一个已经打开的文件。

## 一份变长索引怎样工作

把六个小样本按顺序紧挨着写下去，得到 `AAcatZbluexy7`。这里只用 ASCII，字符恰好各占一个字节。真实图片和文本都要按**字节**计算位置。

|样本编号|内容|起始偏移|长度|字节区间，左闭右开|
|---|---|---:|---:|---|
|0|AA|0|2|`[0, 2)`|
|1|cat|2|3|`[2, 5)`|
|2|Z|5|1|`[5, 6)`|
|3|blue|6|4|`[6, 10)`|
|4|xy|10|2|`[10, 12)`|
|5|7|12|1|`[12, 13)`|

假设一个批次依次要 `4、1、3、2、1`。若收到一个编号就去定位，会读五次。提前看到整个批次就有了另一个选择。先把不同编号按物理偏移排好，发现 1 到 4 恰好连续。一次读取 `[2, 12)`，共 10 字节，在内存里切好后按原顺序交付，样本 1 要交付两次。

**可以重排读盘顺序，但要保留训练要求的样本顺序和重复次数。** 如果训练还包含随机增强，同一份原始字节的两次出现也可能需要不同的增强结果。

## 实验 · 什么时候值得多读一些

下面用内存字节串模拟一次区间读取。`gap` 是合并两个区间时允许跨过的最大空隙字节数。先只合并紧邻区间，再尝试把两个相距较远的样本合并。

```python
samples = [b"AA", b"cat", b"Z", b"blue", b"xy", b"7"]
data = b"".join(samples)
index = []
pos = 0
for sample in samples:
    index.append((pos, len(sample)))
    pos += len(sample)

def fetch(ids, gap):
    spans = []
    for i in sorted(set(ids), key=lambda j: index[j][0]):
        start, size = index[i]
        if spans and start - spans[-1][1] <= gap:
            spans[-1][1] = start + size
            spans[-1][2].append(i)
        else:
            spans.append([start, start + size, [i]])
    found = {}
    total = 0
    for start, end, members in spans:
        block = data[start:end]
        total += len(block)
        for i in members:
            offset, size = index[i]
            left = offset - start
            found[i] = block[left:left + size]
    assert [found[i] for i in ids] == [samples[i] for i in ids]
    return len(spans), total

for ids, gap, expected in [
    ([4, 1, 3, 2, 1], 0, (1, 10)),
    ([0, 5], 0, (2, 3)),
    ([0, 5], 10, (1, 13)),
]:
    actual = fetch(ids, gap)
    assert actual == expected
    print(ids, gap, actual)
```

只要首尾两个样本时，分开读两次共 3 字节，合并后读一次共 13 字节。以需要的 3 字节为基准，**读放大**为 `13 ÷ 3 ≈ 4.33` 倍。

对串行、无缓存、吞吐近似固定的两次请求，设一次请求的固定开销为 $L$ 秒，传输速度为 $B$ 字节/秒，合并要多读 $G$ 字节。节省一次请求抵得过多读的成本，需要 $G/B < L$。若两次请求原本可以并行，或合并后会挤掉缓存里的热数据，得重新测量。实际实现通常还限制每次读取的最大字节数，避免许多小空隙串起一个巨大区间。

## 在本地创建文件，逐条核对结果

仓库中的 [pack.py](https://github.com/adamw199112/AI_infra/blob/main/examples/data/pack.py) 使用 Python 标准库在独立临时目录生成 256 个样本。偶数编号占 6 KiB，奇数编号占 10 KiB，合计 `128 × 16 KiB = 2 MiB`。程序把各个文件拼成一个二进制分片，保存并重新加载 JSON 索引，运行结束后清理临时目录。

在仓库根目录执行以下命令。第二次故意让样本数不能被每组数量整除。

```bash
python3 -I examples/data/pack.py
python3 -I examples/data/pack.py --samples 17 --group 4
```

第一条命令的实际输出如下。程序把返回的样本编号、完整字节以及序列长度逐一与预期值核对。

```text
mode              open  read  seek     bytes
files-sequential   256   256     0   2097152 OK
files-shuffled     256   256     0   2097152 OK
pack-sequential      1    16     0   2097152 OK
pack-shuffled        1   256   256   2097152 OK
```

- **比较第一、三行**。都按编号读取。打包后每次取连续 16 个样本，因此只需 16 次 `read`。
- **比较第二、四行**。两者用相同的打乱顺序。打包后只打开一次文件，但这一版逐样本执行 `seek` 和 `read`，读取次数依然是 256。
- **检查尾组**。第二条命令生成 17 个样本，顺序打包读取 4 个完整组和 1 个尾样本，共 5 次，四种方式都应读取 137,216 字节。

这里记录的是数据文件在 Python 层的调用次数。建包、载入索引、生成校验数据均未计入。一次 `read` 可能由缓冲区直接满足，也可能引发多次底层读取，`seek` 也不代表一次物理磁盘寻道。数据刚写入，很可能仍在页缓存中。这组结果验证了访问方式和字节正确性，无法换算为生产训练加速比。

## 怎样把这个方案用到训练集上

先看采样器能提供多大的前瞻窗口。如果每次只给出一个随机编号，合并空间很小。若能提前看到整批编号，可以分片内排序、相邻合读、恢复顺序。允许改变采样策略时，还可以打乱分片顺序并在分片内部做有限缓冲的打乱。后者会改变样本间的相关性，尤其要检查按来源、类别或时间排列的数据。

分片大小也影响并行度。分片过少会让按整片分工的读取进程拿不到任务，过多则重新增加打开和调度开销。建议给索引记录分片版本、样本编号、偏移、长度和完整性信息。索引与数据一起发布，避免旧索引指向同名新文件。若将整个文件压成一条连续压缩流，未压缩偏移通常不能直接定位压缩文件里的字节。需要随机访问时，可选择独立压缩块并保存块索引。

[下一课计算多台训练节点共用存储时的请求率和带宽](./shared-storage.md)。

## 自测

**基础题** 一次顺序读取 17 个样本，每次最多读 4 个。若最后一组没有读到，会少多少字节？

::: details 查看推导
最后一个样本的编号为 16，是偶数，占 6 KiB，即 6,144 字节。前四组只有 131,072 字节，还要读第五次才能得到完整的 137,216 字节。
:::

**进阶题** 两段数据相距 128 KiB，串行请求固定开销为 0.2 毫秒，吞吐为 1 GiB/s。按本课模型，合并划算吗？

::: details 查看解法
多读 128 KiB 约需 0.122 毫秒，小于节省的一次固定开销。串行模型下约能省 0.078 毫秒。并发能力、缓存状态或排队情况变化后，要重新评估。
:::

## 代码与延伸阅读

- [本课的 Python 练习](https://github.com/adamw199112/AI_infra/blob/main/examples/lessons/97_storage_layout.py) 和 [真实文件打包与读取程序](https://github.com/adamw199112/AI_infra/blob/main/examples/data/pack.py) · 只需 Python 3.10 或更高版本
- [Python 二进制流、缓冲与定位](https://docs.python.org/3/library/io.html) 和 [临时目录](https://docs.python.org/3/library/tempfile.html)
- [Python tarfile 文档中的成员信息与流式读取](https://docs.python.org/3/library/tarfile.html)
- [Amazon S3 的字节范围读取与性能建议](https://docs.aws.amazon.com/AmazonS3/latest/userguide/optimizing-performance-guidelines.html)
