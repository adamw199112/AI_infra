"""离线核对 nccl-tests v2.17.6 的单次 all_reduce_perf 文本输出。

仅支持单组、float sum、按倍数扫描、time (us)、双模式、普通十进制。
省略路径时读取旁边的合成样本。脚本不连接设备，也不执行通信。
"""

import argparse
from decimal import Decimal
from pathlib import Path
import re


SAMPLE = Path(__file__).with_name("nccl-sample.txt")
HEADER = [
    "# out-of-place in-place",
    "# size count type redop root" + " time algbw busbw #wrong" * 2,
    "# (B) (elements)" + " (us) (GB/s) (GB/s)" * 2,
]


def checked_rows(text, ranks):
    """先检查完整性、测试配置和两组 #wrong，全部通过才返回数据行。"""
    lines = [" ".join(line.split()) for line in text.splitlines() if line.strip()]
    if not lines or lines[-1] != "# Collective test concluded: all_reduce_perf":
        raise ValueError("缺少 all_reduce_perf 结束标记")
    if any("FAILED" in line or line.startswith("# error:") for line in lines):
        raise ValueError("报告包含失败或错误信息")
    if lines.count(HEADER[0]) != 1 or lines.count("# Out of bounds values : 0 OK") != 1:
        raise ValueError("需要一份完整且通过校验的报告")
    start = lines.index(HEADER[0])
    end = lines.index("# Out of bounds values : 0 OK")
    if lines[start:start + 3] != HEADER or end <= start + 3:
        raise ValueError("需要带单位的标准 13 列表头和数据行")
    if any(not line.startswith("#") for line in lines[:start] + lines[end:]):
        raise ValueError("表格以外存在其他输出")

    devices = [line.split() for line in lines[:start] if line.startswith("# Rank ")]
    if (ranks < 2 or len(devices) != ranks or
            any(row[2:5] != [str(i), "Group", "0"] for i, row in enumerate(devices))):
        raise ValueError("请核实 --ranks、设备列表与单组配置")
    config = [line for line in lines[:start] if line.startswith("# nThread ")]
    if len(config) != 1 or not re.search(r" validation: [1-9][0-9]* ", config[0]):
        raise ValueError("缺少唯一的测试配置，或未开启校验")
    scan = re.search(r"minBytes (\d+) maxBytes (\d+) step: (\d+)\(factor\)", config[0])
    if not scan:
        raise ValueError("只支持按倍数扫描")
    size, limit, factor = map(int, scan.groups())
    if not 0 < size <= limit or size % 4 or factor < 2:
        raise ValueError("请检查扫描范围、步长与 float 对齐")

    rows = []
    for line in lines[start + 3:end]:
        fields = line.split()
        if len(fields) != 13 or fields[2:5] != ["float", "sum", "-1"]:
            raise ValueError("只支持 13 列的 float sum AllReduce")
        if size > limit or fields[:2] != [str(size), str(size // 4)]:
            raise ValueError(f"检查缺行、重复行或 count，期望 {size} B")
        for mode, offset in [("out-of-place", 5), ("in-place", 9)]:
            if fields[offset + 3] != "0":
                raise ValueError(f"{size} B {mode} 的 #wrong 非零或未校验")
            rows.append((size, mode, fields[offset:offset + 3]))
        size *= factor
    if size <= limit:
        raise ValueError("扫描缺少末尾的消息尺寸")
    return rows


def bounds(token):
    """显示值按末位四舍五入，返回可能的真值区间。"""
    if not re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", token):
        raise ValueError(f"不支持的数值 {token!r}")
    value = Decimal(token)
    half = Decimal("0.5").scaleb(value.as_tuple().exponent)
    return value - half, value + half


def report(text, ranks):
    rows = checked_rows(text, ranks)
    factor = Decimal(2 * (ranks - 1)) / ranks
    output = [f"{ranks} ranks | size (B) | mode | time (us) | algbw / busbw (GB/s)"]
    for size, mode, (time, alg, bus) in rows:
        low, high = bounds(time)
        if low <= 0:
            raise ValueError("时间过短或为零，无法可靠换算")
        # 三列必须容许同一个未舍入的 algbw。
        a0, a1 = bounds(alg)
        b0, b1 = bounds(bus)
        s = Decimal(size) / 1000
        if max(s / high, a0, b0 / factor) > min(s / low, a1, b1 / factor):
            raise ValueError(f"{size} B {mode} 的时间与带宽不一致")
        output.append(f"{size:>10}  {mode:<12}  {time:>8}  {alg:>6} / {bus:>6}")
    if "# SYNTHETIC" in text:
        output.insert(0, "合成样本，未使用真实硬件")
    return "\n".join(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, nargs="?", default=SAMPLE)
    parser.add_argument("--ranks", type=int, default=8, help="预期的单组 rank 数，默认 8")
    args = parser.parse_args()
    try:
        print(report(args.path.read_text(encoding="utf-8"), args.ranks))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
