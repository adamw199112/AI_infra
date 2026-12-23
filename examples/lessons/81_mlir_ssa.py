"""第 81 课 · 怎样读懂一段 MLIR 的类型和数据依赖？"""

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
