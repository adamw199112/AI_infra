"""第 82 课 · 先消除加零，为什么能少做一次乘法？"""

original = [
    ("zero", "constant"), ("a", "addi", "x", "zero"),
    ("b", "muli", "a", "x"), ("c", "muli", "x", "x"),
    ("unused", "addi", "x", "x"), ("out", "addi", "b", "c"),
]

def apply(code, rule):
    kept = []
    if rule == "dce":
        live = {"out"}
        for row in reversed(code):
            if row[0] in live:
                kept.append(row)
                live.update(row[2:])
        return kept[::-1]

    aliases, seen = {}, {}
    for name, op, *inputs in code:
        args = tuple(aliases.get(arg, arg) for arg in inputs)
        key = (op, *args)
        if rule == "zero" and op == "addi" and args[1] == "zero":
            aliases[name] = args[0]
        elif rule == "cse" and key in seen:
            aliases[name] = seen[key]
        else:
            seen[key] = name
            kept.append((name, *key))
    return kept

def evaluate(code, x):
    values = {"x": x % 2**32}
    for name, op, *args in code:
        if op == "constant":
            result = 0
        else:
            a, b = (values[arg] for arg in args)
            result = a + b if op == "addi" else a * b
        values[name] = result % 2**32
    return values["out"]

print(evaluate(original, 32768))
for order, expected in [
    ("zero cse dce", [6, 5, 4, 2]),
    ("cse zero dce cse", [6, 6, 5, 3, 2]),
    ("dce zero cse dce", [6, 5, 4, 3, 2]),
]:
    code = original
    counts = [len(code)]
    for rule in order.split():
        code = apply(code, rule)
        counts.append(len(code))
        for x in [0, 1, -7, 32768, 46341, 65536, 2147483647, -2147483648]:
            assert evaluate(code, x) == 2 * x * x % 2**32
    assert counts == expected and code == [
        ("b", "muli", "x", "x"), ("out", "addi", "b", "b")]
    print(order, counts)
