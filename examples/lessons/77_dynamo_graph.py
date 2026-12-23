"""第 77 课 · torch.compile 第一次调用时，TorchDynamo 捕获了什么？"""

ops = {"add": lambda x: x + 1, "mul": lambda x: x * 2,
       "relu": lambda x: max(0, x)}

def replay(regions):
    cache, events, answers = {}, [], []
    for x in (2, -3):
        for name, steps in regions:
            if name == "eager":
                events.append("eager")
            else:
                if name not in cache:
                    cache[name] = steps
                    events.append("build")
                assert cache[name] == steps
                events.append("run")
            for op in steps:
                x = ops[op](x)
        answers.append(x)
    print(events, answers)
    return events.count("build"), events.count("run"), answers

whole = [("A", ["add", "mul", "relu"])]
split = [("A", ["add"]), ("eager", ["mul"]), ("B", ["relu"])]
assert replay(whole) == (1, 2, [6, 0])
assert replay(split) == (2, 4, [6, 0])
