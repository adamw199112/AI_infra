"""Lesson 32. Send a short, serial benchmark only to the local lab service."""
import json
import statistics
import time
from urllib.request import Request, urlopen

BASE = "http://127.0.0.1:8000"
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def measure(prompt):
    body = dict(model=MODEL, prompt=prompt, stream=True, max_tokens=8,
                temperature=0, ignore_eos=True)
    req = Request(BASE + "/v1/completions", data=json.dumps(body).encode(),
                  headers={"Content-Type": "application/json"})
    first = None
    begin = time.perf_counter()
    with urlopen(req, timeout=60) as response:
        for raw in response:
            if not raw.startswith(b"data:"):
                continue
            data = raw[5:].strip()
            if data == b"[DONE]":
                break
            event = json.loads(data)
            if "error" in event:
                raise RuntimeError(event["error"])
            if first is None and any(c.get("text") for c in event.get("choices", [])):
                first = time.perf_counter()
    if first is None:
        raise RuntimeError("No nonempty completion event")
    return round((first-begin)*1000, 3)


def counters():
    with urlopen(BASE + "/metrics", timeout=10) as response:
        lines = response.read().decode().splitlines()
    result = []
    for kind in ["hits", "queries"]:
        name = "vllm:prefix_cache_" + kind + "_total"
        values = [float(s.rsplit(None, 1)[-1]) for s in lines
                  if s.startswith((name+"{", name+" "))]
        result.append(sum(values) if values else None)
    return result


def main():
    measure([1000]*513)
    for group in ["distinct", "shared"]:
        before = counters()
        times = []
        for i in range(12):
            prefix = 2000+i if group=="distinct" else 3000
            times.append(measure([prefix]*512+[4000+i]))
        time.sleep(2)  # Counters may be published asynchronously.
        after = counters()
        print(group, "first_ms", times[0], "rest_median_ms",
              statistics.median(times[1:]), "all_ms", times)
        if None not in before+after:
            hits, queries = [y-x for x, y in zip(before, after)]
            print("delta_hits", hits, "delta_queries", queries,
                  "hit_fraction", hits/queries if queries>0 and 0<=hits<=queries else None)
        else:
            print("Counters unavailable. Inspect /metrics and server configuration.")


if __name__ == "__main__":
    main()
