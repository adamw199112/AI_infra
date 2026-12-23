"""CPU lab for lessons 37–44. No model, dataset or GPU download required."""
import argparse
import copy
import json
import math
import platform
import statistics
import time

import torch
from torch import nn
from torch.nn import functional as F


VOCAB, WIDTH, CONTEXT = 32, 64, 40
PREFIX = 8
SEED = 37


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(WIDTH)
        self.qkv = nn.Linear(WIDTH, WIDTH*3, bias=False)
        self.out = nn.Linear(WIDTH, WIDTH, bias=False)
        self.ff = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, WIDTH*2),
                                nn.GELU(), nn.Linear(WIDTH*2, WIDTH))

    def forward(self, x):
        b, n, _ = x.shape
        q, k, v = self.qkv(self.norm(x)).view(b,n,3,4,WIDTH//4).permute(2,0,3,1,4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(a.transpose(1, 2).reshape(b, n, WIDTH))
        return x + self.ff(x)


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.tokens = nn.Embedding(VOCAB, WIDTH)
        self.position = nn.Embedding(CONTEXT, WIDTH)
        self.body = nn.Sequential(Block(), Block(), nn.LayerNorm(WIDTH))
        self.head = nn.Linear(WIDTH, VOCAB, bias=False)

    def forward(self, ids):
        x = self.tokens(ids) + self.position(torch.arange(ids.size(1)))
        return self.head(self.body(x))


def sequences():
    # Each row follows a modular progression. Every fifth start/step pair is held out.
    train, test = [], []
    for start in range(VOCAB):
        for stride in [1, 2, 3, 5]:
            row = [(start + stride*i) % VOCAB for i in range(CONTEXT+1)]
            (test if (start+stride) % 5 == 0 else train).append(row)
    return torch.tensor(train), torch.tensor(test)


def train_decoder(data, steps):
    torch.manual_seed(SEED)
    model = Decoder()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    for _ in range(steps):
        row = data[torch.randint(len(data), (16,))]
        logits = model(row[:, :-1])
        loss = F.cross_entropy(logits.flatten(0, 1), row[:, 1:].flatten())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return model.eval()


def quantize_restore(weight, bits, group):
    """Symmetric signed codes in [-7,7] or [-127,127]. Store biased unsigned codes."""
    assert bits in (4, 8) and weight.size(1) % group == 0 and group % 2 == 0
    rows = weight.reshape(-1, group)
    limit = 2**(bits-1)-1
    scale = (rows.abs().amax(1, keepdim=True)/limit).half()
    # Avoid division by zero for empty-range groups and FP16 scale underflow.
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    if not torch.isfinite(scale).all():
        raise ValueError("Scale out of range for fp16")
    code = (rows/scale.float()).round().clamp(-limit, limit).to(torch.int16)
    raw = (code + limit).to(torch.uint8)
    if bits == 4:
        packed = raw[:, ::2] | (raw[:, 1::2] << 4)
        decoded = torch.stack([packed & 15, packed >> 4], dim=-1).reshape_as(raw)
    else:
        packed = decoded = raw
    assert torch.equal(decoded, raw)
    restored = (decoded.float()-limit) * scale.float()
    return restored.view_as(weight), packed.nbytes + scale.nbytes


@torch.inference_mode()
def compare_weights(model, test):
    # At position 0 only the start token is visible. Skip this ambiguous next token.
    reference = model(test[:, :-1])[:, 1:]
    labels = test[:, 2:]
    results = []
    for bits, group in [(32, None), (8, None), (4, None), (4, 32), (4, 16)]:
        candidate = copy.deepcopy(model)
        payload = sum(p.nbytes for p in model.parameters())
        if bits < 32:
            for layer in candidate.modules():
                if isinstance(layer, nn.Linear):
                    w = layer.weight
                    value, stored = quantize_restore(w, bits, group or w.size(1))
                    payload += stored-w.nbytes
                    w.copy_(value)
        scores = candidate(test[:, :-1])[:, 1:]
        ids = scores.argmax(-1)
        ce = F.cross_entropy(scores.flatten(0,1), labels.flatten()).item()
        results.append(dict(bits=bits, group=group or ("row" if bits < 32 else "-"),
                            bytes=payload, nll=ce, ppl=math.exp(ce),
                            accuracy=(ids==labels).float().mean().item(),
                            agreement=(ids==reference.argmax(-1)).float().mean().item()))
    return results


def propose(ids, size, method):
    delta = (ids[-1]-ids[-2]) if method == "delta" else 1
    return [(ids[-1]+delta*i) % VOCAB for i in range(1, size+1)]


def continue_greedy(model, prefix, size, method):
    """Verify an entire proposed block with one causal forward. No KV cache."""
    ids = list(prefix)
    calls = accepted = proposed = 0
    while len(ids) < CONTEXT:
        # Reserve one output slot for the correction or bonus.
        draft = propose(ids, min(size, CONTEXT-len(ids)-1), method)
        x = torch.tensor([ids+draft])
        picks = model(x)[0, len(ids)-1:].argmax(-1).tolist()
        calls += 1
        proposed += len(draft)
        matched = 0
        for guess, answer in zip(draft, picks):
            if guess != answer:
                break
            matched += 1
        accepted += matched
        ids.extend(picks[:matched+1])
    return ids, calls, accepted, proposed


@torch.inference_mode()
def benchmark(model, test, repeats):
    # Two held-out prompts per stride. Reuse the same prompt order for all methods.
    prompts = []
    for d in [1, 2, 3, 5]:
        group = [row[:PREFIX].tolist() for row in test if (row[1]-row[0]).item()%VOCAB==d]
        prompts.extend(group[:2])
    configs = [("base",0), ("plus_one",4), ("delta",1), ("delta",2),
               ("delta",4), ("delta",8)]
    expected = [continue_greedy(model, p, 0, "base")[0] for p in prompts]
    stats = []
    for method, k in configs:
        warm = [continue_greedy(model, p, k, method) for p in prompts]
        assert [r[0] for r in warm] == expected
        calls, accepted, proposed = [sum(r[i] for r in warm) for i in (1,2,3)]
        assert calls + accepted == len(prompts)*(CONTEXT-PREFIX)
        stats.append(dict(method=method, k=k, calls=calls, accepted=accepted,
                          proposed=proposed, samples_ms=[]))
    for repeat in range(repeats):
        for offset in range(len(configs)):
            i = (offset+repeat) % len(configs)
            method, k = configs[i]
            start = time.perf_counter_ns()
            result = [continue_greedy(model, p, k, method) for p in prompts]
            ms = (time.perf_counter_ns()-start)/1e6
            assert [r[0] for r in result] == expected
            stats[i]["samples_ms"].append(round(ms, 3))
    for entry in stats:
        entry["median_ms"] = statistics.median(entry["samples_ms"])
        entry["speedup"] = stats[0]["median_ms"]/entry["median_ms"]
    return stats


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--repeats", type=int, default=12)
    args = p.parse_args()
    if min(args.steps,args.repeats) < 1:
        p.error("steps and repeats must be positive")
    torch.set_num_threads(1)
    train, test = sequences()
    model = train_decoder(train, args.steps)
    meta = dict(python=platform.python_version(), torch=torch.__version__,
                device="cpu", threads=torch.get_num_threads(), seed=SEED,
                train_rows=len(train), test_rows=len(test), steps=args.steps,
                repeats=args.repeats, parameters=sum(p.numel() for p in model.parameters()))
    print(json.dumps(dict(config=meta, weights=compare_weights(model,test),
                          decode=benchmark(model,test,args.repeats)), indent=2))


if __name__ == "__main__":
    main()
