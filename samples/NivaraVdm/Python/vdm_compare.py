import argparse
import hashlib
import math
import time
from dataclasses import dataclass

import torch
from torch import nn


# Mirrors samples/Nivara.Samples/Vdm/HashEmbeddingGenerator.cs (deterministic, no weights).
def hash_slot(token: str, size: int) -> int:
    digest = hashlib.sha256(token.encode("utf-8")).digest()
    value = int.from_bytes(digest[:4], byteorder="little", signed=False)
    return int(value % size)


def tokenize(text: str):
    token = []
    for ch in text.lower():
        if ch.isalnum():
            token.append(ch)
        elif token:
            yield "".join(token)
            token.clear()
    if token:
        yield "".join(token)


def features(text: str):
    tokens = list(tokenize(text))
    for t in tokens:
        yield "tok:" + t
        if len(t) >= 3:
            for i in range(len(t) - 2):
                yield "ng:" + t[i : i + 3]
    for i in range(len(tokens) - 1):
        yield "bi:" + tokens[i] + "_" + tokens[i + 1]


def embed(text: str, dimensions: int = 384) -> torch.Tensor:
    vec = torch.zeros(dimensions, dtype=torch.float32)
    if not text or text.strip() == "":
        return vec
    for feat in features(text):
        slot = hash_slot(feat, dimensions)
        sign = 1.0 if (hash_slot("sign:" + feat, dimensions * 2) % 2 == 0) else -1.0
        vec[slot] += sign
    norm = torch.linalg.vector_norm(vec).item()
    if norm > 0:
        vec /= norm
    return vec


@dataclass
class Case:
    key: str
    option: str
    outcome: float
    text: str


SEEDS = [
    Case("acct-1", "account", 0.8, "I cannot sign in to my account password reset"),
    Case("acct-2", "account", 0.8, "locked out of account two factor auth"),
    Case("acct-3", "account", 0.7, "username not recognized login issue"),
    Case("bill-1", "billing", 1.0, "charged twice on my invoice payment"),
    Case("bill-2", "billing", 1.0, "refund for duplicate card charge"),
    Case("bill-3", "billing", 0.9, "billing address wrong on receipt"),
    Case("ship-1", "shipping", 0.8, "package not delivered tracking stuck"),
    Case("ship-2", "shipping", 0.8, "wrong item shipped to my address"),
    Case("ship-3", "shipping", 0.7, "delivery delayed missing box"),
]
OPTIONS = ["account", "billing", "shipping"]
QUERY = "I was billed twice and need a refund"


class VdmLinearChoiceHead(nn.Module):
    def __init__(self, dimensions: int, option_count: int):
        super().__init__()
        self.linear = nn.Linear(dimensions, option_count, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


def train_head(dimensions: int, epochs: int = 300, lr: float = 0.05, seed: int = 42):
    torch.manual_seed(seed)
    model = VdmLinearChoiceHead(dimensions, len(OPTIONS))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    x = torch.stack([embed(s.text, dimensions) for s in SEEDS])
    y = torch.tensor([OPTIONS.index(s.option) for s in SEEDS], dtype=torch.long)

    last_loss = 0.0
    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        logits = model(x)
        loss = loss_fn(logits, y)
        loss.backward()
        optimizer.step()
        last_loss = float(loss.item())
    return model, last_loss


def predict(model: VdmLinearChoiceHead, text: str, dimensions: int):
    model.eval()
    with torch.no_grad():
        logits = model(embed(text, dimensions).unsqueeze(0))
        probs = torch.softmax(logits, dim=1).squeeze(0)
    best = int(torch.argmax(probs).item())
    return OPTIONS[best], float(probs[best].item()), probs.tolist()


def run_demo(dimensions: int):
    model, loss = train_head(dimensions)
    choice, confidence, probs = predict(model, QUERY, dimensions)
    print("=== NivaraVdm Python reference (PyTorch) ===")
    print(f"embedder: hash dims={dimensions}  seed=42")
    print(f"train: examples={len(SEEDS)} epochs=300 lr=0.05 last_loss={loss:.4f}")
    print(f"query: \"{QUERY}\"")
    print(f"prediction: {choice} confidence={confidence:.3f}")
    for opt, p in zip(OPTIONS, probs):
        print(f"  - {opt}: {p:.4f}")


def run_benchmark(dimensions: int, warmup: int, iters: int):
    # Benchmark the small-head training+prediction workload (same shape as NivaraVdm hash demo).
    for _ in range(warmup):
        model, _ = train_head(dimensions)
        predict(model, QUERY, dimensions)

    samples_ms = []
    for _ in range(iters):
        sw = time.perf_counter()
        model, _ = train_head(dimensions)
        predict(model, QUERY, dimensions)
        samples_ms.append((time.perf_counter() - sw) * 1000.0)

    samples_ms.sort()
    median = samples_ms[len(samples_ms) // 2]
    mean = sum(samples_ms) / len(samples_ms)
    print("=== NivaraVdm Python reference benchmark (PyTorch) ===")
    print(f"workload: embed 9 labeled cases + train linear head (300 epochs, lr=0.05, Adam, CE) + embed query + predict")
    print(f"dims={dimensions} warmup={warmup} iters={iters}")
    print(f"median={median:.3f} ms  mean={mean:.3f} ms  min={samples_ms[0]:.3f} ms  max={samples_ms[-1]:.3f} ms")


def main():
    parser = argparse.ArgumentParser(description="NivaraVdm PyTorch reference (hash embedder + linear choice head).")
    parser.add_argument("mode", nargs="?", default="demo", choices=["demo", "benchmark"])
    parser.add_argument("--dims", type=int, default=384)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=10)
    args = parser.parse_args()

    if args.mode == "benchmark":
        run_benchmark(args.dims, args.warmup, args.iters)
    else:
        run_demo(args.dims)


if __name__ == "__main__":
    main()

