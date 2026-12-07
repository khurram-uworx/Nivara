"""EmbeddingGemma-2-270m (text) CPU benchmark - apples-to-apples with NivaraInference.

Matches the Nivara bench shape: same 4 sentences, same SearchDocument prompt,
one sentence at a time, padded to max_length=512, mean-pool + L2 normalize,
float32 CPU, 1 warmup + N timed iterations.

Usage (from repo root):
  python samples/NivaraInference/Python/embeddinggemma2_benchmark.py --model-dir samples/data/embeddinggemma2
"""
import argparse
import os
import time

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default=os.path.join(os.path.dirname(__file__), "..", "..", "data", "embeddinggemma2"))
    parser.add_argument("--prompt", default="title: none | text: {content}")
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=3)
    args = parser.parse_args()

    model_dir = os.path.abspath(args.model_dir)
    sentences = [
        "I cannot sign in to my account password reset",
        "charged twice on my invoice payment",
        "package not delivered tracking stuck",
        "I was billed twice and need a refund",
    ]
    texts = [args.prompt.replace("{content}", s) for s in sentences]

    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=True)
    model = AutoModel.from_pretrained(model_dir, local_files_only=True, dtype=torch.float32, trust_remote_code=True).cpu().eval()

    def embed_one(text):
        inp = tokenizer(text, padding="max_length", truncation=True, max_length=args.max_length, return_tensors="pt")
        with torch.no_grad():
            out = model(**inp)
        hidden = out.last_hidden_state
        mask = inp["attention_mask"].unsqueeze(-1).float()
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
        return pooled[0]

    for _ in range(max(1, args.warmup)):
        for t in texts:
            embed_one(t)

    n = max(1, args.iterations)
    t0 = time.perf_counter()
    for _ in range(n):
        for t in texts:
            embed_one(t)
    t1 = time.perf_counter()

    ms = (t1 - t0) * 1000 / (n * len(texts))
    print(f"PyTorch CPU avg/sentence: {ms:.1f} ms ({n} iters x {len(texts)} sentences)")

    embs = [embed_one(t).cpu().numpy() for t in texts]
    for i, s in enumerate(sentences):
        e = embs[i]
        print(f"[{i}] {s}")
        print(f"    first8: {', '.join(f'{v:.6f}' for v in e[:8])}  norm={np.linalg.norm(e):.6f}")
    print()
    print("Cosine similarities:")
    for i in range(len(embs)):
        print(" ".join(f"{float(np.dot(embs[i], embs[j])):8.4f}" for j in range(len(embs))))


if __name__ == "__main__":
    main()
