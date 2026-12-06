"""Reference embeddings for EmbeddingGemma-2 (text-only) used as correctness source of truth.

This script prefers sentence-transformers (model-card path). It prints per-input embedding
stats and saves float32 embeddings for C# parity checks.

Usage:
  python embeddinggemma2_compare.py --model-dir ../../data/embeddinggemma2
"""
import argparse
import os
import sys
import time

import numpy as np


def l2_normalize(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v if n == 0 else (v / n)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default=os.path.join(os.path.dirname(__file__), "..", "..", "data", "embeddinggemma2"))
    parser.add_argument("--prompt", default="title: none | text: {content}")
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--save", default="")
    args = parser.parse_args()

    model_dir = os.path.abspath(args.model_dir)
    sentences = [
        "I cannot sign in to my account password reset",
        "charged twice on my invoice payment",
        "package not delivered tracking stuck",
        "I was billed twice and need a refund",
    ]

    texts = [args.prompt.replace("{content}", s) for s in sentences]
    print(f"model_dir: {model_dir}")
    print(f"prompt: {args.prompt}")
    print(f"max_length: {args.max_length}")
    for i, s in enumerate(sentences):
        print(f"[{i}] {s}")
    print()

    # Preferred path: sentence-transformers (matches model card).
    try:
        from sentence_transformers import SentenceTransformer
        import torch

        dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float32
        model = SentenceTransformer(
            model_dir,
            trust_remote_code=True,
            model_kwargs={"torch_dtype": dtype},
            config_kwargs={"vision_config": None, "audio_config": None},
        )
        model.max_seq_length = args.max_length

        times = []
        embeddings = []
        for t in texts:
            sw = time.perf_counter()
            emb = model.encode(t, convert_to_numpy=True, normalize_embeddings=True)
            times.append((time.perf_counter() - sw) * 1000)
            embeddings.append(np.asarray(emb, dtype=np.float32).reshape(-1))
        embeddings = np.stack(embeddings)
        backend = f"sentence-transformers ({dtype})"
    except Exception as ex:
        print(f"sentence-transformers path unavailable: {ex}")
        print("Falling back to transformers AutoModel (mean-pool + normalize).")
        import torch
        from transformers import AutoTokenizer, AutoModel

        tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=True)
        model = AutoModel.from_pretrained(model_dir, local_files_only=True, trust_remote_code=True)
        model.eval()
        times = []
        embeddings = []
        with torch.no_grad():
            for t in texts:
                encoded = tokenizer(t, padding=True, truncation=True, max_length=args.max_length, return_tensors="pt")
                sw = time.perf_counter()
                outputs = model(**encoded)
                times.append((time.perf_counter() - sw) * 1000)
                hidden = outputs.last_hidden_state[0].detach().cpu().float().numpy()
                mask = encoded["attention_mask"][0].detach().cpu().numpy().astype(np.float32)
                denom = max(mask.sum(), 1.0)
                pooled = (hidden * mask[:, None]).sum(axis=0) / denom
                embeddings.append(l2_normalize(pooled.astype(np.float32)))
        embeddings = np.stack(embeddings)
        backend = "transformers-auto"

    print(f"backend: {backend}")
    print(f"total: {sum(times):.1f} ms, avg: {np.mean(times):.1f} ms/text")
    print(f"dim: {embeddings.shape[1]}")
    print()

    for i, s in enumerate(sentences):
        emb = embeddings[i]
        print(f"[{i}] {s}")
        print(f"    first 10: [{', '.join(f'{v:.8f}' for v in emb[:10])}]")
        print(f"    stats: min={emb.min():.8f}, max={emb.max():.8f}, mean={emb.mean():.8f}, L2 norm={np.linalg.norm(emb):.8f}")
        print()

    print("Cosine Similarity Matrix:")
    print("       ", end="")
    for i in range(len(sentences)):
        print(f"  [{i}]   ", end="")
    print()
    for i in range(len(sentences)):
        print(f"  [{i}]  ", end="")
        for j in range(len(sentences)):
            sim = float(np.dot(embeddings[i], embeddings[j]) / (np.linalg.norm(embeddings[i]) * np.linalg.norm(embeddings[j])))
            print(f"{sim:7.4f} ", end="")
        print()

    save_path = args.save or os.path.join(model_dir, "compare_embeddinggemma2_py.bin")
    embeddings.astype(np.float32).tofile(save_path)
    print()
    print(f"Saved embeddings to {save_path}")


if __name__ == "__main__":
    main()
