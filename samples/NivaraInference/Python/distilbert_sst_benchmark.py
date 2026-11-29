"""DistilBERT SST-2 inference benchmark (same methodology as C# Nivara sample)."""
import time, os, sys
import torch
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from hf_loader import MODELS_DIR
from transformers import AutoTokenizer, AutoModelForSequenceClassification


def main():
    print("=== HuggingFace DistilBERT SST-2 Inference (same weights as C#) ===")
    print()

    model_dir = os.path.join(MODELS_DIR, "distilbert_sst")
    print(f"Loading tokenizer and model from {model_dir}...")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir, local_files_only=True)
    model.eval()

    param_count = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {param_count:,}")
    print()

    text = "This is a long test sentence that will be tokenized to demonstrate the performance of the DistilBERT SST-2 model inference across multiple tokens for benchmarking purposes."

    encoded = tokenizer(text, padding="max_length", truncation=True, max_length=128, return_tensors="pt")

    print(f"Input text length: {len(text.split())} words")
    print(f"Input tokens: {encoded['input_ids'].shape[1]}")
    print()

    # Warmup
    print("Warmup (3 passes)...")
    with torch.no_grad():
        for _ in range(3):
            model(**encoded)

    # Benchmark
    print("Benchmarking (10 passes)...")
    times = []
    for _ in range(10):
        start = time.perf_counter()
        with torch.no_grad():
            outputs = model(**encoded)
        elapsed = (time.perf_counter() - start) * 1000
        times.append(elapsed)

    avg = sum(times) / len(times)
    print(f"  Average: {avg:.1f} ms")
    print(f"  Min:     {min(times):.0f} ms")
    print(f"  Max:     {max(times):.0f} ms")
    print()

    logits = outputs.logits[0].numpy()
    probs = torch.softmax(outputs.logits[0], dim=-1).numpy()
    label = "NEGATIVE" if logits[0] > logits[1] else "POSITIVE"
    print(f"Predicted: {label}")
    print(f"Logits: {logits.tolist()}")
    print(f"Probs:  {probs.tolist()}")


if __name__ == "__main__":
    main()
