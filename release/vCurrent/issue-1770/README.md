# Issue #1770 — Silk LoRA decode perf (reference measurement)

Date: 2026-12-12
Machine: Windows, Intel(R) Graphics (iGPU)
Model: Qwen2.5-0.5B-Instruct (BF16 storage / F32 compute), Silk/OpenCL
Adapter: Ionio-ai/Qwen2.5-0.5B-Instruct-Ecommerce-Extraction-LoRA (PEFT, safetensors)
LoRA: r=32, alpha=64, dropout=0.05 (ignored for inference), 7 targets (q/k/v/o/gate/up/down), 24 layers
Prompt: "men's Nike running shoes in red under $100"
Mode: --qwen ecommerce-extract --silk, greedy
Commands: see adapter-unmerged-silk.txt / adapter-merged-silk.txt

Results:
- --adapter --silk (runtime LoRA, unmerged): model ready 32212 ms, 20 tokens / 17627 ms = 1.1 tok/s
- --merge-adapter --silk (CPU-materialized merge, then plain Silk): model ready 76927 ms, 20 tokens / 5150 ms = 3.9 tok/s
- Output identical: {"product_type":"running shoes","brand":"Nike","color":"red","price_max":null}

Note: single-run reference measurement on this machine/config; not a universal claim.
