# LoRA SFT Run Report

## Summary

- **Tool-call/behavior success (base): 0/99 (0.0%)**
- **Tool-call/behavior success (adapted): 96/99 (97.0%)**
- **Delta: +97.0 pp (0.0% -> 97.0%)**

- **Mode:** ft-lora
- **Backend:** silk
- **Precision:** native
- **Quantization:** None
- **Device:** Intel(R) Graphics | OpenCL driver 32.0.101.8826 | Intel(R) Corporation
- **Model:** qwen2.5-0.5b-instruct
- **Template:** qwen
- **Rank:** 8
- **Alpha:** 16
- **Targets:** q,v
- **MaxLen:** 256
- **MaxExamples:** 0
- **Seed:** 42
- **Train examples:** 351
- **Val examples:** 99

## Provenance

- **Dataset path:** samples/data/worklog/test.jsonl
- **Dataset name:** test.jsonl
- **Dataset provenance hash:** 45ee448ee413a6e17fbf3887dc2e62c7ef02694ab1e5cf9b41e57be1f5b29a6d
- **Decode mode:** greedy
- **Eval max new tokens:** 128
- **Timestamp (UTC):** 2026-12-09T08:06:10.5291489Z
- **Command:** E:\khurram-uworx\Nivara\samples\NivaraFineTuning\bin\Release\net11.0\NivaraFineTuning.exe --mode ft-lora --model-dir samples/data/qwen2.5-0.5b-instruct --train-data samples/data/worklog/train.jsonl --val-data samples/data/worklog/test.jsonl --template qwen --epochs 3 --max-len 256 --rank 8 --alpha 16 --targets q,v --seed 42 --silk --precision native --max-new-tokens 128 --per-case-out E:\khurram-uworx\Nivara\release\vCurrent\ft-eval-runofrecord\run\02-lora-train-eval\eval-cases.jsonl --out-dir E:\khurram-uworx\Nivara\release\vCurrent\ft-eval-runofrecord\run\02-lora-train-eval

## Parameters

- **Base params:** 494,032,768
- **Adapter params:** 540,672
- **Trainable params:** 540,672
- **Total params:** 494,573,440

## Training

- **Initial val loss:** 1.8900
- **Best val loss:** 0.0026
- **Best epoch:** 3
- **Elapsed (ms):** 4322233

### Loss curve

| Epoch | Train loss | Val loss |
|---|---:|---:|
| 1 | 0.4551 | 0.0886 |
| 2 | 0.0427 | 0.0056 |
| 3 | 0.0044 | 0.0026 |

## Memory budget (advisory, requested only)

- **Requested advisory budget (bytes):** unspecified
- **Mode:** unspecified (requested budget only; not measured runtime footprint; not a hard runtime cap)

## Adapter

- **Path:** E:\khurram-uworx\Nivara\release\vCurrent\ft-eval-runofrecord\run\02-lora-train-eval\lora-adapter.nva
- **Format:** nivara/lora_adapter-v1
- **SHA256:** 7522dff145b59f7dbb0c8822c3ff457e69e4bcdba9c0d02fd9f2fbc315a9e2d6

## Eval

- **Eval ran:** True
- **Split:** val
- **Examples:** 99
- **Eval elapsed (ms):** 1002586

### Base metrics

```
Base
  case_success=0/99 (0.0%)
  total=99
  valid_structure=0/99 (0.0%)
  ticket=0/99 (0.0%)
  hours=0/99 (0.0%)
  date=0/99 (0.0%)
  multi_ticket=0/12 (0.0%)
  clarification=0/10 (0.0%)
  convention=0/36 (0.0%)
```

### Adapted metrics

```
LoRA-adapted
  case_success=96/99 (97.0%)
  total=99
  valid_structure=99/99 (100.0%)
  ticket=87/99 (87.9%)
  hours=86/99 (86.9%)
  date=87/99 (87.9%)
  multi_ticket=9/12 (75.0%)
  clarification=10/10 (100.0%)
  convention=35/36 (97.2%)
```

### Deltas

```
case_success:    +97.0 pp (0.0% -> 97.0%)
valid_structure: +100.0%
ticket:          +87.9%
hours:           +86.9%
date:            +87.9%
convention:      +97.2%
```

## Parity status

CPU/Silk parity confirmed by controlled synthetic GPU-gated tests; real-checkpoint forward+loss smoke scaffolded.
