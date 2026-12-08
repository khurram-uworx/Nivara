# LoRA SFT Run Report

## Summary

- **Tool-call/behavior success (base): 0/1 (0.0%)**
- **Tool-call/behavior success (adapted): 0/1 (0.0%)**
- **Delta: 0.0 pp (0.0% -> 0.0%)**

- **Mode:** ft-lora
- **Backend:** silk
- **Precision:** native
- **Device:** Intel(R) Graphics | OpenCL driver 32.0.101.8826 | Intel(R) Corporation
- **Model:** qwen2.5-0.5b-instruct
- **Template:** qwen
- **Rank:** 8
- **Alpha:** 16
- **Targets:** q,v
- **MaxLen:** 128
- **MaxExamples:** 1
- **Seed:** 42
- **Train examples:** 1
- **Val examples:** 1

## Provenance

- **Dataset path:** samples/data/worklog/test.jsonl
- **Dataset name:** test.jsonl
- **Dataset provenance hash:** 45ee448ee413a6e17fbf3887dc2e62c7ef02694ab1e5cf9b41e57be1f5b29a6d
- **Decode mode:** greedy
- **Eval max new tokens:** 128
- **Timestamp (UTC):** 2026-12-07T19:51:47.6081028Z
- **Command:** E:\khurram-uworx\Nivara\samples\NivaraFineTuning\bin\Release\net11.0\NivaraFineTuning.exe --mode ft-lora --model-dir samples/data/qwen2.5-0.5b-instruct --train-data samples/data/worklog/train.jsonl --val-data samples/data/worklog/test.jsonl --template qwen --epochs 1 --max-len 128 --max-examples 1 --rank 8 --alpha 16 --targets q,v --seed 42 --silk --precision native --max-new-tokens 128 --per-case-out E:\khurram-uworx\Nivara\release\vCurrent\ft-eval-runofrecord\smoke\ft-lora-smoke\eval-cases.jsonl --out-dir E:\khurram-uworx\Nivara\release\vCurrent\ft-eval-runofrecord\smoke\ft-lora-smoke

## Parameters

- **Base params:** 494,032,768
- **Adapter params:** 540,672
- **Trainable params:** 540,672
- **Total params:** 494,573,440

## Training

- **Initial val loss:** 16.4534
- **Best val loss:** 16.3532
- **Best epoch:** 1
- **Elapsed (ms):** 2830

### Loss curve

| Epoch | Train loss | Val loss |
|---|---:|---:|
| 1 | 15.7941 | 16.3532 |

## Memory budget (advisory, requested only)

- **Requested advisory budget (bytes):** unspecified
- **Mode:** unspecified (requested budget only; not measured runtime footprint; not a hard runtime cap)

## Adapter

- **Path:** E:\khurram-uworx\Nivara\release\vCurrent\ft-eval-runofrecord\smoke\ft-lora-smoke\lora-adapter.json
- **Format:** nivara-lora-sft-adapters-v1
- **SHA256:** 5fcf8a85353c117824a429cd22444056421e0d578e9405471ffba8846135bf99

## Eval

- **Eval ran:** True
- **Split:** val
- **Examples:** 1
- **Eval elapsed (ms):** 13613

### Base metrics

```
Base
  case_success=0/1 (0.0%)
  total=1
  valid_structure=0/1 (0.0%)
  ticket=0/1 (0.0%)
  hours=0/1 (0.0%)
  date=0/1 (0.0%)
  multi_ticket=0/1 (0.0%)
  clarification=0/0 (100.0%)
  convention=0/0 (100.0%)
```

### Adapted metrics

```
LoRA-adapted
  case_success=0/1 (0.0%)
  total=1
  valid_structure=0/1 (0.0%)
  ticket=0/1 (0.0%)
  hours=0/1 (0.0%)
  date=0/1 (0.0%)
  multi_ticket=0/1 (0.0%)
  clarification=0/0 (100.0%)
  convention=0/0 (100.0%)
```

### Deltas

```
case_success:    0.0 pp (0.0% -> 0.0%)
valid_structure: 0.0%
ticket:          0.0%
hours:           0.0%
date:            0.0%
convention:      0.0%
```

## Parity status

CPU/Silk parity confirmed by controlled synthetic GPU-gated tests; real-checkpoint forward+loss smoke scaffolded.
