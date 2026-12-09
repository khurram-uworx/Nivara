# LoRA SFT Run Report

## Summary

- **Tool-call/behavior success (base): 0/1 (0.0%)**

- **Mode:** ft-eval
- **Backend:** silk
- **Precision:** native
- **Quantization:** (unspecified)
- **Device:** Intel(R) Graphics | OpenCL driver 32.0.101.8826 | Intel(R) Corporation
- **Model:** qwen2.5-0.5b-instruct
- **Template:** qwen
- **Rank:** 8
- **Alpha:** 16
- **Targets:** q,v
- **MaxLen:** 128
- **MaxExamples:** 1
- **Seed:** 42
- **Train examples:** 0
- **Val examples:** 1

## Provenance

- **Dataset path:** samples/data/worklog/test.jsonl
- **Dataset name:** test.jsonl
- **Dataset provenance hash:** 45ee448ee413a6e17fbf3887dc2e62c7ef02694ab1e5cf9b41e57be1f5b29a6d
- **Decode mode:** greedy
- **Eval max new tokens:** 128
- **Timestamp (UTC):** 2026-12-09T06:28:19.7185499Z
- **Command:** E:\khurram-uworx\Nivara\samples\NivaraFineTuning\bin\Release\net11.0\NivaraFineTuning.exe --mode ft-eval --model-dir samples/data/qwen2.5-0.5b-instruct --test-data samples/data/worklog/test.jsonl --template qwen --max-new-tokens 128 --max-examples 1 --silk --precision native --per-case-out E:\khurram-uworx\Nivara\release\vCurrent\ft-eval-runofrecord\smoke\ft-eval-smoke\eval-cases.jsonl --out-dir E:\khurram-uworx\Nivara\release\vCurrent\ft-eval-runofrecord\smoke\ft-eval-smoke

## Parameters

- **Base params:** 0
- **Adapter params:** 0
- **Trainable params:** 0
- **Total params:** 0

## Training

- **Initial val loss:** 0.0000
- **Best val loss:** 0.0000
- **Best epoch:** 0
- **Elapsed (ms):** 0

## Memory budget (advisory, requested only)

- **Requested advisory budget (bytes):** unspecified
- **Mode:** unspecified (requested budget only; not measured runtime footprint; not a hard runtime cap)

## Adapter

- **Path:** (none)
- **Format:** (none)
- **SHA256:** (none)

## Eval

- **Eval ran:** True
- **Split:** test
- **Examples:** 1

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

## Parity status

CPU/Silk parity confirmed by controlled synthetic GPU-gated tests.
