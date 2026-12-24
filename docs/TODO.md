# Issue #2030 follow-up — INT8 prefill-logits symmetry + drift contract

## GitHub issues log

- [ ] #2030 — Add Silk BF16+INT8 real-checkpoint parity gate for SmolLM/Qwen (PR #2038 open; this follow-up)

> Reminder (iterative-work): as each task executes, if you find deferred work or a concern outside this plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record its number here. Do not rely on memory or wait until the end of the plan.

## Problem

PR #2038 added BF16+INT8 greedy+prefill gates. Two gaps remain on the same surface:
- F32+INT8 real-checkpoint prefill-logits gate is missing for SmolLM/Qwen (INT8 has greedy only; INT4 has greedy+prefill; BF16+INT8 now has greedy+prefill).
- BF16+INT8 prefill-logit numeric drift was observed (argmax/greedy exact). Need evidence whether drift is BF16-source-specific (compare F32+INT8 prefill logits on same device) and record contract clearly.

## Grounding (G1)

- Existing pattern: `RealCheckpoint_Int4_PrefillLogits_CpuMatchesSilk` (F32 source, `QuantizeWeightsToInt4`, `ForwardPrefill`+cache slice 0..vocab) exists for both models and passes tight `LogitToleranceScale` (2e-3). INT8 greedy exists for both.
- Proposed F32+INT8 prefill test is the direct analogue of INT4 prefill (swap Int4->Int8). CPU ref: `LlamaLoader.Load<float,float>` + `QuantizeWeightsToInt8()`; Silk: F32 tensor session ctor + `Int8Block32`. Same shape as existing INT8 greedy.
- BF16+INT8 drift (measured 2026-12-24, Intel Ultra 2 / OpenCL 3.0 NEO 32.0.101.8991): SmolLM 0.308/27.4 (1.1%), Qwen 0.623/18.3 (3.4%), argmax exact. Hypothesis: BF16-source-specific (CPU keeps BF16 storage/embedding lookup; Silk dequantizes BF16->F32 before quantization). F32+INT8 prefill-logits result will confirm/refute.
- Blast radius: same 2 test files only; no production code/docs/pins/API.

## Proposed changes

1. Add `RealCheckpoint_Int8_PrefillLogits_CpuMatchesSilk()` to both real-checkpoint fixtures (F32 source, tight default tolerance like INT4 prefill).
2. Run it on the real device; record evidence. If it passes tight tolerance, that confirms BF16-source-specific drift (no code change needed, just evidence). If it fails, diagnose before relaxing.
3. Keep BF16+INT8 prefill-logit wider tolerance/comment (already evidence-backed); no further contract change unless evidence shows otherwise.

## Verification

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- `dotnet build tests/Nivara.Tests/Nivara.Tests.csproj -c Release`
- Targeted: `dotnet test ... --filter "FullyQualifiedName~RealCheckpoint_Int8_PrefillLogits_CpuMatchesSilk|FullyQualifiedName~RealCheckpoint_Bf16_Int8"` (and/or full real-checkpoint filter).

## Planned commits

1. `docs: plan #2030 INT8 prefill-logits symmetry follow-up in TODO.md`
2. `test: add Silk F32+INT8 real-checkpoint prefill-logits parity gates`
3. `docs: remove TODO.md — plan executed` (after G2)
