# Plan: Fill #1863 training parity gaps (evidence capture + stale issue refs)

## GitHub issues log

- [ ] #1863 — promote all Silk trainer rows to full CPU/Silk parity with release evidence (this work continues)

## Problem

Follow-up on PR #2011 / #1863:
1. "Take the needed evidence" — staging manifests exist but no device/driver TRX/log evidence captured.
2. Issues #1566, #1569, #1836 (and #1568) are CLOSED; docs/manifests still reference them as "Follow-up" / open tracking. Update references to reflect closed status accurately.
3. Capture real local GPU evidence for the 6 training rows where possible on this machine (Intel OpenCL, local checkpoints present for qwen2.5-0.5b-instruct / smollm-135m).

## Grounding (G1)

- Machine has local model dirs: `samples/data/qwen2.5-0.5b-instruct`, `samples/data/smollm-135m`, `distilbert`, `modernbert`, etc. .NET 11.0.101.
- Training-row GPU tests are synthetic/fixture-based except LoRA explicit real-checkpoint smokes (`[Explicit, Category("Gpu")]` for Qwen/SmolLM forward+loss smoke) which require local checkpoints.
- GPU tests require OpenCL device; prior evidence on this machine class shows Intel(R) Graphics / driver 32.0.101.8991 (Windows 10.0.26300). Will capture actual device/driver from run.
- Must ask before running tests (skill/AGENTS). Will run sequentially, not in parallel; capture TRX/log per manifest.

## Proposed changes

1. **Fix stale closed-issue references** — update #1566/#1568/#1569/#1836 mentions in manifests/docs to note closed/resolved where they are listed as follow-up (keep traceable refs).
2. **Capture GPU evidence (human-confirmed)** — run targeted GPU-gated training tests sequentially, capture TRX/log into `release/vCurrent/silk-parity-evidences/<row>/`, then update manifest metadata tables with actual results (date/commit/branch/OS/SDK/GPU/driver/result/artifacts/limits). Commands per manifest.
3. **Update PR** — push commits, update PR body/comment with evidence results.

## Proposed commands (ask before running)

- `dotnet test ... --filter "FullyQualifiedName~SilkDistilBertTrainerTests|FullyQualifiedName~SilkDistilBertTrainerBf16ParityTests|FullyQualifiedName~SilkDistilBertTrainerBf16SmokeTests|FullyQualifiedName~SilkDistilBertTrainerTrueBf16SmokeTests"` (GPU)
- `dotnet test ... --filter "FullyQualifiedName~SilkLayaHeadTrainerTests|FullyQualifiedName~SilkLayaHeadTrainerBf16ParityTests|FullyQualifiedName~SilkLayaHeadTrainerBf16SmokeTests|FullyQualifiedName~SilkLayaHeadTrainerSmokeTests"` (GPU)
- `dotnet test ... --filter "FullyQualifiedName~SilkModernBertHeadTrainerTests"` (GPU)
- `dotnet test ... --filter "FullyQualifiedName~SilkTinyShakespeareTrainerTests"` (GPU)
- `dotnet test ... --filter "FullyQualifiedName~GpuTextConvClassifierTests|FullyQualifiedName~GpuTextLinearClassifierTests|FullyQualifiedName~GpuTokenClassifierTests"` (GPU)
- `dotnet test ... --filter "FullyQualifiedName~SilkLlamaLoRATrainerParityTests|FullyQualifiedName~SilkLoraDecodeFusionParityTests|FullyQualifiedName~SilkGemmGemvLoraTests"` (GPU, includes synthetic; explicit real-checkpoint smokes run only if explicitly selected)
- optionally explicit LoRA real-checkpoint smokes (explicit filter)

## Blast radius

- Docs/manifests under `docs/` and `release/vCurrent/silk-parity-evidences/` only, plus captured TRX/log artifacts under those evidence folders. No runtime code changes.
- PR #2011 updated.

## Verification

- Evidence commands above (sequential, human-confirmed).
- `dotnet format whitespace --verify-no-changes --no-restore` if any C# touched (none expected).
- Docs gate if doc refs change.

## Planned commits

1. `docs: plan training evidence capture follow-up (#1863)`
2. `docs: mark closed follow-up issues in training parity manifests (#1863)`
3. `docs: capture training parity GPU evidence manifests (#1863)` (artifacts + metadata)
4. `docs: remove TODO.md — plan executed`