# Plan: Issue #1836 — Silk LoRA parity/certification boundary closure (Qwen/SmolLM)

## Problem

Issue #1836 (`khurram-uworx/Nivara#1836`, milestone 1.5.8): source review confirms LoRA CPU/Silk surfaces exist, but release-certified real-checkpoint parity remains bounded and the docs contain a wording contradiction.

Evidence from source/docs (confirmed):
- Qwen/SmolLM Silk inference adapter load path exists (`SilkLoraAdapterLoader`, `SilkLoraDecodeOps`, `SilkQwenGpuRunner`/`SilkSmolLMSession`, NivaraChat Qwen/SmolLM modes). `--adapter` is supported; `--merge-adapter --silk` is supported via explicit CPU materialization (merged weights loaded into Silk).
- FineTuning Silk LoRA paths exist (`RunFtLoraSilk`, `RunFtEvalSilk` in `samples/NivaraFineTuning/Program.cs`).
- Synthetic/kernel/loader parity tests exist (CI-safe loader/IO contract tests; GPU-gated synthetic parity tests). Real-checkpoint smokes are explicit/GPU-gated and device-specific (`tests/Nivara.Tests/Gpu/SilkLlamaLoRATrainerParityTests.cs` has `[Explicit, Category("Gpu")]` real-checkpoint smokes).
- Wording contradiction: `docs/SILK-PARITY.md:42` says "merge-on-Silk unsupported" and `docs/SILK-PARITY-EVIDENCE.md` row 125 says "merge-on-Silk unsupported by design must remain explicit", but actual behavior and other rows/docs state `--merge-adapter --silk` is supported via explicit CPU materialization (merged weights loaded into Silk; no runtime adapter buffers in Silk).

## Hard constraint (user)

- **No weights tests and no GPU tests on CI** (GitHub Actions budget). Running weights/GPU tests on a developer machine where weights/GPU are available is fine.
- Preserve existing CI filters (`Category!=Performance&Category!=ReleaseReadiness&Category!=Gpu`). Do not add CI jobs/workflows that run weights or GPU tests.

## Proposed changes

1. **Define supported LoRA parity claim set (bounded, explicit)**
   - Models: Qwen2.5-0.5B-Instruct, SmolLM-135M-Instruct only.
   - Workflows/modes:
     - FineTuning: `--mode ft-lora --silk`, `--mode ft-eval --silk` (OpenCL required; clear failure; no silent CPU fallback).
     - NivaraChat: `--qwen/--smollm --silk --adapter <path>` (canonical `lora_adapter v1`, runtime-unmerged on Silk) and `--merge-adapter --silk` (explicit CPU materialization: load/apply/merge on CPU, then run merged weights on Silk; no runtime adapter buffers in Silk).
     - NivaraInference: adapter/merge-adapter only on documented supported smollm/qwen modes/precision rules (reject ab/synthetic-weights/distill and invalid CPU precision combos as implemented).
   - Precisions/devices: Silk requires OpenCL-capable device. Synthetic parity is GPU-gated (device-specific) but not weight-gated. Real-checkpoint evidence is device/driver/checkpoint-specific and **not** portable release certification.
   - Claim boundary: supported (best-effort / documented limits); release-certified real-checkpoint parity NOT claimed beyond recorded evidence.

2. **Fix merge wording contradiction (no behavior change)**
   - Normalize phrasing: "runtime adapter merge / runtime adapter buffers on Silk are not supported; `--merge-adapter --silk` IS supported via explicit CPU materialization (adapter loaded/applied/merged on CPU, merged weights loaded into Silk) — no runtime adapter buffers in Silk, no silent inference-time CPU fallback."
   - Update `docs/SILK-PARITY.md` (SmolLM row 42; verify LoRA rows 48/58/109/110 remain consistent).
   - Update `docs/SILK-PARITY-EVIDENCE.md` (row 125 gap text; LoRA/SmolLM/Qwen evidence rows/gaps as needed for the claim set and gate locations).
   - Update `docs/LORA.md` only where wording needs alignment (it already mostly matches; ensure merge/claim boundary is unambiguous).
   - Check `docs/SMOLLM.md`, `docs/QWEN.md`, `samples/NivaraChat/README.md` for inconsistent "merge-on-Silk unsupported" phrasing; fix only if present.

3. **Automated gates / evidence boundary (budget-safe)**
   - Keep CI-safe synthetic/contract LoRA tests as the CI gate (no GPU, no weights): `tests/Nivara.Tests/Silk/SilkLoraAdapterLoaderTests.cs`, `tests/Nivara.Tests/NivaraChat/LoraAdapterLoaderTests.cs`, AutoDiff/Peft/GGUF/adapter IO tests, FineTuning adapter/report tests.
   - Keep GPU synthetic LoRA parity tests `[Category("Gpu")]` (dev machine only, excluded from CI). No new CI job.
   - Keep real-checkpoint smokes `[Explicit, Category("Gpu")]` with clear skip when checkpoint/OpenCL missing (dev machine only). No removal of Explicit; no CI workflow.
   - Add no new weights/GPU CI gates. Any future real-checkpoint/weights test must be Explicit+Gpu (or Performance where appropriate) and must not run in default CI.
   - Document gate locations/categories in `docs/SILK-PARITY-EVIDENCE.md`.

4. **Release evidence staging**
   - Do not fabricate real-checkpoint evidence. If not captured in this session, state "not captured / device-specific smoke only" and keep evidence expectations documented.
   - Stage any captured evidence under `release/vCurrent/lora-silk-parity/` (mutable staging).

## Blast radius

- Docs only (primary): `docs/SILK-PARITY.md`, `docs/SILK-PARITY-EVIDENCE.md`, `docs/LORA.md`; maybe `docs/SMOLLM.md`, `docs/QWEN.md`, `samples/NivaraChat/README.md` only if contradictory phrasing found.
- Tests: no test behavior changes expected; only documentation/comments/attributes if needed to make the "weights/GPU not on CI" boundary explicit. Must not move any weights/GPU test into CI-filtered path.
- CI/workflows: no changes expected (`.github/workflows/ci.yml` already excludes Gpu/Performance/ReleaseReadiness). No new workflows.
- Code: no runtime code changes expected (behavior already matches desired wording; this is boundary/wording/evidence closure).
- Downstream risk: low (docs/evidence clarification). Risk is over-claiming certification or accidentally adding CI-costly tests.

## Verification steps (ask before running tests; no weights/GPU tests on CI)

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- CI-safe targeted LoRA contract tests (no GPU, no weights): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkLoraAdapterLoaderTests|FullyQualifiedName~LoraAdapterLoaderTests|FullyQualifiedName~PeftLoraAdapterIOTests|FullyQualifiedName~PeftLoraAdapterInteropTests|FullyQualifiedName~GgufLoraAdapterIOTests|FullyQualifiedName~LoraAdapterIOAutoLoadTests|FullyQualifiedName~LoRALinearTests|FullyQualifiedName~LoraSftRunReportTests|FullyQualifiedName~WorklogLoraSftTrainerTests"`
- Docs gates (changed docs): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`
- Dev-machine only (NOT CI, only when GPU+weights present): explicit real-checkpoint smokes by name; GPU synthetic LoRA parity by `Category=Gpu&FullyQualifiedName~SilkLlamaLoRATrainerParityTests`.

## Planned commits

1. `docs: plan #1836 LoRA parity boundary closure in TODO.md`
2. `docs: clarify LoRA Silk parity claim boundary and merge wording` (SILK-PARITY.md, SILK-PARITY-EVIDENCE.md, LORA.md, any small doc touchups)
3. `docs: remove TODO.md — plan executed` (only after G2 review clears)

## GitHub issues log

- [ ] #1836 — Silk parity: causal LM LoRA real-checkpoint evidence and certification boundary closure (this plan)

Reminder: as each task executes, if you find deferred work or a concern outside this plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record its number here. Do not rely on memory or wait until the end of the plan.
