# TODO: Issue #1780 — NivaraInference adapter/merge-adapter CLI parity

## Problem

GitHub issue #1780 (`khurram-uworx/Nivara`, open, milestone Nice-to-Haves): `samples/NivaraInference/Program.cs` has no LoRA adapter flags, while NivaraChat supports `--adapter` / `--merge-adapter` for Qwen/SmolLM (canonical `.nva`, PEFT dir, GGUF via `LoraAdapterIO.LoadAuto`; runtime Silk load or explicit CPU-materialized merge for `--merge-adapter --silk`; no silent fallback).

Goal: add adapter/merge-adapter parity to NivaraInference for the same supported Llama-family/PEFT/canonical scope as NivaraChat, with matching guardrails, and update docs/tests.

## Grounding (G1)

- Grounded in existing implementation (code-memory + source): `samples/NivaraChat/Qwen/QwenMode.cs` and `samples/NivaraChat/SmolLM/SmollmMode.cs` (parse/help/apply/merge/Silk materialization/runtime LoadAdapterBundle, "both set => merged wins" warning), `Nivara.AI.LoraAdapterIO.LoadAuto` / `AttachLora` / `LoraCpuApplier.Apply` / `MergeAllAdapters()` (`src/Nivara.Extensions/AI/*`), `SilkQwenSession.LoadAdapterBundle` / `SilkSmolLMSession.LoadAdapterBundle` (`src/Nivara.Extensions/Silk/*`).
- Grounded in docs: `docs/LORA.md` currently states NivaraInference does NOT expose adapter flags (must be updated); `samples/NivaraChat/README.md` philosophy/knob rules; `samples/NivaraInference/README.md` matrix is authoritative (generated from `SupportMatrix`).
- No new .NET Tensor/Vector/BFloat16 APIs introduced; change is CLI wiring + sample-local adapter application mirroring existing NivaraChat pattern.
- Blast radius (see below) is limited to NivaraInference sample + Nivara.Samples QwenToolLoop signature (optional param, backward compatible) + docs/tests.

## Decisions (explicit, no silent fallback)

- **Models supported:** `smollm`, `qwen` only (Llama-family). Any other model => reject before load.
- **Modes supported:**
  - `smollm`: default, `benchmark`, `generate`, `profile` (CPU and Silk). Reject `ab` (microbench, no adapted generation path) and `--synthetic-weights` runs (no checkpoint-backed base model to adapt) with clear errors.
  - `qwen`: default/tools, `benchmark`, `profile`, `--plain` prompt path. Reject `distill` + adapter/merge-adapter (distill trains an F32 student from a base teacher; adapting teacher is out of scope/ambiguous) with a clear error. Reject `--synthetic-weights` + adapter.
- **Both flags set:** warn and use `--merge-adapter` (merged wins) to match NivaraChat parity.
- **Compute constraint:** adapter apply/merge requires float compute model (`TModel == float`), matching NivaraChat; reject unsupported precision/compute combos clearly (no silent widen/fallback). For Silk `--merge-adapter`, CPU materialization uses float/BF16 load then merges (same as NivaraChat).
- **Artifact inputs:** canonical `.nva`, PEFT dir, GGUF via `LoraAdapterIO.LoadAuto`; unsupported config fails loudly from loader/validator.

## Blast radius

- `samples/NivaraInference/NivaraInference.csproj` — add `Nivara.Extensions` ProjectReference (needed for LoraAdapterIO/Attach/Apply/Silk bundle APIs).
- `samples/NivaraInference/Program.cs` — arg parsing/validation/help text; plumb adapter/merge paths into smollm/qwen dispatch; smollm CPU/Silk adapter apply/merge/materialization.
- `samples/NivaraInference/Qwen.cs` — qwen CPU/Silk adapter apply/merge/materialization for supported modes; extend signatures with optional adapter params.
- `samples/Nivara.Samples/Inference/QwenToolLoop.cs` — add optional `adapterPath` (runtime Silk load) param; backward-compatible default; enables Silk tools path adapter without duplicating loop.
- `samples/NivaraInference/SupportMatrix.cs` / README matrix — add authoritative adapter-knob surface section (orthogonal to precision matrix).
- `samples/NivaraInference/README.md` — options/validation/examples/matrix refresh.
- `docs/LORA.md` — update NivaraInference out-of-scope statements to supported scope/guardrails.
- `tests/Nivara.Tests/Inference/InferenceCliArgumentTests.cs` — new reject/accept-validation cases.
- No core library behavior changes; no `src/Nivara` / `src/Nivara.Extensions` runtime changes.

## Planned commits

1. `docs: plan NivaraInference adapter CLI parity in TODO.md` (this file)
2. `feat(inference): add adapter and merge-adapter CLI flags for smollm/qwen`
3. `docs: document NivaraInference adapter CLI parity` (README + LORA.md + matrix)
4. `test(inference): cover adapter CLI validation`
5. `docs: remove TODO.md — plan executed` (only after G2 reviews clear)

## Verification

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` before committing.
- Targeted tests (ask before running): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~InferenceCliArgumentTests"`.
- Build sample: `dotnet build samples/NivaraInference/NivaraInference.csproj -c Release`.
- Docs gate when docs change: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`.
- Manual smoke (human/CI follow-up): real checkpoint + OpenCL for `--adapter` / `--merge-adapter --silk` on smollm and qwen.

## GitHub issues log

- [ ] (none yet)
