# TODO — #1814 Qwen Q4_K_M: CPU end-to-end GGUF load and inference path

## Problem / goal

Issue #1814: load a Qwen2.5 Q4_K_M GGUF and run correct inference on CPU through the existing Qwen/Llama path. Correctness before Silk perf (#1816). Plan: `docs/plan/QWEN-Q4KM.md` (D2: explicit `--gguf <path>`, reuse HF tokenizer/config dir; D5: no silent fallback).

## Planned changes

1. **Plan + grounding (G1)**
   - Code-memory: confirmed dispatch/load symbols (`Program.cs` qwen dispatch + model.safetensors gate; `Qwen.cs` Run* methods use `LlamaLoader.LoadModel(tensors, modelDir)`; `LlamaLoader.LoadConfigAndTokenizer`; `GgufQwenModelReader.Load` returns mapped F32 tensors + GGUF config).
   - Microsoft-learn grounding: not applicable for new .NET API usage (no new BCL/Tensor API; composition of existing repo APIs). GGUF/container behavior grounded by Task 1-3 artifacts/tests.
   - Blast radius: `samples/NivaraInference/Program.cs` (arg parse/guards/dispatch), `samples/NivaraInference/Qwen.cs` (GGUF load helper + GGUF run entry points), `src/Nivara.Extensions/Nivara.Extensions.csproj` (InternalsVisibleTo for NivaraInference so sample can use internal GGUF reader), docs `docs/QWEN.md` (usage note), tests (CLI arg guards + synthetic-GGUF smoke). No public API changes.
   - Decision (resolved by plan/D2): `--gguf <path>` is explicit; tokenizer/config dir is reused from default qwen HF model dir (`samples/data/qwen2.5-0.5b-instruct`) per D2. Model structure/config comes from GGUF metadata (matches weights); tokenizer comes from HF dir.
   - Decision (scope): CPU end-to-end required. `--gguf` + `--silk` is rejected clearly for now ("GGUF+Silk not implemented yet; see #1816") to avoid silent/partial behavior. `--gguf` + `--synthetic-weights` rejected. `--gguf` only for qwen.

2. **Enable sample access to internal GGUF reader**
   - Add `InternalsVisibleTo` for `NivaraInference` in `src/Nivara.Extensions/Nivara.Extensions.csproj` (no PublicAPI/package validation surface change).

3. **Program.cs: `--gguf` parsing + guards + safetensors bypass**
   - Parse `--gguf <path>` option.
   - Reject: non-qwen, missing file, synthetic-weights, (if selected) distill mode unless wired, Silk mode (clear "not implemented yet; #1816"). No silent fallback.
   - When `--gguf` is set, bypass `model.safetensors` existence/read; keep modelDir for tokenizer/config dir reuse.
   - Wire qwen CPU dispatch to GGUF run methods (f32/native/bf16 as supported; fp16 remains rejected as today).

4. **Qwen.cs: GGUF load helper + CPU run paths**
   - Add helper to load GGUF: read tokenizer from HF modelDir (`LoadConfigAndTokenizer`), read mapped F32 tensors + GGUF config via `GgufQwenModelReader.Load`, convert GGUF config -> `LlamaConfig`.
   - Add CPU run entry points for GGUF (plain/tools/benchmark/plain-benchmark) mirroring existing behavior; build model with `LlamaLoader.Load<TModel,TWeight>(config, tensors, requiresGrad:false)`.
   - Dtype: F32 tensors used directly for f32; narrowed to BF16 for native/bf16 path.
   - Keep existing safetensors paths unchanged.

5. **Docs**
   - `docs/QWEN.md`: add explicit `--gguf` CPU usage note (tokenizer/config dir reused; no silent fallback; Silk GGUF tracked by #1816).

6. **Tests / guards**
   - CLI arg guard tests for `--gguf` (non-qwen, missing file, synthetic conflict, silk-not-yet clear error) — names its own guard.
   - Synthetic GGUF smoke test: tiny GGUF fixture -> `GgufQwenModelReader.Load` -> convert config -> `LlamaLoader.Load<float,float>` + minimal forward/generate smoke (no real checkpoint).
   - Real-checkpoint smoke test: skipped with explicit reason when locked Ollama GGUF artifact absent.
   - Run targeted tests (ask before running).

7. **G2 review + cleanup**
   - Review branch as a whole and against this TODO.
   - Confirm no DocsCoveragePins update required (docs changed? QWEN.md is existing; no new doc file/count changes expected; confirm).
   - Remove TODO after G2 clears.

## Blast radius

- `samples/NivaraInference/Program.cs` — arg parse/guards/dispatch (qwen only; existing safetensors path must remain unchanged).
- `samples/NivaraInference/Qwen.cs` — new GGUF load/run helpers; existing methods untouched.
- `src/Nivara.Extensions/Nivara.Extensions.csproj` — InternalsVisibleTo addition only.
- `docs/QWEN.md` — usage note.
- `tests/Nivara.Tests/AutoDiff/InferenceCliArgumentTests.cs` (or new focused test file) — CLI guard coverage.
- New/updated tests for GGUF smoke (no real model required).
- No src/Nivara core changes. No public API changes.

## Verification

- `dotnet build Nivara.slnx -c Release` (targeted build acceptable during iteration).
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` before push.
- Targeted tests (ask before running): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Gguf|FullyQualifiedName~InferenceCliArgumentTests"`

## Planned commits

1. `docs: plan #1814 GGUF CPU inference path`
2. `chore: expose GGUF reader internals to NivaraInference sample`
3. `feat: add qwen --gguf CPU load and inference path`
4. `docs: document qwen --gguf CPU usage`
5. `test: cover qwen --gguf guards and GGUF smoke load`
6. `docs: remove TODO.md — plan executed`

## GitHub issues log

- [ ] #1814 — Qwen Q4_K_M: CPU end-to-end GGUF load and inference path (this task)
- [ ] #1816 — Silk GGUF/native Q4_K path (next; GGUF+Silk rejected clearly for now)

Reminder: as each task executes, if deferred work or a concern is found outside this plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record its number here.
