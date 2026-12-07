# Plan: EmbeddingGemma2 real-checkpoint parity/perf evidence artifact (#1703)

## Problem

Issue #1703 (milestone 1.5.7): EmbeddingGemma2 (#1696) has CPU+Silk hybrid implementation and a synthetic CPU↔Silk parity test, but no real-checkpoint evidence artifact/gate. The issue asks for:
- pinned model revision/hash in evidence/profile
- recorded CPU-vs-Silk parity output on a real `google/embeddinggemma-2` checkpoint
- recorded perf artifact (Torch vs Nivara CPU vs Nivara Silk) with machine/device metadata

Notes from issue: local smoke (2026-06-12, Intel(R) Graphics, 4 short sentences/3 iters) CPU ~6291 ms/sentence, Silk hybrid ~1129 ms/sentence, Torch float32 CPU ~46 ms/sentence; cosine matrix identical to 4dp. Keep correctness gates separate from perf claims.

## Grounding (G1)

- Code-memory symbols/relationships inspected:
  - `Nivara.AI.EmbeddingGemma2CpuSession` (`src/Nivara.Extensions/AI/EmbeddingGemma2CpuSession.cs`, Open/Embed/EmbedBatch) loads config/model/tokenizer; profile = `SearchDocument(maxSeqLen, backend:"CPU")` (revision default unknown).
  - `Nivara.AI.EmbeddingGemma2CpuTextEncoder.ForwardPooled` (`src/Nivara.Extensions/AI/EmbeddingGemma2CpuTextEncoder.cs:55-128`) is the CPU reference forward; called by CPU session and synthetic parity test.
  - `Nivara.Silk.SilkEmbeddingGemma2Session.Open/Embed` (`src/Nivara.Extensions/Silk/SilkEmbeddingGemma2Session.cs`) wires `SilkRuntime` + `SilkEmbeddingGemma2TextRunner`; profile backend includes device name, revision default unknown.
  - `Nivara.AI.EmbeddingGemma2EmbeddingProfile` (`src/Nivara.Extensions/AI/EmbeddingGemma2EmbeddingProfile.cs`) already has `ModelId`, `Revision` (default "unknown"), `Tag`, prompt/pooling/dim/maxseq fields.
  - `Nivara.AI.EmbeddingGemma2Tokenizer.LoadFromDirectory/EncodePadded` (`src/Nivara.Extensions/AI/EmbeddingGemma2Tokenizer.cs`).
  - Existing synthetic gate: `tests/Nivara.Tests/Gpu/SilkEmbeddingGemma2ParityTests.cs` (`[Category("Gpu")]`, ignores when no OpenCL).
  - Real-checkpoint gate pattern followed: `tests/Nivara.Tests/Gpu/SilkBertRealCheckpointParityTests.cs`, `tests/Nivara.Tests/Gpu/SilkModernBertRealCheckpointParityTests.cs` (GPU-gated, `Assert.Ignore` when missing OpenCL/checkpoint, scaled residual bound, deterministic fixed inputs).
  - CLI/sample: `samples/NivaraInference/Program.cs` (`RunEmbeddingGemma2`, EmbeddingGemma2 benchmark), `samples/Nivara.Samples/EmbeddingGemma2Embedder.cs`.
  - Perf/reference scripts exist: `samples/NivaraInference/Python/embeddinggemma2_compare.py`, `embeddinggemma2_benchmark.py`. `release/run-benchmarks.cmd` already has CPU-only `embeddinggemma2` leg.
  - Docs: `docs/SILK-PARITY.md` has EmbeddingGemma2 row + "Known gap (active)" (#1696) but no SILK-PARITY-EVIDENCE row; `docs/SILK.md` lists it as best-effort hybrid.
- Microsoft-learn grounding: not applicable for model-weight parity; BCL/API usage is standard (.NET file/crypto/JSON) and already consistent with existing tests. No new unstable .NET Tensor/BFloat16 API usage.
- Blast radius:
  - New test file only (GPU category, ignored without checkpoint/OpenCL): `tests/Nivara.Tests/Gpu/SilkEmbeddingGemma2RealCheckpointParityTests.cs`.
  - Small profile/session wiring change (optional revision pin propagation) in `src/Nivara.Extensions/AI/EmbeddingGemma2EmbeddingProfile.cs` / `EmbeddingGemma2CpuSession.cs` / `src/Nivara.Extensions/Silk/SilkEmbeddingGemma2Session.cs` / `samples/Nivara.Samples/EmbeddingGemma2Embedder.cs` (additive, backward-compatible).
  - Docs updates: `docs/SILK-PARITY-EVIDENCE.md`, `docs/SILK-PARITY.md`, `docs/SILK.md` (and only if needed `docs/EMBEDDINGS.md`).
  - Release staging artifacts under `release/vCurrent/` (human-run capture metadata/template; no fake numbers).
  - No core kernel/runtime behavior change; no public API break expected.

## Decisions / red flags (G1)

- **Pinned revision/hash:** local checkpoint may not carry HF revision metadata. Plan: treat "pinned revision/hash" as evidence/profile data captured by the gate/artifact. Add additive `revision` parameter/defaulting path so sessions/profile can carry a pinned revision; the real-checkpoint gate computes and reports SHA256 of `model.safetensors` (hash pin) and records a pinned revision constant/sidecar when available (fallback to "unknown" only if absent, but evidence artifact must record actual pinned value used). The evidence markdown records model id + HF revision (or "local snapshot") + SHA256 hash. This keeps the gate honest without guessing a revision.
- **Perf artifacts are human-run by default (AGENTS.md)**, but user explicitly asked to test/verify and run needed steps. I will not run long benchmark loops myself unless explicitly confirmed; I will prepare exact commands and capture outputs when run.
- **Weights download:** `samples/data/embeddinggemma2` is absent. Use `hf` CLI to download `google/embeddinggemma-2` into `samples/data/embeddinggemma2` if required (needed HF env var is already set, per user). Prefer `hf download google/embeddinggemma-2 --local-dir samples/data/embeddinggemma2` (or equivalent supported by installed hf CLI).
- **No local embeddinggemma2 checkpoint in repo:** real-checkpoint test must `Assert.Ignore` cleanly (same as BERT/ModernBERT).

## Proposed changes

1. **Profile/session revision pinning (additive)**
   - Add optional `revision` argument to `EmbeddingGemma2CpuSession.Open(...)` and `SilkEmbeddingGemma2Session.Open(...)` (default `null`/`"unknown"`), pass through to `EmbeddingGemma2EmbeddingProfile.SearchDocument(...)`.
   - Allow `EmbeddingGemma2Embedder.CreateCpu/CreateSilk` to pass revision through (optional parameter) so evidence/profile consumers can pin it.
   - Keep existing behavior/defaults unchanged.

2. **Real-checkpoint CPU↔Silk parity gate (correctness)**
   - New `tests/Nivara.Tests/Gpu/SilkEmbeddingGemma2RealCheckpointParityTests.cs`.
   - Constants: model id `google/embeddinggemma-2`, expected embedding dim 768, max scaled residual bound (documented), fixed 4 short sentences + prompt/profile used by sample/issue.
   - Preconditions: `RequireOpenCl()`; require `samples/data/embeddinggemma2/{config.json,model.safetensors,tokenizer.model}`; ignore if missing.
   - Load CPU session/encoder+tokenizer and Silk session with same pinned profile/revision/maxSeqLen; compute pooled embeddings for fixed inputs.
   - Assertions: same length (768), all finite, L2 norm ~1, cosine similarity matrix CPU↔Silk per input >= threshold / scaled residual <= bound (documented), record/print max residual and SHA256(model.safetensors) for evidence.
   - No perf assertions (correctness gate only).

3. **Evidence artifact / docs**
   - Add `release/vCurrent/embeddinggemma2-inference.md` with capture template: model id, pinned revision/hash, commands, machine/device/driver/SDK/commit/date, CPU-vs-Silk parity output placeholder, Torch-vs-Nivara perf table placeholder, and the exact human-run commands.
   - Update `docs/SILK-PARITY-EVIDENCE.md` with EmbeddingGemma2 row (real-checkpoint gate + synthetic gate + human-run perf checklist; claim boundary).
   - Update `docs/SILK-PARITY.md` EmbeddingGemma2 known-gap/status text to reference #1703 evidence/gate (no overclaim).
   - Update `docs/SILK.md` EmbeddingGemma2 bullet to mention real-checkpoint gate/evidence path (best-effort).

4. **Perf capture commands (human-run)**
   - Document exact commands in evidence md:
     - Torch: `python samples/NivaraInference/Python/embeddinggemma2_benchmark.py --model-dir samples/data/embeddinggemma2 --warmup 1 --iterations 3`
     - Nivara CPU: `dotnet run --project samples/NivaraInference -c Release -- embeddinggemma2 --embeddinggemma2 samples/data/embeddinggemma2 benchmark`
     - Nivara Silk: `dotnet run --project samples/NivaraInference -c Release -- embeddinggemma2 --embeddinggemma2 samples/data/embeddinggemma2 --silk benchmark`
     - Parity compare: `python samples/NivaraInference/Python/embeddinggemma2_compare.py --model-dir samples/data/embeddinggemma2` plus CPU/Silk run output.

## Verification steps

- `dotnet build Nivara.slnx -c Release` (after code changes).
- Targeted tests (user gave explicit go-ahead to test): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkEmbeddingGemma2ParityTests|FullyQualifiedName~SilkEmbeddingGemma2RealCheckpointParityTests"`
- Docs gate when docs change: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` before committing/pushing.
- Manual/human-run perf capture recorded in `release/vCurrent/embeddinggemma2-inference.md` (agent does not run benchmark loops unless separately confirmed).

## Planned commits

1. `docs: plan EmbeddingGemma2 real-checkpoint evidence gate (#1703)` (this file)
2. `feat: allow pinning EmbeddingGemma2 revision in profile/session`
3. `test: add EmbeddingGemma2 real-checkpoint CPU vs Silk parity gate`
4. `docs: record EmbeddingGemma2 evidence map and capture checklist`
5. (if needed) docs/pin fixes found by review
6. `docs: remove TODO.md — plan executed` (only after G2 clears)

## GitHub issues log

- [ ] #1703 — EmbeddingGemma2 real-checkpoint parity/perf evidence artifact (this plan)
