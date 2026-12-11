# TODO: Issue #1770 — measure Silk LoRA decode overhead (Qwen/SmolLM)

## Problem

GitHub issue #1770 (khurram-uworx/Nivara, open, milestone Nice-to-Haves): "Perf: measure/reduce Silk LoRA runtime overhead for Qwen/SmolLM decode".

- Silk LoRA inference for Qwen/SmolLM applies LoRA at runtime via A/B buffers (`LoadAdapterBundle` uploads A/B; decode/prefill use LoRA-aware GEMM paths).
- #1766 (closed) implemented `--merge-adapter --silk` via CPU materialization (load+apply+merge on CPU, then run merged weights on Silk; no runtime adapter buffers loaded). The issue text's "NivaraChat intentionally rejects --merge-adapter --silk" premise is stale.
- Observation (issue): Intel iGPU, Qwen2.5-0.5B-Instruct + Ionio ecommerce LoRA (rank 32, 7 targets, 24 layers, greedy), PEFT showcase produced ~2.3 tok/s for a short extraction; correctness OK.
- User direction: both modes already exist; take measurements, add detail, and close out. Expose knobs honestly in NivaraChat README (established approach).

## Grounding / evidence (G1)

- Code-memory MCP located runtime path: `SilkQwenGpuRunner.LoadAdapterBundle` / `ForwardCachedArgmax` / `TryRmsNormGemvQkvRope` / `MlpBlock` / `DecodeOproj`; shared `SilkLoraDecodeOps` (`GemmWithLora`, `RmsNormGemvWithLora`, `MlpBlock`, `DecodeOproj`). SmolLM mirrors structure.
- LoRA-active decode loses fused no-LoRA QKV/MLP paths (extra dispatches) though decode-row fused `GemmGemvLora*` exists for rank <= `SilkKernels.MaxLoraRank`.
- No .NET/BCL API uncertainty; this is measurement + docs, not a new tensor/kernel API.
- Blast radius: docs-only (`samples/NivaraChat/README.md`, this plan) plus benchmark evidence under `release/vCurrent/` (mutable staging, excluded from doc-reference/citation scan by AGENTS). No src/test code changes expected. No public API changes.

## Proposed changes

1. Run human-blessed benchmarks (agent may run per user instruction) on the named ecommerce-extract showcase, same device/prompt/config:
   - baseline Silk no-adapter
   - runtime LoRA `--adapter` (unmerged)
   - merged `--merge-adapter` (CPU-materialized, then Silk)
   Capture output to `release/vCurrent/issue-1770/` (stdout logs). Record machine/GPU/model/adapter/rank/targets/quantization/tok-s/timings.
2. Add an honest perf note to `samples/NivaraChat/README.md` in the PEFT showcase / LoRA notes: measured numbers, config, what the knobs mean (runtime LoRA vs CPU-materialized merge), caveat that results are device/model/config-specific. No overclaim.
3. If measurements warrant, add a one-line cross-reference in `docs/LORA.md` (only if it fits existing style; avoid churn).
4. Review branch as a whole + against this plan (G2). Revise `DocsCoveragePins` only if required (no new docs/citations expected).

## Verification

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` (before push)
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` if docs changed (snippets/pins) — ask-before-tests rule satisfied by explicit user blessing.
- Benchmark commands (human-blessed):
  - `dotnet run -c Release --project samples/NivaraChat -- --qwen ecommerce-extract --silk --model-dir samples/data/qwen2.5-0.5b-instruct --text "men's Nike running shoes in red under $100"` (no adapter baseline)
  - `dotnet run -c Release --project samples/NivaraChat -- --qwen ecommerce-extract --silk --model-dir samples/data/qwen2.5-0.5b-instruct --adapter samples/data/hf-adapters/ionio-ecommerce-extraction-lora --text "men's Nike running shoes in red under $100"` (runtime LoRA)
  - `dotnet run -c Release --project samples/NivaraChat -- --qwen ecommerce-extract --silk --model-dir samples/data/qwen2.5-0.5b-instruct --merge-adapter samples/data/hf-adapters/ionio-ecommerce-extraction-lora --text "men's Nike running shoes in red under $100"` (merged)

## Planned commits

1. `docs: plan issue #1770 Silk LoRA perf measurement in TODO.md`
2. `docs: record Silk LoRA decode perf measurements for issue #1770` (README note + release/vCurrent evidence)
3. (only if needed) test/pin fixes
4. `docs: remove TODO.md — plan executed`

## GitHub issues log

- [ ] #1770 — measure/reduce Silk LoRA runtime overhead for Qwen/SmolLM decode (this task; close out with measurements/docs per user direction)
