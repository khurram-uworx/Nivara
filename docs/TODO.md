# Plan: Issue #1698 — MiniLM Silk encoder pooling/fusion (embedding perf)

## Problem

Issue #1698 (`perf(silk): MiniLM encoder fusion/pooling opportunities (inference + training)`) asks for perf opportunities in the MiniLM BERT-family Silk/OpenCL path for the embedding use case (batch=1, seq<=128). The real consumer is `samples/Nivara.Samples/MiniLMEmbedder` (MEAI `IEmbeddingGenerator`) used by NivaraVdm/NivaraChat.

Current hot path (`SilkBertEncoderRunner.Forward` + `MiniLMEmbedder`):
- Encoder runs 44 kernel dispatches (1 embed_sum + 1 embed layer_norm_residual + 6 layers * 7 kernels) + optional head. Dispatches are non-blocking on an in-order OpenCL queue; sync is the blocking final download (`SilkRuntime.Run` enqueues; `Download` blocks).
- `Forward` always downloads the full hidden state (`batch * seqLen * hiddenDim`, e.g. 1*128*384 = 49152 floats) even when the caller only needs a pooled embedding.
- `MiniLMEmbedder` (Silk path) then copies CLS row 0 on CPU and L2-normalizes on CPU, discarding the rest of the downloaded hidden state.
- NivaraVdm currently loads both CPU and Silk embedders and runs the demo for both; the user asked for VDM to always use Silk and to use the new improvement.

Baseline (captured before code changes, this branch, release/vCurrent/minilm-benchmark-before.log):
- `dotnet run --project samples/NivaraInference -c Release -- minilm --silk benchmark`
- Device: Intel iGPU (runner.DeviceDescription string was not interpolated in output; same machine as existing vCurrent silk evidence)
- Build 544 ms, 22,713,128 params, 86.6 MB F32, input 25 words / 128 tokens
- 10 passes avg 13.0 ms (min 12 ms, max 14 ms), last-pass L2 norm 1.000000

## Grounding / constraints (G1)

- Code-memory MCP navigation: `SilkBertEncoderRunner.Forward` (src/Nivara.Extensions/Silk/SilkBertEncoderRunner.cs:144-220) calls LaunchEmbedSum/LaunchLayerNormResidual/LaunchGemm/LaunchAttention/LaunchGather; only `SilkBertEncoderRunner` implements `IBertEncoderRunner` (src/Nivara.Extensions/AI/GpuSeam.cs:14-38). Downstream refs include MiniLMEmbedder, NivaraInference, NivaraFineTuning, SilkDistilBertTrainer, SilkBertNarrowParityTests, SilkBertRealCheckpointParityTests.
- CLS gather kernel already exists (`gather_rows`, `SilkLauncher.Gather` / `SilkBertEncoderRunner.LaunchGather`) and is already used for the classification-head CLS path. No new OpenCL kernel is required for CLS pooling.
- `layer_norm_residual` is one work-item per row with full-row mean/var reduction (SilkKernels.cs:465-505); row4 GEMM is a 16x16 tile producing 4 cols/thread and does not own a full row. Therefore issue opportunity #2 ("fuse bias+residual+LayerNorm into preceding projection GEMM epilogue") is **not** a drop-in row4 epilogue; it needs a different row-owned kernel shape. This plan does **not** implement #2/#3/#4 as risky kernel fusions in this pass; it implements the high-value, low-risk #1 (device-side CLS pooling + reduced download) and records #2/#3/#4 as follow-ups.
- The embedder currently uses CLS (position 0) + L2 norm, not masked mean. CLS pooling matches current semantics.
- Perf claims require Release builds and same-device measurement (AGENTS.md / SILK perf protocol). Benchmark commands are human-runnable; I will also capture outputs to `release/vCurrent/` as requested.

## Proposed changes

1. **VDM stopwatch + Silk-only (baseline-friendly, requested)**
   - `samples/NivaraVdm/Program.cs`: add `Stopwatch` timing around embed/store build, head training, and query embedding/decision; print timings. Make VDM always use Silk MiniLM embedder when weights exist (no CPU embedder, no hash fallback when Silk is available? user said "always use Silk..." — fail clearly if MiniLM weights/Silk unavailable, rather than silently using hash). Keep demo semantics the same otherwise.
   - This gives a measurable "overall improvement" baseline/after for VDM.

2. **SilkBertEncoderRunner pooled CLS forward (no new kernel)**
   - Factor encoder execution into a private core that runs embed+layers and leaves final hidden in `x` (reuse existing Forward logic; no behavior change).
   - Add `public float[] ForwardClsPooled(int[] tokenIds, float[] attentionMask, int batch, int seqLen)` (concrete method; no interface change) that:
     - runs core encoder
     - uploads CLS row ids (row `b*seqLen`) into existing `clsIdsBuf`
     - launches existing `gather_rows` into existing `clsOut` buffer (`batch * hiddenDim`)
     - downloads only `batch * hiddenDim` floats and returns them
   - Keep existing `Forward` unchanged (returns full hidden + logits) for parity/tests/head paths.
   - Also add a `ForwardPooled`/`ForwardClsPooled` variant name that is clear; consider returning `ReadOnlyMemory<float>`? no, keep simple `float[]` consistent with existing API.

3. **MiniLMEmbedder uses pooled CLS forward**
   - `samples/Nivara.Samples/MiniLMEmbedder.cs` Silk path: use `runner.ForwardClsPooled(...)` instead of `runner.Forward(...)` + CPU `Array.Copy` of CLS rows.
   - Keep CPU L2 normalization (384 floats trivial) to preserve exact output shape/meaning.
   - Single and batch paths both benefit.

4. **NivaraInference MiniLM Silk benchmark output fix (small)**
   - Fix the literal `runner.DeviceDescription` string interpolation in `BenchmarkMiniLm<TWeight>` so benchmark captures show device. (observed in baseline log)

5. **Docs/benchmarks**
   - Save before/after benchmark logs in `release/vCurrent/` (mutable staging). 
   - Update docs if needed (SILK.md / samples READMEs) only where claims would otherwise be stale.

## Blast radius

- `src/Nivara.Extensions/Silk/SilkBertEncoderRunner.cs` — new pooled method + internal refactor; existing `Forward` behavior must remain identical. Risk: regression in forward path. Mitigated by existing SilkBert narrow/real-checkpoint parity tests.
- `src/Nivara.Extensions/AI/GpuSeam.cs` (`IBertEncoderRunner`) — no change planned.
- `samples/Nivara.Samples/MiniLMEmbedder.cs` — Silk embed path changes to use pooled forward; CPU path unchanged. Risk: embedding values differ. Mitigated by parity/semantic smoke and L2 norm check.
- `samples/NivaraVdm/Program.cs` — behavior change (Silk-only) per user request; adds timing output.
- `samples/NivaraInference/Program.cs` — tiny benchmark print fix.
- Tests: existing `SilkBertNarrowParityTests`, `SilkBertRealCheckpointParityTests`, `InferenceCliArgumentTests` (CLI surface unchanged) may be affected only if API/build changes; add focused test for pooled CLS parity vs full Forward CLS slice.

## Verification steps

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` (before PR/push).
- Targeted build: `dotnet build Nivara.slnx -c Release`.
- Targeted tests (ask before running): Silk BERT tests / new pooled parity test; `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkBert"`.
- Re-run MiniLM benchmark after changes: `dotnet run --project samples/NivaraInference -c Release -- minilm --silk benchmark` -> save to `release/vCurrent/minilm-benchmark-after.log`.
- Run NivaraVdm before/after timing capture (with stopwatch added) -> save to `release/vCurrent/nivaravdm-before.log` / `after.log` as appropriate.
- Review DocsCoveragePins / docs gates if any docs change; run `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` if docs change.

## Planned commits

1. `docs: plan issue #1698 MiniLM Silk pooling in TODO.md`
2. `perf(samples): add VDM stopwatch baseline and use Silk-only MiniLM`
3. `perf(silk): add CLS-pooled BERT forward to avoid full hidden download`
4. `perf(samples): use pooled Silk CLS forward in MiniLM embedder`
5. `test(silk): cover CLS-pooled forward parity` (or folded into 3/4 as appropriate)
6. `docs: capture minilm/vdm benchmark snapshots` (vCurrent artifacts) / `docs: remove TODO.md — plan executed` (final)

(Commit list may adjust if a review finds an issue; one logical change per commit.)

## GitHub issues log

- [ ] (none yet) — create immediately if deferred follow-ups found (e.g. masked-mean pooling kernel, opportunity #2 row-owned GEMM+LN fusion, dispatch arg prebinding, reg-tiled GEMM selection evidence, MiniLM training-path naming/coverage).

## Deferred follow-ups (do not implement blindly)

- #1698 opportunity #2: fused bias+residual+LayerNorm GEMM epilogue requires row-owned kernel shape (LN reduction) — design needed.
- #1698 opportunity #3: encoder MLP fusion (fc1/gelu/fc2) — shape-specialized, higher complexity.
- #1698 opportunity #4: pre-bind invariant kernel args / recorded forward path.
- #1698 opportunity #5: reg-tiled GEMM selection evidence on target device.
- #1698 opportunity #6: batching amortization beyond existing MaxBatch=8.
- Masked mean pooling device kernel (if needed by MEVD/RAG consumers; current embedder uses CLS).
- NivaraInference benchmark output has a pre-existing `runner.DeviceDescription` literal-string bug (fix planned as small item).
