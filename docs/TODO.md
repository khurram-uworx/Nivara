# #1858 — EmbeddingGemma2: remove CPU-side hybrid path and deliver full Silk execution parity

## GitHub issues log

- [ ] #1858 — EmbeddingGemma2: remove CPU-side hybrid path and deliver full Silk execution parity (this plan)

## Problem

Issue #1858 (`khurram-uworx/Nivara`, OPEN): EmbeddingGemma2 Silk forward is an intentional permanent hybrid. Device-side today: GEMM, RMSNorm, RoPE apply, bidirectional GQA, GELU-tanh, per-head RMSNorm, PLE slice/norm, multiply/scale, masked mean-pool, and embedding-projection GEMM (`src/Nivara.Extensions/Silk/SilkEmbeddingGemma2TextRunner.cs::ForwardPooledDevice`). CPU-side today (the gap):

1. **Embedding lookup + embed scale** (`SilkEmbeddingGemma2TextRunner.ForwardPooledDevice`, lines 76-85): gathers token rows from host `DeviceWeights.EmbedTokens` (`float[]`, `embed_tokens.weight`) and scales by `sqrt(hidden)`, then uploads `X`. Reason cited: vocab embedding table is large (~262k * 768 * 4 ≈ ~768 MB f32) and was judged impractical to keep device-resident on shared-memory iGPU targets.
2. **Final L2 normalization** (`ForwardPooledDevice`, lines 116-124): downloads `PoolOut` (768 floats) and L2-normalizes on CPU. Reason cited: no device reduce-sum-of-squares / L2-normalize kernel.

CPU encoder (`Nivara.AI.EmbeddingGemma2CpuTextEncoder`, `src/Nivara.Extensions/AI/EmbeddingGemma2CpuTextEncoder.cs`) is the parity oracle. Silk session (`Nivara.Silk.SilkEmbeddingGemma2Session`, `src/Nivara.Extensions/Silk/SilkEmbeddingGemma2Session.cs`) does not silently fall back to CPU when a runtime/device is present (ctor throws on device init failure; `ForwardPooled` falls back only when `runtime is null || dev is null`).

Acceptance (from issue): implement device-side equivalents for embedding lookup + embed scale + final L2 norm (or an explicitly equivalent full-Silk path) so the forward path meets CPU/Silk parity with no CPU-only math in the claimed Silk path; preserve/extend numeric parity gates (synthetic + real checkpoint) and promote evidence to release-claim quality; update SILK-PARITY/SILK/EMBEDDINGS docs to remove "permanent hybrid" limitation once done.

## Grounding / decisions (G1 — escalate before implementation)

- **Memory tradeoff (decision/red flag):** moving embedding lookup to device requires a device-resident embedding table. Uploading the full f32 table at init (`SilkRuntime.Allocate` + `Upload`) adds an ~768 MB OpenCL buffer for the 270M model (262,144 vocab * 768 hidden * 4 bytes). On shared-memory iGPU targets this is real RAM pressure (the reason it was hybrid). Plan choice: **upload full f32 table at init as a device buffer** (`DeviceWeights.EmbedTokensDevice`), use existing `SilkLauncher.Gather` (kernel `gather_rows`, `src/Nivara.Extensions/Silk/SilkKernels.cs::GatherRows`) + `SilkLauncher.Scale` for gather+scale, and **fail loudly** if allocation/init fails (existing ctor throw/dispose path; no silent CPU fallback). Do NOT keep a redundant host `EmbedTokens` float[] reference in `DeviceWeights` (CPU encoder still holds its own reference to the tensor data; net new memory is the device buffer). This makes the "no CPU-only math in the claimed Silk path" claim true, while making the memory cost explicit. Alternative considered: keep hybrid / staged upload — rejected because it would not satisfy acceptance.
- **L2 norm precision:** CPU reference accumulates sum-of-squares in `double` then scales in `float` (`EmbeddingGemma2CpuTextEncoder.L2Normalize`). Device kernel will accumulate in `float` (consistent with existing kernels; no `cl_khr_fp64` dependency). Synthetic parity gate allows `1e-3f` (`SilkEmbeddingGemma2ParityTests.ForwardPooled_MatchesCpuReference`); real-checkpoint gate tolerance must be confirmed/read before tightening claims.
- **Token IDs upload:** add a device int buffer (`InputIds`, sized `maxSeqLen`) and upload per forward (mirrors `PosIds` pattern). `Gather` takes `(table, ids, y, n, hidden)` with `n = rows*hidden`.

G1 status: **pending human clearance on the memory-tradeoff choice (full f32 embed table uploaded to device; loud OOM/failure; no silent fallback).**

## Proposed changes

1. **`src/Nivara.Extensions/Silk/SilkKernels.cs`**
   - Add `public const string L2Normalize = "l2_normalize";`
   - Add `L2Normalize` to `KernelNames`.
   - Add `__kernel void l2_normalize(__global const float* x, __global float* y, const uint rows, const uint cols)` (per-row sumsq, inv sqrt, scale; if sumSq <= 0 write zero/unchanged-safe output). Placed near `masked_mean_pool`.

2. **`src/Nivara.Extensions/Silk/SilkLauncher.cs`**
   - Add `L2Normalize(SilkRuntime runtime, nint x, nint y, int rows, int cols)` launcher (sets args, dispatches `Linear` over `rows`).

3. **`src/Nivara.Extensions/Silk/SilkEmbeddingGemma2TextRunner.cs`**
   - `DeviceWeights`: replace host `EmbedTokens` field with device `EmbedTokensTable` buffer (uploaded at init from `embed_tokens.weight`); add `InputIds` int buffer (`maxSeqLen`). Remove host embedding-table reference from device weights.
   - `ForwardPooledDevice`: replace CPU gather+scale+upload (lines 76-85) with upload token ids to `d.InputIds` + `SilkLauncher.Gather(rt, d.EmbedTokensTable, d.InputIds, d.X, rows * hidden, hidden)` + `SilkLauncher.Scale(rt, d.X, d.X, scale, rows * hidden)`. Replace CPU final L2 norm (lines 116-124) with `SilkLauncher.L2Normalize(rt, d.PoolOut, d.PoolOut, 1, config.EmbeddingDim)` then download normalized result.
   - Update class/step comments to reflect full device path (no CPU-only math in claimed Silk path) and document the explicit memory tradeoff.

4. **`src/Nivara.Extensions/Silk/SilkEmbeddingGemma2Session.cs`**
   - Update summary/comments: remove "Embedding lookup + embed scale and final L2 normalization remain intentionally CPU-side..." wording; state full device path + memory note.

5. **Tests**
   - Keep existing synthetic parity test green (`tests/Nivara.Tests/Gpu/SilkEmbeddingGemma2ParityTests.cs`).
   - Keep/strengthen real-checkpoint parity test (`tests/Nivara.Tests/Gpu/SilkEmbeddingGemma2RealCheckpointParityTests.cs`) as-is (already GPU/checkpoint gated) unless a small assertion/message update is needed.
   - Add/extend a small CPU-vs-device-kernel-level or runner-level test only if needed to pin L2 norm / gather+scale behavior; prefer extending existing suite.

6. **Docs / parity contract**
   - `docs/SILK.md`: remove "permanent hybrid" / CPU-glue decision for EmbeddingGemma2; document full device path and the embedding-table memory cost.
   - `docs/SILK-PARITY.md`: update row 39, row 54, residual row 115 to remove permanent-hybrid limitation / CPU-side steps.
   - `docs/EMBEDDINGS.md`: update any EmbeddingGemma2 hybrid wording if present.
   - Evidence manifest `release/vCurrent/silk-parity-evidences/embeddinggemma2-inference.md`: update contract text to reflect full-Silk path (evidence capture itself is device-specific/human-run).

## Blast radius

- **Code:** `SilkEmbeddingGemma2TextRunner` (device forward path + DeviceWeights), `SilkKernels` (new kernel const/source/registration), `SilkLauncher` (new launcher), `SilkEmbeddingGemma2Session` (doc/comments only). No changes to CPU encoder, tokenizer, config, model loader, or public API signatures.
- **Behavior:** Silk session will allocate an additional ~768MB device buffer for the embedding table and will fail loudly if that allocation fails (previously it kept the table host-side). Forward math for the two former CPU steps moves to device kernels; numeric parity must remain within existing gates.
- **Dependents:** `samples/Nivara.Samples/EmbeddingGemma2Embedder.cs`, `samples/NivaraInference/Program.cs`/README, `samples/NivaraChat` embedder factory use the session/runner; no signature change. Docs/parity evidence files reference the hybrid contract.
- **Tests covering area:** `tests/Nivara.Tests/Gpu/SilkEmbeddingGemma2ParityTests.cs`, `tests/Nivara.Tests/Gpu/SilkEmbeddingGemma2RealCheckpointParityTests.cs` (GPU-gated). Snippet gate / docs coverage pins may need revision if doc counts/citations change.

## Verification

- `dotnet build Nivara.slnx -c Release` (after code changes).
- Targeted GPU-gated parity tests (ask before running): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkEmbeddingGemma2"` (will skip without OpenCL/checkpoint as designed; confirms compile + skip behavior).
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` before push.
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` if docs change (ask before running). Revise `DocsCoveragePins` if required.
- Real-checkpoint/device evidence is human-run / device-specific (cannot be honestly claimed from this environment without the checkpoint+GPU run); report what was/wasn't run.

## Planned commits

1. `docs: plan EmbeddingGemma2 full Silk parity (#1858)`
2. `Add device L2 normalize kernel for EmbeddingGemma2` (SilkKernels + SilkLauncher)
3. `Move EmbeddingGemma2 embed lookup/scale and L2 norm to device` (runner + session comments)
4. `Update EmbeddingGemma2 Silk parity docs and evidence contract` (SILK/SILK-PARITY/EMBEDDINGS/manifest/pins as needed)
5. `docs: remove TODO.md — plan executed` (only after G2 clears)

## Reminder

As each task executes, if deferred work or a concern is found outside this plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record its number in the GitHub issues log — do not rely on memory or wait until the end of the plan.
