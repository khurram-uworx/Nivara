# #1858 — EmbeddingGemma2: remove CPU-side hybrid path and deliver full Silk execution parity

## GitHub issues log

- [ ] #1858 — EmbeddingGemma2: remove CPU-side hybrid path and deliver full Silk execution parity (this plan)

## Problem

Issue #1858 (`khurram-uworx/Nivara`, OPEN): EmbeddingGemma2 Silk forward is an intentional permanent hybrid. Device-side today: GEMM, RMSNorm, RoPE apply, bidirectional GQA, GELU-tanh, per-head RMSNorm, PLE slice/norm, multiply/scale, masked mean-pool, and embedding-projection GEMM (`src/Nivara.Extensions/Silk/SilkEmbeddingGemma2TextRunner.cs::ForwardPooledDevice`). CPU-side today (the gap):

1. **Embedding lookup + embed scale** (`SilkEmbeddingGemma2TextRunner.ForwardPooledDevice`, lines 76-85): gathers token rows from host `DeviceWeights.EmbedTokens` (`float[]`, `embed_tokens.weight`) and scales by `sqrt(hidden)`, then uploads `X`. Reason cited: vocab embedding table is large (~262k * 768 * 4 ≈ ~768 MB f32) and was judged impractical to keep device-resident on shared-memory iGPU targets.
2. **Final L2 normalization** (`ForwardPooledDevice`, lines 116-124): downloads `PoolOut` (768 floats) and L2-normalizes on CPU. Reason cited: no device reduce-sum-of-squares / L2-normalize kernel.

CPU encoder (`Nivara.AI.EmbeddingGemma2CpuTextEncoder`, `src/Nivara.Extensions/AI/EmbeddingGemma2CpuTextEncoder.cs`) is the parity oracle. Silk session (`Nivara.Silk.SilkEmbeddingGemma2Session`, `src/Nivara.Extensions/Silk/SilkEmbeddingGemma2Session.cs`) does not silently fall back to CPU when a runtime/device is present (ctor throws on device init failure; `ForwardPooled` falls back only when `runtime is null || dev is null`).

Acceptance (from issue): implement device-side equivalents for embedding lookup + embed scale + final L2 norm (or an explicitly equivalent full-Silk path) so the forward path meets CPU/Silk parity with no CPU-only math in the claimed Silk path; preserve/extend numeric parity gates (synthetic + real checkpoint) and promote evidence to release-claim quality; update SILK-PARITY/SILK/EMBEDDINGS docs to remove "permanent hybrid" limitation once done.

## Grounding / decisions (G1 — cleared by human)

- **Memory tradeoff (decided):** upload the full f32 embedding table to a device buffer at init is the right full-Silk mechanism, but the ~768 MB device buffer (262,144 vocab * 768 * 4) is real shared-memory iGPU pressure. Human decision: **expose the choice at library level** so consumers decide; **default to full Silk (device-resident)**; samples use full Silk and docs explain the memory cost + the explicit alternative.
- **Design:** add explicit option `EmbeddingGemma2EmbeddingResidency` (enum): `DeviceResident` (default, full Silk — device gather+scale + device L2 norm, embed table uploaded to device; fails loud on alloc/init; no silent fallback) and `HostResident` (explicit memory-saving hybrid — keep embed table on host, CPU gather+scale, CPU final L2 norm; rest on device as today). No bool. Additive API (optional param / overload on `SilkEmbeddingGemma2Session.Open`; internal plumbing on runner/DeviceWeights).
- **L2 norm precision:** CPU reference accumulates sum-of-squares in `double` then scales in `float` (`EmbeddingGemma2CpuTextEncoder.L2Normalize`). Device kernel will accumulate in `float` (consistent with existing kernels; no `cl_khr_fp64` dependency). Synthetic parity gate allows `1e-3f` (`SilkEmbeddingGemma2ParityTests.ForwardPooled_MatchesCpuReference`); real-checkpoint gate uses `MaxScaledResidual = 1e-3` / `MinCosine = 0.999`.
- **Token IDs upload:** add a device int buffer (`InputIds`, sized `maxSeqLen`) and upload per forward (mirrors `PosIds` pattern). `Gather` takes `(table, ids, y, n, hidden)` with `n = rows*hidden`.
- **Semantics:** `DeviceResident` means no CPU-only math in the claimed Silk path. `HostResident` is an explicit opt-in hybrid (named/documented), not a silent fallback. Runner fallback when `runtime is null || dev is null` remains unchanged.

## Proposed changes

1. **`src/Nivara.Extensions/Silk/SilkKernels.cs`**
   - Add `public const string L2Normalize = "l2_normalize";`
   - Add `L2Normalize` to `KernelNames`.
   - Add `__kernel void l2_normalize(__global const float* x, __global float* y, const uint rows, const uint cols)` (per-row sumsq, inv sqrt, scale; if sumSq <= 0 write zeros). Placed near `masked_mean_pool`.

2. **`src/Nivara.Extensions/Silk/SilkLauncher.cs`**
   - Add `L2Normalize(SilkRuntime runtime, nint x, nint y, int rows, int cols)` launcher.

3. **`src/Nivara.Extensions/Silk/SilkEmbeddingGemma2TextRunner.cs`**
   - Add `EmbeddingGemma2EmbeddingResidency`-aware constructor/field (or internal option). Store residency.
   - `DeviceWeights`: when `DeviceResident`, upload embed table to device buffer `EmbedTokensTable` (no host `EmbedTokens` ref kept in DeviceWeights) and allocate `InputIds` int buffer. When `HostResident`, keep current host `EmbedTokens` and no device embed table / input-ids buffer.
   - `ForwardPooledDevice`: branch by residency. `DeviceResident`: upload token ids to `d.InputIds` + `SilkLauncher.Gather(rt, d.EmbedTokensTable, d.InputIds, d.X, rows * hidden, hidden)` + `SilkLauncher.Scale(rt, d.X, d.X, scale, rows * hidden)`. `HostResident`: keep current CPU gather+scale+upload. After projection GEMM, `DeviceResident`: `SilkLauncher.L2Normalize(rt, d.PoolOut, d.PoolOut, 1, config.EmbeddingDim)` then download; `HostResident`: keep current CPU L2 norm.
   - Update class/step comments to document both modes and the memory tradeoff; default is full Silk.

4. **`src/Nivara.Extensions/Silk/SilkEmbeddingGemma2Session.cs`** (public API)
   - Add `EmbeddingGemma2EmbeddingResidency` enum (public, in `Nivara.Silk` or `Nivara.AI` namespace as fits) OR place under Silk; keep naming clear.
   - Add `Open(..., EmbeddingGemma2EmbeddingResidency embeddingResidency = EmbeddingGemma2EmbeddingResidency.DeviceResident)` additive overload/optional param.
   - Expose residency (property) / reflect mode in description. Update summary/comments to state full-Silk default + explicit host-resident memory-saving option.

5. **Samples / CLI**
   - `samples/Nivara.Samples/EmbeddingGemma2Embedder.cs`: default to device-resident full Silk; optionally surface option if natural.
   - `samples/NivaraInference/Program.cs` / README: use full Silk by default; document memory cost and host-resident alternative.

6. **Tests**
   - Keep existing synthetic parity test green (default path becomes full device-resident — still compares to CPU reference).
   - Add synthetic parity test for `HostResident` mode (pins the explicit hybrid opt-in still works).
   - Keep real-checkpoint parity test as-is (default device-resident path). No new device claim beyond what is gated.

7. **Docs / parity contract**
   - `docs/SILK.md`: remove "permanent hybrid"; document full-Silk default + explicit `HostResident` memory-saving option and memory cost.
   - `docs/SILK-PARITY.md`: update rows 35/54/115 to reflect full-Silk default, host-resident opt-in (not permanent hybrid).
   - `docs/EMBEDDINGS.md`: align wording if needed.
   - `release/vCurrent/silk-parity-evidences/embeddinggemma2-inference.md`: update contract text.

## Blast radius

- **Code:** `SilkEmbeddingGemma2TextRunner` (device forward path + DeviceWeights), `SilkKernels` (new kernel const/source/registration), `SilkLauncher` (new launcher), `SilkEmbeddingGemma2Session` (additive public option + comments). CPU encoder unchanged.
- **Public API (additive):** new enum + optional param/overload on `Session.Open` and residency property. No signature break; `PackageValidation` should remain clean (additive). Update `PublicAPI.*.txt` as needed.
- **Behavior:** default Silk session now uploads embedding table to device (~768 MB) and runs full forward on device; fails loud on alloc/init failure. Explicit `HostResident` preserves prior hybrid behavior.
- **Dependents:** `samples/Nivara.Samples/EmbeddingGemma2Embedder.cs`, `samples/NivaraInference/*`, `samples/NivaraChat` embedder factory (uses session) — no required signature change for default path.
- **Tests:** GPU-gated EmbeddingGemma2 parity tests; docs gate if docs/citations change.

## Verification

- `dotnet build Nivara.slnx -c Release`.
- Targeted GPU-gated parity tests (ask before running): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkEmbeddingGemma2"`.
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` before push.
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` if docs change (ask before running). Revise `DocsCoveragePins` if required.
- Real-checkpoint/device evidence is human-run / device-specific.

## Planned commits

1. `docs: plan EmbeddingGemma2 full Silk parity (#1858)` (done)
2. `docs: refine #1858 plan for explicit residency option`
3. `Add device L2 normalize kernel for EmbeddingGemma2` (SilkKernels + SilkLauncher)
4. `Add EmbeddingGemma2 residency option and full-Silk device path` (runner + session + tests)
5. `Update EmbeddingGemma2 Silk parity docs and evidence contract` (SILK/SILK-PARITY/EMBEDDINGS/manifest/samples/pins as needed)
6. `docs: remove TODO.md — plan executed` (only after G2 clears)

## Reminder

As each task executes, if deferred work or a concern is found outside this plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record its number in the GitHub issues log — do not rely on memory or wait until the end of the plan.
