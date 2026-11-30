# Plan: #1497 — Flash-decoding (kv-split + reduction) for long-context decode attention

## Problem

Issue [#1497](https://github.com/khurram-uworx/Nivara/issues/1497) (follow-up to #1467 / PR #1495).

Current split decode attention (`decode_gqa_attention` + `gemm_gemv_add`, selected by `SilkLauncher.DecodeGqaAttentionOproj` when fused O-proj is unavailable) launches **one work-group per query head**, each with 64 lanes (`ATTNGROUP`) splitting `kvLen`. At very large `kvLen` on devices with limited compute units, this may under-utilize available parallelism.

Flash-decoding splits `kvLen` into chunks across multiple work-groups per head, each computing partial online-softmax `(mx, sum, accv[])`, then reduces across chunks before the O-projection. Patterned after #1486 (K-split decode GEMV subgroup reduction) but applied to the kv sequence dimension.

## Trigger condition / red flag (G1)

The issue states: **"Only implement if real profiling shows split attention+O-proj becoming dominant at target kvLen/context lengths on a representative device. Current 8k numbers (Intel Iris Xe) show sub-linear scaling (~9.7x time for 64x kvLen) with no disproportionate degradation — not justified today."**

PR #1495 benchmark (Intel Iris Xe, max WG 512, fused unavailable for SmolLM/Qwen shapes):

| model | kvLen | split ms | tok/s |
|---|---:|---:|---:|
| smollm | 128 | 0.580 | 1723.7 |
| smollm | 512 | 0.881 | 1134.9 |
| smollm | 2048 | 1.901 | 526.1 |
| smollm | 8192 | 5.600 | 178.6 |
| qwen | 128 | 0.792 | 1263.2 |
| qwen | 512 | 1.188 | 841.4 |
| qwen | 2048 | 2.117 | 472.3 |
| qwen | 8192 | 6.383 | 156.7 |

**Decision required before implementation:** proceed despite trigger condition not being met? The user explicitly requested implementation; I will treat that as a request pending explicit G1 clearance. I will not silently claim the trigger is satisfied.

## Proposed changes

### 1. Silk kernels (`src/Nivara.Extensions/Silk/SilkKernels.cs`)

- Add `DecodeGqaAttentionSplitKvPartial` kernel name constant and kernel source:
  - `decode_gqa_attention_splitkv_partial(q, kCache, vCache, partialMx, partialSum, partialAccv, kvLen, numHeads, numKvHeads, headDim, scale, kvChunkSize, numChunks)`
  - Launch geometry: one work-group per `(head, chunk)`; `global = numHeads * numChunks * ATTNGROUP`, `local = ATTNGROUP`.
  - Each lane walks `j = chunkStart + lid; j < chunkEnd; j += gsize` computing online-softmax partial `(mx, sum, accv[MAXHEADDIM])` exactly like `decode_gqa_attention`.
  - Tree-reduce lanes within work-group (same associative merge as existing kernel).
  - Lane 0 writes partials to global: `partialMx[head*numChunks + chunk]`, `partialSum[...]`, `partialAccv[(head*numChunks + chunk)*MAXHEADDIM + d]`.
  - Handles empty chunk / `mx == -INFINITY` as `sum=0, mx=-INF`.
- Add `DecodeGqaAttentionSplitKvReduce` kernel name constant and kernel source:
  - `decode_gqa_attention_splitkv_reduce(partialMx, partialSum, partialAccv, out, numHeads, headDim, numChunks)`
  - Launch geometry: one work-group per head, `ATTNGROUP` lanes (or single lane per d; keep simple/safe: lane 0 does reduction, or lanes split d - prefer lane 0 for correctness first, can be parallel over d).
  - Lane 0 merges chunk partials in ascending chunk order using same associative online-softmax combination; writes normalized `out[head*headDim + d] = accv[d] * invSum` (or 0 if no valid chunk).
  - Barrier discipline: follow existing pattern.

Design note: reduction over chunks must use the same associative online-softmax merge as lane reduction (`SilkKernels.cs:4109-4132`). Floating-point non-associativity means partial+reduce may differ by ULP from full attention; parity contract should be tolerance-based (like #1486 subgroup GEMV), not bit-identical. I will state this explicitly in tests/docs.

### 2. SilkLauncher (`src/Nivara.Extensions/Silk/SilkLauncher.cs`)

- Add `DecodeGqaAttentionSplitKvPartial(...)` and `DecodeGqaAttentionSplitKvReduce(...)` launcher methods (internal/public static, matching existing style).
- Add capability/selection helpers:
  - `CanUseFlashDecode(SilkRuntime runtime, int kvLen, int numHeads, int headDim, int numChunks)` or similar - capability gate (device/local memory/limits) + measured-win heuristic.
  - The issue says "Wire into `SilkLauncher.DecodeGqaAttention` behind a capability gate and measured win". I will add an overload of `DecodeGqaAttention` that accepts flash-decode scratch/controls, and keep the existing signature as the default split path (no behavior change for existing callers). Alternatively route through a new overload with explicit opt-in. **Decision point (G1):** exact wiring shape and what "measured win" means at runtime (static heuristic by kvLen/chunk count/device CU count? or caller-supplied knob?). I will not guess; I will propose a conservative default and require explicit knob for forcing.

Proposed wiring sketch:

```csharp
public static void DecodeGqaAttention(
    SilkRuntime runtime, nint q, nint kCache, nint vCache, nint output,
    int kvLen, int numHeads, int numKvHeads, int headDim, float scale)
{
    // existing behavior unchanged
    ...
}

public static void DecodeGqaAttention(
    SilkRuntime runtime, nint q, nint kCache, nint vCache, nint output,
    nint partialMx, nint partialSum, nint partialAccv,
    int kvLen, int numHeads, int numKvHeads, int headDim, float scale,
    int kvChunkSize, FlashDecodeMode mode = FlashDecodeMode.Auto)
{
    // validate knobs; fail loudly on impossible/unsound choices
    // Auto => capability gate + measured-win heuristic
    // On => require capability, fail loudly if not possible
    // Off => split path
}
```

I need to confirm this fits the repo style (no new public enums without care) and avoid breaking binary/source expectations. An enum in `Nivara.Silk` is fine if public API is intentional.

### 3. SilkRuntime (`src/Nivara.Extensions/Silk/SilkRuntime.cs`)

- Expose any needed device capability for gating (compute units already? `MaxWorkGroupSize`, `LocalMemorySize` exist; compute unit count may be needed for heuristic). Add `MaxComputeUnits` or `DeviceComputeUnits` if not present, read from OpenCL device info.
- Add scratch sizing helper if needed (`EnsureFlashDecodePartials` / size calculation).

### 4. Runners / O-proj wiring

- `SilkLauncher.DecodeGqaAttentionOproj` currently selects fused vs split. Flash-decode applies to the split attention part. If flash-decode is enabled and fused not selected, use partial+reduce+GemmGemvAdd (and need partial scratch buffers).
- `SilkSmolLMGpuRunner.DecodeOproj` and `SilkQwenGpuRunner.DecodeOproj` have bf16/f32/LoRA branches. bf16 branch does `DecodeGqaAttention` + `GemmGemvAddSubgroupBf16` manually; f32 no-LoRA uses `DecodeGqaAttentionOproj`. Need to thread knob/scratch through runners.
- `SilkTinyShakespeareGpuRunner` also calls `DecodeGqaAttentionOproj` - check and update if signature/workspace changes.

### 5. NivaraInference knobs (user request)

> "NivaraInference (testbed/manual): expose the knobs, but when a choice is fundamentally impossible or numerically unsound, fail loudly and specifically. No silent coercion, no invisible fallback, no 'helpful' dtype swap. A bad gear should knock."

- Add CLI knob(s), e.g. `--flash-decode off|auto|on` and `--kv-chunk <n>` (names TBD - decide during G1; keep consistent).
- Validation rules (fail loudly, exit 1, specific message):
  - `--flash-decode on` but device/path cannot satisfy capability gate => error naming missing capability.
  - `--flash-decode on` but fused O-proj selected / incompatible path? => define clearly; no silent fallback.
  - `--kv-chunk <= 0`, non-numeric, or absurd value => error.
  - `--kv-chunk` without flash-decode enabled? either error or explicit rule - no silent ignore.
  - flash-decode requested on unsupported model/mode/backend combination => error.
  - numerically unsound config (e.g. chunk size 1 causing pathological reduction? maybe warn/error) - define "unsound" narrowly and document.
- Plumb through SmolLM/Qwen Silk runners and benchmark/profile paths as applicable.
- Update `samples/NivaraInference/README.md` and help text.

### 6. Tests

- GPU parity tests in `tests/Nivara.Tests/Gpu/`: new test or extend `SilkDecodeAttentionParityTests` for partial+reduce vs CPU `AttentionKernels<float>.DecodeAttention` across GQA shapes and long kvLens (include 128/512/2048/8192 where feasible, match existing pattern). Tolerance-based parity (ULP differences expected from split reduction).
- Parity for O-proj path if wired through `DecodeGqaAttentionOproj`.
- Capability-gate tests: `on` with impossible config fails loudly (unit-level where possible; GPU tests skip when no device).
- NivaraInference CLI argument tests: update `tests/Nivara.Tests/Inference/InferenceCliArgumentTests.cs` for new flags/modes as needed.

### 7. Docs

- `docs/SILK.md`: add flash-decode section/update §13d selection rule, kernel table, capability gate, measured-win heuristic, scratch layout.
- `CHANGELOG.md` if public behavior/API changes.
- `samples/NivaraInference/README.md` for knobs.

### 8. DocsCoveragePins / doc gates

- After implementation, review `DocsCoveragePins` if citations/ADR refs/docs counts changed. Run docs tests.

## Blast radius

- **`src/Nivara.Extensions/Silk/SilkKernels.cs`** - new kernel constants + kernel sources; existing kernels unchanged.
- **`src/Nivara.Extensions/Silk/SilkLauncher.cs`** - new methods/overloads; existing `DecodeGqaAttention` signature kept; `DecodeGqaAttentionOproj` behavior may change only when flash-decode explicitly enabled/auto-selected.
- **`src/Nivara.Extensions/Silk/SilkRuntime.cs`** - possible new device info/capability helper; additive.
- **`src/Nivara.Extensions/Silk/SilkSmolLMGpuRunner.cs`** - `DecodeOproj` and workspace/scratch management; LoRA/bf16/f32 branches.
- **`src/Nivara.Extensions/Silk/SilkQwenGpuRunner.cs`** - same.
- **`src/Nivara.Extensions/Silk/SilkTinyShakespeareGpuRunner.cs`** - check call site.
- **`samples/NivaraInference/*`** - CLI parsing, validation, dispatch, README; testbed only.
- **`tests/Nivara.Tests/Gpu/*`** - new/extended parity tests.
- **`tests/Nivara.Tests/Inference/InferenceCliArgumentTests.cs`** - CLI surface pin.
- **`tests/Nivara.PerformanceTests/SilkKernelsGate.cs`** - optional benchmark case (if reusable; follow probe lifecycle).
- **`docs/SILK.md`, `CHANGELOG.md`** - documentation.

Downstream callers of `DecodeGqaAttention`/`DecodeGqaAttentionOproj`: runners above, tests, perf gate. Adding overloads is source/binary safe; changing selection behavior behind existing signature is the risky part - default must remain split unless gate+win says otherwise.

## Verification

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- `dotnet build Nivara.slnx -c Release`
- Targeted tests (ask before running): `SilkDecodeAttentionParityTests`, new flash-decode tests, `InferenceCliArgumentTests`, `Docs` namespace if docs touched.
- GPU perf gate only if user approves/runs (human-run per AGENTS.md; I will not run benchmarks myself unless explicitly granted).
- Full filtered suite before PR only with user confirmation.

## Planned commits

1. `docs: plan #1497 flash-decode kv-split attention in TODO.md`
2. `feat(silk): add flash-decode splitkv partial/reduce kernels and launcher`
3. `feat(silk): wire flash-decode selection and runner scratch plumbing`
4. `test(gpu): add flash-decode parity and capability-gate coverage`
5. `feat(samples): expose NivaraInference flash-decode knobs with loud validation`
6. `docs: document flash-decode selection rule and knobs`
7. `docs: remove TODO.md — plan executed` (only after G2 clears)

## GitHub issues log

- [ ] #1497 — flash-decoding (kv-split + reduction) for long-context decode attention (this plan)

## Notes / decisions to escalate at G1

1. **Trigger condition not met.** Issue explicitly says not justified today on Iris Xe 8k. Proceeding requires explicit human clearance.
2. **"Measured win" definition.** Runtime heuristic vs explicit knob vs benchmark-driven static rule. I propose: `off|auto|on` knob; `auto` uses conservative heuristic (e.g. capability present + kvLen >= threshold + expected chunk parallelism > single-head split), default remains split; `on` fails loudly if capability missing. Threshold needs evidence or a clearly documented conservative placeholder - I will not invent a "measured win" number.
3. **Parity contract.** Partial+reduce will differ by ULP due to floating-point reduction order; tolerance parity (not bit-identical) is the right contract, like #1486 subgroup GEMV. Need confirmation.
4. **bf16 weight path.** SmolLM/Qwen bf16 decode currently does `DecodeGqaAttention + GemmGemvAddSubgroupBf16` manually (bypasses `DecodeGqaAttentionOproj`). Flash-decode wiring must cover this path or explicitly reject/fail loudly.
5. **Scratch buffer ownership/lifetime.** Runners already manage workspace buffers via `runtime.Ensure`. Partial buffers are `(2 + headDim) * numHeads * numChunks` floats - size depends on kvLen/chunking; need clear lifecycle.
6. **Public API shape.** New overloads/enum in `Nivara.Silk` are public API; needs careful naming and docs, and `DocsCoveragePins`/public API gates may be affected.

## Reminder

As each task executes, if I find deferred work or a concern outside this plan, I will create a GitHub issue immediately via `gh issue create --repo khurram-uworx/Nivara` and record its number in the GitHub issues log above. I will not rely on memory or wait until the end of the plan.
