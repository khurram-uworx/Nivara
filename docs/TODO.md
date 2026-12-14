# Plan: Silk GGUF decode Attention+O phase optimization (#1877)

## Problem

Follow-up to #1843 / PR #1876. On the locked Qwen2.5-0.5B-Instruct Q4_K_M artifact (see `docs/plan/QWEN-Q4KM.md`), the profiled cached-decode phase split is:
- Attention+O proj: ~34% (top remaining)
- QKV norm+proj: ~30%
- MLP: ~24%
- Final norm+LM head: ~3.4%

The `Attention+O` bucket currently measures `SilkLauncher.DecodeGqaAttention` (kernel `decode_gqa_attention`, `src/Nivara.Extensions/Silk/SilkKernels.cs`) plus the O-proj GEMV (`SilkQwenGpuRunner.DecodeOproj` -> `GemmGemvAddQuant` / base GGUF GEMV kernels) as one `Finish()`/stopwatch window (`SilkQwenGpuRunner.DecodeCachedCore`, same shape in `SilkSmolLMGpuRunner`). We cannot target the right half without a measured sub-split.

Locked artifact (from `docs/plan/QWEN-Q4KM.md`): `%USERPROFILE%\.ollama\models\blobs\sha256-c5396e06af294bd101b30dce59131a76d2b773e76950acc870eda801d3ab0515` (Qwen2.5 0.5B Instruct Q4_K_M, gguf v3, 290 tensors). O-proj (`blk.N.attn_output.weight`) is **Q5_0** for all 24 layers in this artifact; `attn_v` is Q8_0 on 12 layers. Q5_0/Q8_0 `GemmGemvAddQuant` currently dispatch to the base scalar kernels (`GemmGemvAddQ5_0` / `GemmGemvAddQ8_0`), while Q4_K/Q6_K already use subgroup K-split variants.

## Decisions (human-confirmed)

- Optimization scope: **split + O-proj first**; add an attention subgroup kernel only if the measured split shows attention dominant.
- Flash-decode incoherence: **fix in this issue**. The GGUF branch in `SilkQwenGpuRunner.DecodeOproj` allocates flash partials when `flashDecodeMode == On` but calls the non-flash `DecodeGqaAttention` overload; route it through the flash-decode overload when On.
- Profile API: **additive properties** on `SilkDecodeProfile` (`AttentionMs`, `OProjMs`, init-only), keep `AttentionOProjMs` as their sum. Update `PublicAPI.Unshipped.txt`.
- Benchmarks: **agent-run with explicit approval** (user granted). Run sequentially, outside the foreground harness, capture under `release/vCurrent/`; never poll. Record figures in `docs/plan/QWEN-Q4KM.md`.

## Proposed changes

1. **Profile sub-counters (instrumentation).**
   - `src/Nivara.Extensions/Silk/SilkDecodeProfile.cs`: add `AttentionMs` and `OProjMs` (init-only); keep `AttentionOProjMs` as `AttentionMs + OProjMs` in construction sites / computed sum semantics preserved for existing consumers. Preserve existing `TotalMs` meaning (sum of phase buckets including `AttentionOProjMs` once, not double-counted).
   - `src/Nivara.Extensions/Silk/SilkQwenGpuRunner.cs`: split `DecodeCachedCore` window around `DecodeOproj` into attention and O-proj windows; accumulate `profileAttentionMs` / `profileOProjMs`.
   - `src/Nivara.Extensions/Silk/SilkSmolLMGpuRunner.cs`: mirror counters/profile fields.
   - `samples/NivaraInference/Qwen.cs` and `samples/NivaraInference/Program.cs`: print `Attention` and `O proj` sub-lines (keep `Attention+O proj` total or replace with sub-lines + total as appropriate).
   - `src/Nivara.Extensions/PublicAPI.Unshipped.txt`: add new public members.

2. **Fix GGUF flash-decode routing.**
   - `SilkQwenGpuRunner.DecodeOproj` (GGUF branch): when `flashDecodeMode == On`, call `SilkLauncher.DecodeGqaAttention(..., flashDecodeMode, flashDecodeKvChunkSize, flashPartialMx.Handle, flashPartialSum.Handle, flashPartialAccv.Handle)` instead of the non-flash overload. Keep the rest of the GGUF path unchanged.
   - GPU-gated parity test: flash On vs Off decode matches on a synthetic GGUF-shaped case (tolerance per existing flash-decode policy; the split/reduce path is already tolerance-tested).

3. **Subgroup K-split O-proj GEMV for Q5_0/Q8_0.**
   - `src/Nivara.Extensions/Silk/SilkKernels.cs`: add `GemmGemvAddQ5_0Subgroup` and `GemmGemvAddQ8_0Subgroup` under `SILK_SUBGROUPS`; register in `SubgroupKernelNames`. Mirror `gemm_gemv_add_q4_k_subgroup` geometry (`GemvKSplitGlobalCols`, `GEMVLANES`/BLOCK columns per subgroup, strided K accumulation over 32-element blocks). Use existing `read_q5_0_block` / `read_q8_0_block` flat-index helpers.
   - `src/Nivara.Extensions/Silk/SilkLauncher.cs`: add capability/alignment-gated launchers (`aCols % 32 != 0` or no subgroup support/kernel => fall back to base `GemmGemvAddQ5_0`/`GemmGemvAddQ8_0`).
   - `src/Nivara.Extensions/Silk/SilkQwenGpuRunner.cs::GemmGemvAddQuant`: route `Q5_0`/`Q8_0` to subgroup launchers.
   - Tests: extend `SilkGgufSubgroupGemvTests` (base vs subgroup vs CPU reference; unaligned exact fallback; force-disabled kernels absent). `SilkKernelsCatalogTests` auto-covers new names.

4. **Conditional attention kernel (only if split proves attention dominates).**
   - If measured split shows attention > O-proj: add subgroup-reduction decode attention variant, capability-gated with base fallback, GGUF branch only. Leave `decode_gqa_attention`, split-KV partial/reduce, and fused O-proj kernel intact.

5. **Docs / evidence.**
   - Record measured split and post-change profile in a new handoff entry in `docs/plan/QWEN-Q4KM.md` (symbol-anchored citations, no line numbers). No "better than Ollama" claim.
   - Run doc snippet gate after doc edits.

## Blast radius

- `SilkDecodeProfile` public record (Extensions public API): additive properties only; generated equality/ToString/hash change is expected for a record value type but signatures remain compatible. Affects `SilkQwenSession.GetDecodeProfile()`, `SilkSmolLMGpuRunner/Session.GetDecodeProfile()`, sample printers, and tests asserting profile values.
- `SilkQwenGpuRunner.DecodeCachedCore` / `DecodeOproj`: GGUF decode path only (`q4kWeights`/GGUF session) plus profiling counters shared by all Qwen decode. BF16/F32/INT4/INT8 non-GGUF decode paths in `DecodeOproj` remain unchanged except they do not get sub-bucket timing (GGUF-only split) unless mirrored; keep behavior coherent.
- `SilkSmolLMGpuRunner`: profiling counters only (no GGUF path there) — still needs the new fields populated/zeroed to keep profile coherent.
- `SilkKernels.cs` / `SilkLauncher.cs`: new kernels + launchers; existing kernels unchanged. Subgroup dispatch is capability/alignment gated with base fallback.
- `GemmGemvAddQuant`: affects GGUF decode O-proj and GGUF MLP down-proj for Q5_0/Q8_0 (same function). MLP/QKV already measured; this is the intended optimization surface.
- Flash-decode fix affects only GGUF+flashDecodeMode==On branch (previously incoherent: partials allocated but non-flash kernel called).
- No change to `SilkLoraDecodeOps.DecodeOproj`, non-GGUF runners' attention/O-proj selection, or the fused `decode_gqa_attention_oproj_fused` kernel.

## Verification

- Ask before running any long-running test command.
- Targeted (Release): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkGgufSubgroupGemvTests|FullyQualifiedName~SilkKernelsCatalog|FullyQualifiedName~SilkQwenGguf|FullyQualifiedName~SilkDecodeAttentionParityTests|FullyQualifiedName~SilkDecodeOprojFusedTests|FullyQualifiedName~SilkLoraDecodeFusionParityTests|FullyQualifiedName~SilkCliParitySmokeTests"`
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- Doc snippet gate when docs change: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`
- `dotnet pack src/Nivara.Extensions/Nivara.Extensions.csproj -c Release --no-build -o artifacts/packages -p:PackageVersion=0.0.0-ci` (public API additive change)
- Benchmarks (agent-run with explicit approval, sequential, captured under `release/vCurrent/`): locked GGUF `--silk profile` before/after and plain benchmark after; confirm rebuilt DLL contains new kernel names before trusting output.

## Planned commits

1. `docs: plan Silk GGUF Attention+O decode optimization (#1877)`
2. `feat(silk): split GGUF decode attention and O-proj profile buckets`
3. `fix(silk): route GGUF flash-decode attention through split-kv path`
4. `feat(silk): add Q5_0/Q8_0 subgroup GEMV for GGUF O-proj`
5. `docs: record #1877 GGUF attention/O-proj profile handoff` (after measurements)
6. `docs: remove TODO.md — plan executed` (only after G2 clears)

## GitHub issues log

- (none yet) — create issues immediately on discovery and record here.

## Reminders

- As each task executes, if you find deferred work or a concern outside this plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record its number in the log above. Do not rely on memory.
- Benchmarks: agent-run only with the explicit approval already granted; sequential; capture under `release/vCurrent/`; never poll.
- Do not touch BF16 safeTensors Silk decode path behavior.
- Public API break/addition: update `PublicAPI.Unshipped.txt` and run pack validation for Nivara.Extensions.

## Grounding (G1)

Pending. Will be completed after this plan commit via microsoft-learn MCP + code-memory MCP before implementation.
