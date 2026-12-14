# TODO — #1881 Silk GGUF decode MLP phase optimization

## Problem

Issue: https://github.com/khurram-uworx/Nivara/issues/1881 (follow-up to #1879 / PR #1880).

After #1879, locked Qwen2.5-0.5B-Instruct Q4_K_M artifact (Ollama blob `sha256-c5396e06af294bd101b30dce59131a76d2b773e76950acc870eda801d3ab0515`, see `docs/plan/QWEN-Q4KM.md`) profiles as:

- MLP: ~20.72 ms/token (~53.2%, dominant)
- Final norm+LM head: ~6.98 ms/token (~17.9%)
- QKV norm+proj: ~4.51 ms/token (~11.6%)
- Attention: ~2.97 ms/token (~7.6%)
- O proj: ~2.32 ms/token (~5.9%)
- Rotary/cache/embed/argmax: small remainder
(7 tokens, 945 dispatches, 135/token, profiled 38.96 ms/token, median-of-3 plain 17.79 tok/s; single-machine run captured under `release/vCurrent/issue1879_*`.)

Ask: profile and optimize the GGUF decode MLP phase on the locked artifact.

## Grounding / code navigation (code-memory)

- GGUF decode MLP path is `SilkQwenGpuRunner.DecodeCachedCore` (`src/Nivara.Extensions/Silk/SilkQwenGpuRunner.cs:923-935`): for `q4kWeights` it runs `RmsNormGemvSwiGluQuant(...)` then `GemmGemvAddQuant(...)` (2 dispatches/layer, no LoRA).
- `RmsNormGemvSwiGluQuant` (`:1494-1510`) dispatches per gate type: Q8_0/Q5_0/Q4_K/Q6_K/F32; rejects mixed gate/up types. Locked artifact gate/up are Q5_0 (subgroup kernel `rms_norm_gemv_swiglu_q5_0_subgroup`, `SilkKernels.cs:10824`, launcher `SilkLauncher.RmsNormGemvSwiGluQ5_0Subgroup`).
- `GemmGemvAddQuant` (`:1481-1492`) dispatches per down type: Q8_0/Q5_0/Q4_K/Q6_K/F32. Locked artifact down is mixed Q4_K/Q6_K across layers (subgroup kernels `gemm_gemv_add_q4_k_subgroup` / `gemm_gemv_add_q6_k_subgroup`, `SilkKernels.cs:11174`/`:11215`).
- Existing decode profiling (`SilkDecodeProfile`, `src/Nivara.Extensions/Silk/SilkDecodeProfile.cs`) exposes only aggregate `MlpMs`; no gate/up vs down split and no MLP dispatch evidence.
- `SilkDecodePhaseTimer` is used for attention/O-proj split; MLP currently uses direct `Finish()+sw.Restart()` timing.
- Non-GGUF path uses `MlpBlock(...)` -> `SilkLoraDecodeOps.MlpBlock` (must not regress).
- Existing relevant tests: `SilkQwenGgufQ4KPlumbingTests`, `SilkGgufSubgroupGemvTests`, `SilkDecodeAttentionParityTests`, `SilkDecodeOprojFusedTests`, `SilkLoraDecodeFusionParityTests`, `SilkKernelsCatalogTests`, `SilkMlpBlock*Tests`.

## Decisions / constraints

- User confirmed: start on `khurram/1881` off `main` (PR #1880 merged). 
- User explicitly granted agent approval to run benchmarks sequentially, captured under `release/vCurrent/issue1881_*` (AGENTS exception). No parallel benchmark invocations.
- Instrument first, then choose optimization from measured split (do not guess).
- Keep GGUF flash-decode routing and fused decode paths coherent. No regression to non-GGUF (BF16 safeTensors) Silk decode path.
- No "better than Ollama" claim without `docs/QWEN.md` human-run gate.
- Parity: optimized decode matches existing base path on synthetic GGUF-shaped case (exact where base is bit-identical; otherwise within established subgroup tolerance). Existing GGUF/subgroup/decode-attention/oproj-fused/lora-fusion/QKV parity tests stay green.

## Blast radius

- `src/Nivara.Extensions/Silk/SilkQwenGpuRunner.cs` — GGUF decode MLP timing/split instrumentation in `DecodeCachedCore`; possibly small helper for MLP dispatch evidence. (High-risk hot path; GGUF-only branch.)
- `src/Nivara.Extensions/Silk/SilkDecodeProfile.cs` — add MLP sub-buckets/counters (record struct; additive fields/properties).
- `samples/NivaraInference/Qwen.cs`, `samples/NivaraInference/Program.cs` — print MLP sub-buckets/evidence.
- `src/Nivara.Extensions/Silk/SilkQwenSession.cs` — expose MLP dispatch summary if needed (mirrors `GetQkvDispatchSummary`).
- Possible optimization touch points (only after measurement): `src/Nivara.Extensions/Silk/SilkKernels.cs` (new/adjusted GGUF MLP kernel variant), `src/Nivara.Extensions/Silk/SilkLauncher.cs` (capability-gated dispatch + fallback), `SilkKernels.SubgroupKernelNames` if a new subgroup kernel is added.
- Tests: `tests/Nivara.Tests/Gpu/SilkGgufSubgroupGemvTests.cs` or new focused GGUF MLP parity/profile test; maybe `tests/Nivara.Tests/Inference/InferenceCliArgumentTests.cs` not expected.
- Docs: `docs/plan/QWEN-Q4KM.md` handoff/tracking update. No new gated fenced csharp blocks planned.
- Not touched: non-GGUF `SilkLoraDecodeOps.MlpBlock`, BF16/INT8/INT4 decode paths, attention/O-proj/QKV kernels/routing, flash decode.

## Proposed changes

1. **Instrumentation (first)**
   - Add `GateUpMs`, `DownMs`, `GateUpDispatches`, `DownDispatches` (or equivalent) to `SilkDecodeProfile`; keep `MlpMs` as total.
   - In GGUF decode branch of `DecodeCachedCore`, count kernel dispatches before/after each MLP sub-call and time each with `Finish()+Restart()` (same pattern as QKV).
   - Add MLP dispatch summary (kernels/token, gate/up vs down) surfaced via session/runner and printed by profile output.
   - Add a GPU-gated synthetic test that enables profiling and asserts MLP sub-bucket attribution is structurally sane (non-negative, totals consistent, dispatch counts present when tokens profiled).

2. **Baseline measurement (agent-run, sequential, approved)**
   - Build Release sample.
   - Run locked-artifact profile -> `release/vCurrent/issue1881_baseline_profile.txt`.
   - Record gate/up vs down ms/token and dispatch split in TODO/handoff notes.

3. **Optimization (chosen from split)**
   - If down dominates (Q4_K/Q6_K GEMV-add): add capability-gated optimized Q4_K/Q6_K down GEMV variant preserving flat 32-element block indexing (Intel iGPU-safe). Candidate: hoist per-superblock scale loads (`d`/`dmin` Q4_K, `d` Q6_K) / reduce redundant address math while keeping same math/output. Register kernel, gate in launcher with fallback to existing subgroup/base.
   - If gate/up dominates (Q5_0 SwiGLU): optimize `rms_norm_gemv_swiglu_q5_0_subgroup` (e.g. compute/share RMS scale once per workgroup via local memory) without changing reduction order/math; keep fusion.
   - Keep all existing type paths and fallbacks.

4. **Parity + tests**
   - Synthetic GGUF-shaped parity case comparing optimized path vs existing base path (exact where base bit-identical; else established subgroup tolerance).
   - Force-disabled/fallback test for any new subgroup kernel.
   - Run targeted existing GGUF/subgroup/decode parity suites.

5. **Measurement + docs**
   - Profile + median-of-3 plain benchmark on locked artifact, sequential, captured under `release/vCurrent/issue1881_*`.
   - Record per-phase ratio normalized by unchanged phase (QKV/O proj/final norm+LM head stable reference), and dispatch evidence.
   - Update `docs/plan/QWEN-Q4KM.md` tracking row + handoff.

## Verification steps

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` (before push/PR).
- Ask before running long test commands (benchmarks approved by user; still sequential).
- Targeted Release tests (ask before running): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkQwenGguf|FullyQualifiedName~SilkGgufSubgroupGemvTests|FullyQualifiedName~SilkRmsNormGemvGgufRopeTests|FullyQualifiedName~SilkDecodeAttentionParityTests|FullyQualifiedName~SilkDecodeOprojFusedTests|FullyQualifiedName~SilkLoraDecodeFusionParityTests|FullyQualifiedName~SilkKernelsCatalogTests|FullyQualifiedName~SilkMlpBlock"`
- Docs gate when docs touched: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`
- Locked-artifact profile/benchmark commands (sequential, agent-run approved):
  - `dotnet build samples/NivaraInference/NivaraInference.csproj -c Release`
  - `dotnet samples/NivaraInference/bin/Release/net11.0/NivaraInference.dll qwen --gguf "%USERPROFILE%\.ollama\models\blobs\sha256-c5396e06af294bd101b30dce59131a76d2b773e76950acc870eda801d3ab0515" --silk profile > release/vCurrent/issue1881_<name>_profile.txt 2>&1`
  - 3x plain benchmark same artifact -> `release/vCurrent/issue1881_<name>_plain_{1..3}.txt`

## Planned commits

1. `docs: plan #1881 GGUF decode MLP optimization`
2. `feat(silk): profile GGUF decode MLP gate/up and down split` (+ tests)
3. `docs: record #1881 baseline MLP split profile` (if evidence/docs updated)
4. `feat(silk): optimize GGUF decode MLP <chosen sub-phase>` (+ parity tests)
5. `docs: record #1881 MLP optimization evidence` / handoff
6. `docs: remove TODO.md — plan executed` (only after G2 reviews clear)

## GitHub issues log

- [ ] #1881 — Silk: optimize GGUF decode MLP phase (post-#1879 profile) (this plan)

Reminder: as each task executes, if you find deferred work or a concern outside this plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record its number here.
