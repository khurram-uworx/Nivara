# TODO: Issue #2143 — Silk attention headDim 128 (Mistral 7B GGUF)

## GitHub issues log

- [ ] #2143 — Silk attention: support headDim 128 for Mistral 7B GGUF inference (this plan)

## Problem

End-to-end local GGUF inference for Mistral 7B Instruct (`TheBloke/Mistral-7B-Instruct-v0.1-GGUF`, `mistral-7b-instruct-v0.1.Q4_K_M.gguf`; llama-family, hidden=4096, heads=32, kv_heads=8, headDim=128, SWA metadata) fails during Silk session initialization:

```text
InvalidOperationException: Silk attention supports headDim up to 64; got 128.
  at Nivara.Silk.SilkRuntime.EnsureAttentionLocalMemory(Int32 headDim)
  at Nivara.Silk.SilkQwenGpuRunner..ctor(...)
```

Probe/tokenizer/template already work (per issue). The blocker is the Silk attention head-dimension cap.

## Grounding / evidence (G1)

- Code-memory MCP (`sql_query`/`find_related_code`) located the symbols.
- Runtime guard: `SilkRuntime.EnsureAttentionLocalMemory(int headDim)` (`src/Nivara.Extensions/Silk/SilkRuntime.cs:233-243`) rejects `headDim > SilkKernels.MaxHeadDim`; computes local-memory need as `MaxHeadDim * AttentionGroupSize * sizeof(float)`.
- Compile-time cap: `SilkKernels.MaxHeadDim = 64` (`src/Nivara.Extensions/Silk/SilkKernels.cs:72`) + kernel `#define MAXHEADDIM 64` (`SilkKernels.cs:514`), `#define ATTNGROUP 64`.
- MAXHEADDIM is a real kernel-layout constraint (not only a guard):
  - Prefill: `batched_attention`, `batched_attention_bf16_act`, `batched_attention_sliding` use `__local float acc[MAXHEADDIM * ATTNGROUP]` indexed `acc[d * MAXHEADDIM + lane]`.
  - Decode: `decode_gqa_attention` uses `__local float laccv[ATTNGROUP * MAXHEADDIM]` + private `accv[MAXHEADDIM]`.
  - Flash-decode: `decode_gqa_attention_splitkv_partial` / `_reduce` use MAXHEADDIM for local/private arrays and the global partial-buffer stride (`partialBase * MAXHEADDIM`). Host allocation couples to this: `partialAccvCount = partialCount * SilkKernels.MaxHeadDim` (`SilkQwenGpuRunner.cs:1999-2002`).
  - Fused decode O-proj: `decode_gqa_attention_oproj_fused` (`SilkKernels.cs:7422+`) uses `ctx[FUSED_MAX_HEADS * MAXHEADDIM]` + `laccv[ATTNGROUP * MAXHEADDIM]` + `accv[MAXHEADDIM]`; launched as one group of `numHeads * AttentionGroupSize` (`SilkLauncher.cs:926-949`).
  - Backward attention kernels use MAXHEADDIM-sized private arrays (`qrow/drow/dq/dk/dv/...`, ~3742+).
- Fused O-proj runtime gate: `EnsureFusedDecodeOprojLocalMemory` (`SilkRuntime.cs:269-295`) caps `headDim <= MaxHeadDim`, `numHeads <= 64`, and checks `(numHeads*headDim + ATTNGROUP + ATTNGROUP + ATTNGROUP*MaxHeadDim) * 4` bytes. It is slightly inconsistent today (ctx check uses actual `numHeads*headDim` but kernel allocates compile-time `FUSED_MAX_HEADS*MAXHEADDIM = 4096` elems). Must be made honest when raising the cap.
- Microsoft Learn MCP grounding: not directly applicable (OpenCL C kernel source + Silk runtime, not a .NET/BCL API usage question). Grounded via source + code-memory instead.

## Design decision (flagged for G1)

Bumping `MAXHEADDIM` to 128 makes laccv/acc tile 32 KB (was 16 KB) — fine. But if ctx also became `FUSED_MAX_HEADS * MAXHEADDIM = 64*128 = 8192` floats, fused O-proj local memory would become (8192+64+64+8192)*4 = 66,048 B, which exceeds 64 KB and would disable fused decode O-proj on common 64 KB-local devices (e.g. Intel NEO) for *all* models (regression).

Chosen option (least regressive, no perf regression for 64-dim models):
- Bump `MAXHEADDIM` to 128 (stride/cap for per-lane accv/laccv arrays and kernel guards).
- Keep fused ctx capacity as a fixed element budget `FUSED_MAX_CTX = 4096` floats (= today's 64*64), separate from MAXHEADDIM, because ctx is indexed by actual `curHead * headDim + d` (total elements = numHeads*headDim), not by MAXHEADDIM stride. This preserves 16 KB ctx and keeps fused O-proj total at (4096+64+64+8192)*4 = 49,664 B (fits 64 KB).
- Guard fused O-proj on `numHeads * headDim <= MaxFusedCtxElements` (and keep numHeads/headDim caps). Mistral 7B is 32*128 = 4096 (fits exactly). Existing 64-dim models (<=64*64) fit. A hypothetical 64-head*128-dim model would exceed ctx budget and fall back to the non-fused decode path (correct, capability-gated).
- Make the fused O-proj local-memory check compute the actual compile-time allocation (ctx fixed + lmx + lsum + laccv by MAXHEADDIM) so the check is honest.

This is a small but real design choice (tradeoff: fused O-proj ctx budget stays 4096 elems). Escalate if you want a different cap shape.

## Proposed changes

1. **`src/Nivara.Extensions/Silk/SilkKernels.cs`**
   - `MaxHeadDim = 128` (was 64). Add `MaxFusedCtxElements = 4096` (explicit ctx budget constant, = 64*64, preserves today's capacity).
   - Kernel source: `#define MAXHEADDIM 128` (was 64). Add `#define FUSED_MAX_CTX 4096` (or `FUSED_MAX_HEADS * 64` equivalent explicit value) for fused oproj ctx.
   - `decode_gqa_attention_oproj_fused`: change `__local float ctx[FUSED_MAX_HEADS * MAXHEADDIM];` to `__local float ctx[FUSED_MAX_CTX];` (indexed by actual headDim stride; capacity-guarded by runtime).

2. **`src/Nivara.Extensions/Silk/SilkRuntime.cs`**
   - `EnsureAttentionLocalMemory`: keep check `headDim > MaxHeadDim` (now 128). Needed bytes already use `MaxHeadDim * AttentionGroupSize * sizeof(float)` (becomes 32 KB) — matches kernel.
   - `EnsureFusedDecodeOprojLocalMemory`: keep `headDim > MaxHeadDim` / `numHeads > 64`; add guard `numHeads * headDim > MaxFusedCtxElements` with clear diagnostic; compute needed as `(MaxFusedCtxElements + AttentionGroupSize + AttentionGroupSize + AttentionGroupSize * MaxHeadDim) * sizeof(float)` (honest compile-time allocation). Update XML doc.
   - `CanFuseDecodeOproj`: unchanged shape (it already delegates to EnsureFusedDecodeOprojLocalMemory).

3. **No change needed** to `SilkQwenGpuRunner.cs` partial allocation (`partialCount * SilkKernels.MaxHeadDim`) — it already keys off MaxHeadDim and will pick up 128. No change to kernel laccv/acc indexing (uses MAXHEADDIM stride symbol).

4. **Tests (focused)**
   - Add headDim-128 decode-attention parity test (Mistral-like shape: 32 heads, 8 kv heads, headDim 128) mirroring `SilkDecodeAttentionParityTests` pattern, asserting Silk decode matches CPU `AttentionKernels<float>.DecodeAttention` across kvLens (and flash-decode splitkv where practical) on supported hardware; skips cleanly when no Silk/OpenCL GPU.
   - Add a small guard/diagnostic test for `EnsureAttentionLocalMemory`/`EnsureFusedDecodeOprojLocalMemory` accepting headDim 128 and rejecting >128 / ctx overflow with clear messages (pure runtime-guard test, no GPU required if constructed/validated appropriately; otherwise GPU-gated).

## Blast radius

- `src/Nivara.Extensions/Silk/SilkKernels.cs` (constant + kernel source string) — affects every Silk attention kernel compiled in the OpenCL program (prefill, sliding, bf16_act, decode, splitkv partial/reduce, fused oproj, backward attention). Purely widens the compile-time MAXHEADDIM cap and fixes fused-ctx sizing; 64-dim models use headDim<=64 so loops touch only existing range.
- `src/Nivara.Extensions/Silk/SilkRuntime.cs` — guard/capability checks used by runner/launcher; behavior change is to allow headDim 128 and to make fused-oproj memory check honest.
- `src/Nivara.Extensions/Silk/SilkQwenGpuRunner.cs` — no code change; existing `MaxHeadDim` reference picks up new value for flash-decode partial buffer sizing.
- `tests/Nivara.Tests/Gpu/SilkDecodeAttentionParityTests.cs` (new/extended test) — GPU-gated.
- No public API shape change (constants are public const in Extensions but value change is intentional capability widening; no signature changes). No core (Nivara) changes.

## Verification

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` (after changes).
- Targeted build: `dotnet build src/Nivara.Extensions/Nivara.Extensions.csproj -c Release`.
- Targeted tests (GPU-gated, ask before running): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkDecodeAttentionParityTests"`.
- Existing 64-dim Silk gates/parity (targeted) remain green.
- Real smoke (manual / user-confirmed, model already downloaded): Mistral 7B Instruct Q4_K_M GGUF via `SilkQwenSession.OpenGguf` + official HF tokenizer (`D:\models\...`) generates tokens on supported hardware. (Cannot run in CI without model/GPU; report honestly.)

## Planned commits

1. `docs: plan issue #2143 headDim 128 Silk attention in TODO.md`
2. `fix(silk): support headDim 128 attention kernels and runtime guards` (code + tests)
3. `docs: remove TODO.md — plan executed` (only after G2 clears)

## Reminder

As each task executes, if deferred work or a concern is found outside this plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record its number in the GitHub issues log above.
