# Issue 2132 — witness-driven Silk runtime feature gates (sliding window slice)

## GitHub issues log

- [ ] (none yet — create immediately if deferred/follow-up work is discovered during execution)

## Problem

Issue #2132 (`khurram-uworx/Nivara`, milestone 1.5.10): add witness-driven Silk runtime capabilities behind explicit feature gates so more Llama-family-adjacent GGUF models can run in `--chat` without silent fallback. The documented external negative witness (`Superintelligence-1-Q4_K_M.gguf`, `general.architecture=superintelligence`) is blocked by multiple missing capabilities (q/k norm, attention gate, extra post norms, alternating sliding-window/global pattern, logit softcapping, arch/tensor-name mapping). Supporting that witness end-to-end requires architecture mapping beyond the supported llama/qwen2 baseline; that is not this slice.

This slice is witness-driven around the **uniform sliding-window attention** capability, which is explicitly named by the issue and already partially detected by the probe (currently rejected). Real-model witness class: llama/qwen2-family GGUF/HF models that declare an active sliding window (e.g. Mistral-style GGUF `*.sliding_window`, Qwen2/Qwen2.5 HF `use_sliding_window=true` + `sliding_window=N`) but otherwise fit the existing Llama-family baseline (RMSNorm, RoPE, GQA, SwiGLU, no q/k norm, no attention gate, no softcapping, no alternating per-layer global/sliding pattern). The external Superintelligence witness remains blocked by architecture/other features and must still fail loudly with exact diagnostics.

Decision/red flag (G1): no real GGUF model file is present on this machine (searched user profile for `*Superintelligence*.gguf`; no repo `data/` models). Acceptance requires "at least one previously unsupported real GGUF witness advances..." — interpreted as a real witness-shaped GGUF/metadata case advancing past the sliding-window gate to the next named capability (or loading/running on Silk when fully supported by this slice); tests will use synthetic GGUF/HF fixtures that model real witness metadata/tensor shapes, and PR will name the real witness class and the remaining Superintelligence blockers. If a literal local real-model run is required, human must provide the model path.

## Proposed changes

1. **Probe/spec gate (feature-based)**
   - `GgufModelProbe` / `LocalLlamaModelSpec`: add explicit sliding-window capability fields (`SlidingWindow`/`UseSlidingWindow` or normalized equivalent) and a detected capability marker.
   - GGUF: accept `*.attention.sliding_window` (and equivalent supported key) for supported llama/qwen2 baseline when it is a positive window size and no alternating/layer-pattern feature is present; reject alternating-pattern indicators loudly (e.g. `sliding_window_pattern`, per-layer alternating/global markers, `use_sliding_window` semantics that imply alternation) and reject invalid/non-positive values loudly.
   - HF: accept `use_sliding_window=true` + valid `sliding_window` for supported llama/qwen2 baseline when no alternating pattern fields (`sliding_window_pattern`, layer_types/global-attention alternation) indicate mixed global/sliding behavior; keep inactive-sliding-window case accepted; reject alternating/mismatched config loudly.
   - Keep all existing rejections for q/k norm, softcap, attention gate, MoE, vision, rope scaling, extra post norms, unsupported tensor names/types.
2. **Loader/config wiring**
   - `LocalSilkChatLoader.ToQwenSilkConfig` / spec plumbing: carry sliding window into runtime config.
   - `QwenSilkConfig` (`SilkQwenGpuRunner.cs`): add sliding-window config (default "no window" to preserve existing behavior).
   - `GgufQwenModelReader.BuildConfig`/mapping: no tensor-name changes needed for uniform sliding window (metadata only) unless witness proves otherwise.
3. **Silk runtime**
   - `SilkLauncher` decode attention APIs (+ flash split-kv partial) and `SilkKernels` `decode_gqa_attention` / `decode_gqa_attention_splitkv_partial` (+ fused oproj path as needed): add window bound (`kvStart` derived from sliding window) so decode attends only to `[max(0, kvLen-window), kvLen)`.
   - Prefill/batched attention path (`BatchedGqaAttention`/causal attention used by forward/prefill): apply same causal+window bound.
   - `SilkQwenGpuRunner` passes configured sliding window; default/absent window preserves existing full-context behavior.
   - No CPU path changes.
4. **Tests (targeted, witness-shaped)**
   - `tests/Nivara.Tests/AutoDiff/GgufModelProbeTests.cs`: GGUF llama/qwen2 metadata with supported sliding window is accepted and spec carries window; alternating-pattern metadata is rejected loudly; invalid window rejected; existing active-sliding-window rejection updated only where behavior legitimately becomes supported.
   - `tests/Nivara.Tests/AI/LocalSilkChatLoaderTests.cs` / HF probe tests: HF active uniform sliding window accepted (and wired) for qwen2/llama baseline; alternating/layer-pattern config rejected loudly; inactive case still accepted.
   - Silk runtime test (gated): small synthetic model/config with sliding window runs decode/prefill without error and respects window bound (or at minimum runtime path accepts config and produces deterministic output vs full context when window large enough) — keep environment-safe.
   - Keep unsupported-feature diagnostics tests green.
5. **Docs/plan tracker**
   - Update `docs/plan/GGUF-CHAT.md` tracker row for #2132 with witness class, supported/remaining capabilities, and note Superintelligence still blocked by arch/other features. Include the intentional GGUF-CHAT.md cleanup already in worktree.

## Blast radius

- `src/Nivara.Extensions/AI/GgufModelProbe.cs` + `LocalLlamaModelSpec` (record in same file): probe/gate/spec; affects GGUF/HF chat loading and any probe callers.
- `src/Nivara.Extensions/AI/LocalSilkChatLoader.cs`: config plumbing only.
- `src/Nivara.Extensions/Silk/SilkQwenGpuRunner.cs` + `SilkLauncher.cs` + `SilkKernels.cs` + `SilkQwenSession.cs` (signature only if needed): Silk decode/prefill attention windowing; default behavior must remain unchanged when no window configured.
- Tests: `tests/Nivara.Tests/AutoDiff/GgufModelProbeTests.cs`, `tests/Nivara.Tests/AI/LocalSilkChatLoaderTests.cs`, possibly a Silk runtime test file.
- Docs: `docs/plan/GGUF-CHAT.md` (intentional cleanup + tracker update).
- No public core API changes expected; Silk launcher/kernel internal surface only. No CPU path.

## Verification

- Ask before running `dotnet test` / long-running commands.
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` before commits that touch C#.
- Targeted tests (Release): `GgufModelProbeTests`, `LocalSilkChatLoaderTests`, and any new Silk sliding-window test.
- Then docs gate if docs changed as required by workflow: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`.
- Pack validation for both packages before pushing (Release, no-build, CI version) because public/internal API signatures in Extensions may shift.

## Planned commits

1. `docs: plan issue 2132 sliding-window feature gate in TODO.md` (includes intentional `docs/plan/GGUF-CHAT.md` cleanup)
2. `feat: gate uniform sliding window in GGUF/HF probe` (probe/spec/tests)
3. `feat: wire sliding window through Silk chat runtime` (config/launcher/kernels/runner/tests)
4. `docs: record issue 2132 witness and tracker status` (plan tracker update) — may fold into commit 3 if small
5. `docs: remove TODO.md — plan executed` (only after G2 reviews clear)
