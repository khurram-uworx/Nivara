# Issue #1862 — Causal LM LoRA: full Silk runtime parity (merge/buffers) + real-checkpoint certification

## GitHub issues log

- [ ] #1862 — Causal LM LoRA: full Silk runtime parity (merge/buffers) + real-checkpoint certification (this plan)

## Problem

Issue #1862 (open, khurram-uworx/Nivara): Causal LM LoRA on Silk needs full CPU/Silk parity (no CPU-materialization-only workaround as the parity boundary).

Source-verified gap:
- `--adapter` runtime bundle consumption on Silk is supported (best-effort): `SilkQwenGpuRunner.LoadAdapterBundle` / `SilkSmolLMGpuRunner.LoadAdapterBundle` parse/validate via `SilkLoraAdapterLoader` and upload A/B device buffers (`LoraPair`) applied at decode/prefill via `SilkLoraDecodeOps`.
- `--merge-adapter --silk` uses explicit CPU materialization (load/apply/merge on CPU, then load merged weights into Silk). No Silk-native merge API exists on runners/sessions.
- Runtime adapter merge/buffers on Silk not supported.
- Release-certified real-checkpoint parity not claimed.

Evidence (code-memory + source):
- `src/Nivara.Extensions/Silk/SilkLoraAdapterLoader.cs` (`Nivara.Silk.SilkLoraAdapterLoader`) — validates/parses canonical artifact to CPU-side A/B.
- `src/Nivara.Extensions/Silk/SilkLoraDecodeOps.cs` (`Nivara.Silk.SilkLoraDecodeOps`) — runtime LoRA delta/fusion (f32/bf16/int8; INT4 LoRA decode fusion throws `NotSupportedException`).
- `src/Nivara.Extensions/Silk/SilkQwenGpuRunner.cs:1031` `LoadAdapterBundle` / `ReleaseAllLora` / per-layer `LoraPair` fields; no merge.
- `src/Nivara.Extensions/Silk/SilkSmolLMGpuRunner.cs:656` same.
- `src/Nivara.Extensions/Silk/SilkQwenSession.cs:243`, `src/Nivara.Extensions/Silk/SilkSmolLMSession.cs:204` expose only `LoadAdapterBundle`.
- `src/Nivara.Extensions/Silk/SilkLlamaLoRATrainer.cs:411` has `LoadAdapterBundle`/save but no merge.
- CPU reference: `src/Nivara/AutoDiff/Nn/LlamaForCausalLM.cs:249` `MergeAllAdapters()`; `src/Nivara.Extensions/AI/LoraCpuApplier.cs` Apply/MergeAll; `src/Nivara.Extensions/AI/LoraMergedModelExporter.cs`.
- Workaround sites: `samples/NivaraChat/Qwen/QwenMode.cs:1165` `MaterializeMergedQwenBf16` (clone tensors, CPU load/apply/merge/export); `samples/NivaraChat/SmolLM/SmollmMode.cs:638` `MaterializeMergedSmolLmBf16`; `samples/NivaraInference/Qwen.cs` and `samples/NivaraInference/Program.cs` equivalent. CLI/help/docs explicitly say "CPU materialization... no runtime adapter buffers loaded into Silk".
- Existing tests/evidence: `tests/Nivara.Tests/Silk/SilkLoraAdapterLoaderTests.cs` (CI-safe), `tests/Nivara.Tests/Gpu/SilkLoraDecodeFusionParityTests.cs`, `tests/Nivara.Tests/Gpu/SilkLlamaLoRATrainerParityTests.cs` (synthetic + `[Explicit, Category("Gpu")]` real-checkpoint forward+loss smoke only), `tests/Nivara.Tests/Inference/SilkParityContractGateTests.cs` pins merge-adapter wording/tokens.

## Acceptance (from issue)

- Implement Silk-native adapter merge/runtime buffer path (or equivalent) so CPU and Silk have the same supported LoRA workflow semantics.
- Real-checkpoint parity/certification evidence for Qwen2.5-0.5B-Instruct and SmolLM-135M-Instruct (and any other claimed Llama-family targets) across inference + training/eval flows.
- Same knobs/validation across Chat/FineTuning/Inference; no silent fallback.

## Plan / proposed changes

### A. Silk-native merge/runtime buffer path (inference runners + sessions)

1. **Add device-side LoRA merge primitive(s)** in Silk layer (new small helper, e.g. `SilkLoraMergeOps` or methods in `SilkLoraDecodeOps`/`SilkLauncher` as fits existing pattern).
   - Semantics match CPU merge: for each merged projection `W += scale * (A @ B)` in the same orientation as `LoRALinear<T>.Merge()` (`w[out,in] += scale * sum_k(A[in,k]*B[k,out])`), then adapter is no longer active.
   - Implementation strategy (to be confirmed during grounding/probe): F32 weight buffers can be merged via GEMM/scaled-add into the base buffer; BF16/F16 stored as ushort requires f32-accumulate + write-back (kernel). Must respect actual weight layout used by runners (prefill/decode/transpose variants: `Wq/WqPrefill/WqF32/WqScale` etc.).
   - **RED FLAG / DECISION (G1):** INT8/INT4 quantized base weights cannot be losslessly merged into quantized representation. Current runtime LoRA decode already rejects INT4 LoRA fusion (`NotSupportedException`). Options: (a) support merge only for f32/bf16/f16 (non-quantized) and fail loudly for INT8/INT4 quantized; (b) dequantize-merge-requantize (complex/lossy/risky); (c) reject merge when quantized. Need human decision on supported matrix for "merge" (especially INT8 where runtime LoRA apply is supported but merge is not obvious).

2. **Add `MergeLoadedAdapter()` (or equivalent) on runners** (`SilkQwenGpuRunner`, `SilkSmolLMGpuRunner`):
   - Requires a loaded adapter (loraRank > 0 / pairs present); no-op or clear error if none loaded.
   - For each layer/target with a loaded `LoraPair`, merge delta into the base weight buffer(s) that are actually used by inference (including transposed/prefill copies as required by the runner layout).
   - Release LoRA buffers / clear lora state after merge (same "merged means no adapter overhead" semantics as CPU).
   - Fail loudly for unsupported weight formats/layouts (no silent fallback).

3. **Expose session API**: add `MergeLoadedAdapter()` on `SilkQwenSession` and `SilkSmolLMSession` (delegate to runner). Keep `LoadAdapterBundle()`.

4. **Optionally add convenience `LoadAndMergeAdapterBundle(path)`** if it simplifies sample parity (or keep explicit load+merge sequence). Decide based on CPU workflow semantics.

### B. Wire `--merge-adapter --silk` to Silk-native path

1. **NivaraInference** (`samples/NivaraInference/Qwen.cs`, `Program.cs` SmolLM paths): replace CPU materialization workaround for supported Silk cases with native path: create/open Silk session with base tensors, `LoadAdapterBundle(mergeAdapterPath)`, `MergeLoadedAdapter()` (or equivalent). Keep validation; no silent fallback. Remove/avoid CPU model clone+MergeAllAdapters+Export for the Silk-merge path where native merge is supported; if unsupported format, fail loudly with actionable message.
2. **NivaraChat Qwen/SmolLM** (`samples/NivaraChat/Qwen/QwenMode.cs`, `samples/NivaraChat/SmolLM/SmollmMode.cs`): same. Remove "Materializing merged adapter... (CPU merge)..." workaround for native-supported cases. Keep explicit user-visible behavior; no silent fallback.
3. **NivaraFineTuning** (`samples/NivaraFineTuning/Program.cs`): confirm knob parity. Today it exposes `--adapter` (eval) but not `--merge-adapter` for ft-eval/ft-lora flows. Add/align only where semantically valid; ensure unsupported combos fail loudly. At minimum update validation/messages/docs to be consistent with the new contract.
4. **CLI help/SupportMatrix/docs strings**: update "CPU materialization" wording to native merge semantics (and keep explicit failure behavior where not supported). Update `tests/Nivara.Tests/Inference/SilkParityContractGateTests.cs` tokens/expectations in lockstep.

### C. Real-checkpoint parity/certification evidence

1. **Inference flow (Qwen/SmolLM):** add GPU-gated real-checkpoint test(s) that exercise `--adapter` (runtime) and `--merge-adapter` (native merge) on Silk sessions/runners and compare against CPU merged/runtime reference where feasible (logits/greedy token parity / argmax) for supported precisions. Mark `[Category("Gpu")]` and `[Explicit]` if real weights/long-running; keep synthetic CI-safe gates.
2. **Training/eval flow:** extend/record evidence for trainer load/save + ft-eval/ft-lora Silk paths (existing trainer parity tests + real-checkpoint smoke). Ensure no-weights/no-GPU CI remains clean.
3. **Evidence artifacts/docs:** stage evidence under `release/vCurrent/silk-parity-evidences/` (per AGENTS release staging rule) and update `docs/SILK-PARITY.md` row 44, `docs/SILK-PARITY-EVIDENCE.md`, `docs/LORA.md`, and sample READMEs/matrix text to match actual evidence/claim boundary. Do not overclaim release certification beyond evidence.

### D. Verification

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` (before commit/push).
- Targeted tests (ask before running): Silk Lora loader tests, Lora/adapter tests, Inference contract gate tests, NivaraChat arg tests, relevant GPU-gated tests where feasible.
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` when docs change (ask before running; note this is the docs gate).
- Manual/human-run real-checkpoint Silk commands as needed (GPU/OpenCL + local checkpoints) — capture under `release/vCurrent/`.

## Blast radius

- **Silk runtime (high):** `SilkQwenGpuRunner`, `SilkSmolLMGpuRunner`, `SilkQwenSession`, `SilkSmolLMSession` public API surface (new merge method) + internal weight-buffer mutation. Risk: wrong buffer/layout merged => silent wrong outputs.
- **Silk ops/launcher:** possible new merge kernel/launcher path; must not affect existing decode paths.
- **Samples/CLI contract:** NivaraInference, NivaraChat (Qwen/SmolLM), NivaraFineTuning arg/help/behavior; contract gate tests and READMEs.
- **Docs/evidence:** SILK-PARITY/LORA/QWEN/SMOLLM/evidence manifests.
- **No core AutoDiff behavior change intended** (CPU merge stays reference).

## Planned commits (subject to G1/G2)

1. `docs: plan issue #1862 Silk LoRA merge/runtime parity`
2. `feat: add Silk-native LoRA merge path for Qwen/SmolLM runners`
3. `feat: wire merge-adapter silk flows to native merge`
4. `test: add Silk LoRA merge/runtime parity coverage`
5. `docs: record #1862 evidence and parity contract updates` (if needed)
6. `docs: remove TODO.md — plan executed` (only after G2 passes)

## Verification steps

- [ ] Confirm branch `khurram/1862`.
- [ ] Ground with microsoft-learn + code-memory (G1) before implementation; escalate red flags.
- [ ] Build touched projects (`-c Release` as appropriate).
- [ ] Ask before running tests; run targeted suites.
- [ ] Run docs gate when docs change.
- [ ] Run whitespace format verification before push.
- [ ] G2 review (whole branch + against this TODO) before deleting TODO.

## Notes / constraints

- Do NOT push / do NOT open PR without confirmation (but user requested push+PR after implementation - confirm at that point).
- Do not use skills other than as instructed? (user said "do not use any skill" for checkout; now told to use iterative-work).
- No silent CPU fallback. No overclaim of release certification.
- Real-checkpoint evidence is device-specific/GPU-gated; CI must not require weights/GPU.
