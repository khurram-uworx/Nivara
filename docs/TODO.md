# Issue #2044: Remaining INT4/INT8 parity gaps

## GitHub issues log

- [ ] (none yet — create immediately if deferred work/concern is found during execution)

## Problem

Issue #2044 tracks remaining INT4/INT8 parity gaps after recent INT4 work. Gaps are in tests and small API/surface areas (not kernel strategy). Intentional constraints must remain: INT4 is Silk-only where already specified (no CPU INT4), and INT4 FT/LoRA rejection remains.

Acceptance criteria from issue:
1. Each remaining supported INT8 path has an INT4 equivalent test or an explicit documented/encoded reason why it is intentionally unsupported.
2. Silk INT4 LoRA decode fusion coverage includes gate+up+down case parity with INT8.
3. Quantizer/helper API asymmetry is resolved (or explicitly documented as intentional with a narrow rationale).
4. No change to intentional INT4 scope constraints (e.g. CPU INT4 rejection where product requires Silk).

## Grounding / evidence (code-memory MCP + source)

Code-memory MCP (`sql_query`, symbol lookups) used to map symbols/relationships.

- `Nivara.Silk.SilkInt4Quantizer` (`src/Nivara.Extensions/Silk/SilkInt4Quantizer.cs:10-51`): has `Quantize`, `QuantizeFromCheckpoint`, `QuantizeFromBf16`, `Dequantize`, `Upload`, `UploadWidened<T>`.
- `Nivara.Silk.SilkInt8Quantizer` (`src/Nivara.Extensions/Silk/SilkInt8Quantizer.cs:10-22`): has only `Quantize`, `QuantizeFromCheckpoint`, `QuantizeFromBf16`, `BlockSize`.
- INT4 `Upload/UploadWidened` are used by SmolLM/Qwen GPU runners (`SilkSmolLMGpuRunner*.cs`, `SilkQwenGpuRunner*.cs`); INT8 runner paths quantize/upload manually (no helper). Core quantizers both have `Dequantize` (`Int4Block32Quantizer.Dequantize`, `Int8Block32Quantizer.Dequantize`).
- `LlamaForCausalLM` private helpers: `QuantizeLinear`/`QuantizeEmbedding` (INT8, `:687/:710`) vs `QuantizeLinearInt4`/`QuantizeEmbeddingInt4` (`:732/:754`); public `QuantizeWeightsToInt8/Int4` already symmetric.
- LoRA decode fusion tests (`tests/Nivara.Tests/Gpu/SilkLoraDecodeFusionParityTests.cs`): INT8 has `MlpBlock_Int8GateUpDownLora_MatchesUnfusedReference` (`:601`, `[TestCase(false/true)]`) and down-only/oProj; INT4 has down-only (`:809`) and oProj (`:748`) but no gate+up+down MLP.
- CLI smoke (`tests/Nivara.Tests/Gpu/SilkCliParitySmokeTests.cs`): INT8 has SmolLM/Qwen synthetic CPU+Silk benchmark smokes (`:373/:380/:428/:435`); INT4 has only `SmolLM_Cpu_Int4_Rejected` (`:503`). No positive Silk INT4 synthetic smoke; no Qwen CPU INT4 rejected smoke.
- Synthetic parity (`SilkSmolLMParityTests.cs`/`SilkQwenParityTests.cs`): INT8 env-opt-in finite-output tests exist (`:176/:136`) using `NIVARA_QUANT_INT8`. No `NIVARA_QUANT_INT4` env var exists in src/tests; INT4 is selected via quantization config/CLI, so no env-opt-in parity test is applicable (mechanism absent by design).
- Real checkpoint parity (`SilkSmolLMRealCheckpointParityTests.cs`/`SilkQwenRealCheckpointParityTests.cs`): F32+INT4 and F32+INT8 greedy+prefill exist; BF16+INT8 greedy+prefill exists; BF16+INT4 missing. SmolLM header comment already claims INT8/INT4 opt-in coverage (`:13`) — coverage/comment drift.
- Intentional unsupported (must remain): CPU INT4 rejected (`SmolLM_Cpu_Int4_Rejected`, `InferenceCliArgumentTests.Quantization_Int4_WithoutSilk_Rejected`, `QuantizationKnobTests.ValidateInferenceCpuQuantization_Int4_Throws`); INT4 FT/LoRA rejected (`FineTuningCliArgumentTests.Quantization_Int4_FtLora_Rejected`, `QuantizationKnobTests.ValidateFineTuningScope_Int4_Throws`).

## Blast radius

- `src/Nivara.Extensions/Silk/SilkInt8Quantizer.cs` (internal static helper; additive API only): low risk, no existing callers affected.
- `src/Nivara/AutoDiff/Nn/LlamaForCausalLM.cs` (private helper method names only): zero external blast radius.
- Tests only (new/extended): `tests/Nivara.Tests/Gpu/SilkLoraDecodeFusionParityTests.cs`, `tests/Nivara.Tests/Gpu/SilkCliParitySmokeTests.cs`, `tests/Nivara.Tests/SmolLM/SilkSmolLMRealCheckpointParityTests.cs`, `tests/Nivara.Tests/Qwen/SilkQwenRealCheckpointParityTests.cs`, and a small new/extended test for quantizer helper parity (Silk tests project area).
- No public API changes, no package validation baseline impact expected, no docs/citation changes expected (DocsCoveragePins likely unchanged unless docs touched).

## Proposed changes

1. **Quantizer helper parity (AC3)**
   - Add `Dequantize(ReadOnlySpan<sbyte> weights, ReadOnlySpan<float> scales, int inDim, int outDim)` to `SilkInt8Quantizer` delegating to `Int8Block32Quantizer.Dequantize`.
   - Add `Upload(SilkRuntime runtime, ReadOnlySpan<float> transposed, int inDim)` and `UploadWidened<T>(...)` to `SilkInt8Quantizer`, mirroring INT4 shape/behavior but using INT8 quantized format (sbyte packed, block-32) and returning packed+scale+dequantized handles as appropriate for parity.
   - Rationale: additive symmetry with INT4 helper surface; no runner refactor required; keeps INT4's existing API intact.
   - Add focused tests covering INT8 `Dequantize`/`Upload`/`UploadWidened` parity (and ensure INT4 helpers remain covered by existing usage/tests; add direct test if missing).

2. **Llama naming asymmetry (issue item 2)**
   - Rename private `QuantizeLinear` -> `QuantizeLinearInt8` and `QuantizeEmbedding` -> `QuantizeEmbeddingInt8` in `LlamaForCausalLM.cs`, update the two call sites in `QuantizeWeightsToInt8()`. Internal-only, no API churn.

3. **INT4 LoRA decode fusion gate+up+down parity (AC2)**
   - Add `MlpBlock_Int4GateUpDownLora_MatchesUnfusedReference(bool useSubgroupSwiGlu)` to `SilkLoraDecodeFusionParityTests.cs`, mirroring the INT8 gate+up+down test structure but using INT4 quantization (`SilkInt4Quantizer.Quantize`, packed byte->sbyte upload) and `Int4Gemm`/`int4Weights: true`.

4. **Silk CLI/smoke parity (issue item 4, AC1/AC4)**
   - Add positive Silk INT4 synthetic smokes: `SmolLM_Synthetic_Silk_Benchmark_Int4_Smoke` and `Qwen_Synthetic_Silk_Benchmark_Int4_Smoke` (CLI `--quantization int4 --silk ...`, synthetic weights, expect `tok/s`).
   - Add `Qwen_Cpu_Int4_Rejected` smoke mirroring SmolLM CPU INT4 rejection (keeps intentional "no CPU INT4" constraint explicit for Qwen too).
   - Do NOT add CPU INT4 positive smokes or INT4 env-opt-in synthetic tests (no `NIVARA_QUANT_INT4` mechanism; CPU INT4 intentionally unsupported).

5. **Real-checkpoint BF16+INT4 parity (audit, AC1)**
   - Add `RealCheckpoint_Bf16_Int4_GreedyDecode_CpuMatchesSilk` and `RealCheckpoint_Bf16_Int4_PrefillLogits_CpuMatchesSilk` for both `SilkSmolLMRealCheckpointParityTests` and `SilkQwenRealCheckpointParityTests`, mirroring BF16+INT8 structure but with `QuantizeWeightsToInt4()` / `SilkWeightQuantization.Int4Block32`.
   - Update stale SmolLM header comment only if needed (keep accurate).

6. **Audit/document intentional non-parity (AC1/AC4)**
   - Confirm no other supported INT8 path lacks INT4 equivalent. Explicitly keep: CPU INT4 rejected; INT4 FT/LoRA rejected; no INT4 env-opt-in knob (CLI/config only); classifier/GGUF INT8-specific cases only where INT4 not a supported surface.
   - Record any intentional non-parity decisions in test names/messages/comments where it helps future audits.

## Verification

- Ask before running any `dotnet test`.
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` before commits/push.
- Targeted tests (Release): new/affected tests only (LoRA decode fusion INT4 test, smoke tests that are fast to filter/compile-check where possible, real-checkpoint BF16+INT4 tests are GPU/real-checkpoint gated — compile + run targeted non-GPU where possible; GPU/real-checkpoint tests rely on existing env/skip guards).
- Build: `dotnet build Nivara.slnx -c Release`.
- If docs touched: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`.
- No full suite without confirmation.

## Planned commits

1. `docs: plan INT4/INT8 parity gap closure for #2044`
2. `feat: align Silk INT8 quantizer helper surface with INT4`
3. `test: add INT4 LoRA decode fusion gate+up+down parity coverage`
4. `test: add Silk INT4 smoke and BF16 real-checkpoint parity coverage`
5. `refactor: align Llama INT8 quantization helper naming` (if kept separate/small)
6. `docs: remove TODO.md — plan executed` (only after G2 reviews clear)

(Commits may be combined/split to keep one logical change per commit.)

## G2 review checklist (before deleting TODO)

- (a) Branch-as-a-whole: each issue acceptance criterion met; no unrelated changes; tests pin intended parity/constraints; CPU-INT4 and FT-LoRA-INT4 rejection unchanged.
- (b) Against this plan: every item done or explicitly documented as intentional; DocsCoveragePins revised only if docs/citations changed; no stale TODO remains.

Reminder: as each task executes, if deferred work or a concern is found outside this plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record it in the GitHub issues log above.
