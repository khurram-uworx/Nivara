# TODO: #416 CPU-side INT8 block-quantized decode gaps

## Problem

Issue #416 ("INT8 block-quantized Qwen weights (llama.cpp-style Q8)") is framed as blocked on integer tensors in AutoDiff. The codebase already took the narrower/correct direction (quantized-weight carrier + specialized kernels, not integer AutoDiff tensors): `SilkInt8Block32 v1` (`Int8Block32Weight/Quantizer/Kernels`) exists in core, Silk uses it (#1469, closed), and the CPU Qwen/Llama decode path is already wired (`LlamaForCausalLM.QuantizeWeightsToInt8()`, `*ProjInt8` in `LlamaDecoderBlock`/`LlamaCausalAttention`, `EmbedInt8` LM-head path, `NIVARA_QUANT_INT8` opt-in via `Qwen.MaybeQuantizeToInt8()` in NivaraInference).

CPU-side gaps to fill (per user request, "fill CPU side gaps and call it a day"):

- No model-level CPU parity test proving `QuantizeWeightsToInt8()` wires the INT8 decode/prefill path and keeps logits close to the F32 reference.
- `LlamaForCausalLM.QuantizeLinear/QuantizeEmbedding` BF16 branch manually widens BF16->F32 then calls `QuantizeFromCheckpoint`; `Int8Block32Quantizer.QuantizeFromBf16` already exists (same format, single source of truth) but is unused here.

Out of scope (not doing): changing #416 issue text/acceptance, adding integer tensors to AutoDiff, real-checkpoint benchmark capture (requires model files/human-run bench), GGUF/Q4, new public API surface.

## Grounding (G1)

- Code-memory MCP (`sql_query`) confirmed symbols/wiring:
  - `src/Nivara/AutoDiff/Nn/Int8Block32Weight.cs`, `Int8Block32Quantizer.cs`, `Int8Block32Kernels.cs` (format `SilkInt8Block32 v1`, block=32, symmetric, F32 scale).
  - `samples/Nivara.Samples/LlamaForCausalLM.cs::QuantizeWeightsToInt8/QuantizeLinear/QuantizeEmbedding/EmbedInt8` and fused decode/prefill LM-head Int8 path.
  - `src/Nivara/AutoDiff/Nn/LlamaDecoderBlock.cs` / `LlamaCausalAttention.cs` use `*ProjInt8` when `TModel==float`, weight present, no adapter, and `!GradientUtils.IsGradEnabled`.
  - `samples/NivaraInference/Qwen.cs::IsInt8Env/MaybeQuantizeToInt8` and call sites in NivaraInference.
- No new .NET/BCL/unstable API. `BFloat16`->float conversion and `MemoryMarshal.Cast` already used in this codebase; `Int8Block32Quantizer.QuantizeFromBf16(ReadOnlySpan<ushort>,...)` is existing internal API.
- microsoft-learn MCP grounding: not required for this change (no new Tensor/Vector/BCL API usage; reuses existing in-repo pattern). Confirmed by inspecting existing implementation.
- Direction matches #416 comment / #1469: quantized weight carrier + specialized kernel, not integer AutoDiff tensors.

## Blast radius

- `samples/Nivara.Samples/LlamaForCausalLM.cs` — small refactor in BF16 quantize branches only (behavior-preserving; same quantizer/format). Affects CPU INT8 quantization for BF16-stored models.
- `tests/Nivara.Tests/AutoDiff/Int8Block32KernelsTests.cs` (or adjacent new test) — adds model-level CPU parity coverage. No production behavior change.
- No public API changes, no `PublicAPI.Unshipped.txt` change, no docs citation/count changes expected.
- Existing tests covering area: `Int8Block32KernelsTests`, Qwen/SmolLM inference tests (real-model gated), Silk INT8 tests. Risk is low and localized.

## Proposed changes

1. **Refactor BF16 quantize branches** in `LlamaForCausalLM.QuantizeLinear/QuantizeEmbedding` to use `Int8Block32Quantizer.QuantizeFromBf16` on the BF16 bit pattern span (cast via `MemoryMarshal.Cast<TWeight, ushort>` when `TWeight==BFloat16`), removing manual float[] widening loop. Keeps behavior/format identical (QuantizeFromBf16 delegates to same path).
2. **Add synthetic model-level parity test** (Nivara.Tests, references Nivara.Samples) constructing a tiny `LlamaForCausalLM<float,float>` with random-but-deterministic weights (or default init), running a short prompt through fused prefill+decode to collect logits, then calling `QuantizeWeightsToInt8()` and repeating; assert logits are within a bounded tolerance (quantization error) and that projection/embedding Int8 weights are non-null. Also assert decode path still runs (no exception) and argmax/top token remains stable or logits close.

## Verification

- `dotnet build Nivara.slnx -c Release` (after code changes).
- Targeted tests (ask before running): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Int8Block32"`.
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` before committing/pushing.
- Broader Qwen/SmolLM tests only if needed (real-model gated; may skip on this machine).

## Planned commits

1. `docs: plan #416 CPU INT8 decode gaps in TODO.md`
2. `test: cover CPU INT8 quantized Llama decode parity`
3. `refactor: reuse Int8Block32Quantizer BF16 path in Llama quantization` (or combined with test if tiny; keep logical)
4. `docs: remove TODO.md — plan executed`

(Commit 2/3 may be ordered so test exists around the change; both are small.)

## GitHub issues log

- [ ] #416 — CPU-side INT8 block-quantized Qwen decode gaps (this work). Existing issue; no duplicate created.
- [ ] Note: #416 acceptance text mentions "integer tensors in AutoDiff prerequisite" which is stale relative to implemented direction (#1469 / Int8Block32 carrier). Not creating a new issue; will note in PR.
