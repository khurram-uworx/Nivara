# TODO — #1815 Qwen Q4_K_M: Silk Q4_K weight storage and runner plumbing

## Problem / goal

Issue #1815: represent native Q4_K weights on device and plumb explicit selection through Qwen Silk session/runner. D1: native Q4_K dequant-in-kernel on Silk target (not dequant-to-F32 at load). Task 5 is storage/metadata/plumbing/selection only; kernel execution is #1816.

## Planned changes

1. **Plan + grounding (G1)**
   - Code-memory: confirmed `SilkWeightQuantization` enum (public), `SilkQwenSession` ctors/Open overloads, `SilkQwenGpuRunner` int8/int4 bool-flag plumbing + `LayerWeights` upload/Prefill/dispatch, `SilkLauncher` Int4/Int8 methods, `GgufTensorDecoder`/`GgufTensorInfo` raw-byte access.
   - Microsoft-learn: not needed for new BCL/Tensor APIs (no new .NET API usage); public API change rules apply (enum/additions).
   - Blast radius: `SilkWeightQuantization.cs` (public enum add), `SilkQwenSession.cs` (new public ctor/Open overloads), `SilkQwenGpuRunner.cs` (new internal plumbing + Q4K storage fields/validation/dispatch guards), `SilkLauncher.cs` (Q4K guard/NotSupported execution stubs only if needed), `samples/NivaraInference/Program.cs`+`Qwen.cs` (explicit selection plumbing; keep `--gguf --silk` rejected clearly until #1816 kernels), PublicAPI files/pack validation for Extensions.
   - Decisions (explicit):
     - D1 honored: Q4_K tensors are carried as raw GGUF super-block bytes (not dequantized-to-F32 then requantized). Non-Q4_K tensors present in mixed artifacts (F32 norms/biases; Q8_0/Q5_0/Q6_K if selected) are handled explicitly: F32 uploaded as F32; quantized non-Q4_K weights may be dequantized to F32 for device upload in this mixed mode only when explicitly requested? (see below)
     - Practical mixed-artifact decision: add a GGUF-backed runner/session constructor that takes mapped GGUF raw tensors (`GgufTensorInfo + raw bytes`) and `SilkWeightQuantization.Q4K`. For tensors with `GgmlType.Q4_K` store native packed bytes. For `GgmlType.F32` upload as F32. For other quantized types in artifact, dequantize to F32 at upload (explicit, named) to support mixed Qwen2.5 Q4_K_M artifact (which contains Q5_0/Q6_K/Q8_0/F32); this preserves native Q4_K for Q4_K tensors and avoids silent fallback. Execution of Q4_K projections throws clear NotSupportedException until #1816 kernels.
     - `NIVARA_QUANT_INT8` env promotion remains `None -> Int8Block32` only (no Q4K coercion).
     - `--gguf --silk` remains explicit clear error until #1816/Task 7 wiring proves kernels; CLI plumbing may only expose explicit selection that fails clearly.

2. **Public quantization enum + API surface**
   - Add `SilkWeightQuantization.Q4K` (explicit GGUF Q4_K super-blocks).
   - Update Extensions PublicAPI shipped/unshipped as needed.

3. **Raw GGUF tensor carrier + session/runner construction**
   - Add internal carrier (name/info/raw bytes/shape) or use existing `GgufTensorInfo` + raw bytes dictionary.
   - Add `SilkQwenSession` ctor/Open overload accepting GGUF raw tensors + `SilkWeightQuantization.Q4K` (explicit).
   - Add `SilkQwenGpuRunner` ctor for GGUF raw tensors; validate selection/compatibility.

4. **Runner storage/upload plumbing**
   - Add Q4K fields/buffers in `LayerWeights` (packed Q4_K bytes buffer; numSuperBlocks/rowStride metadata). Keep F32 prefill buffer for prefill path (explicit, same pattern as int4/int8).
   - Upload Q4_K raw blocks directly (no F32 requantize). Upload F32 tensors normally. For mixed non-Q4_K quantized tensors, dequantize via `GgufTensorDecoder` to F32 for upload (explicit mixed-artifact support).
   - Add clear validation errors for unsupported combinations (wrong type for selected mode, bad byte length, missing tensor).

5. **Execution guards (no silent fallback)**
   - Q4K dispatch points (Gemm/Gemv/RmsNormGemmV/LmHead/fused paths) throw clear `NotSupportedException("... #1816 ...")` when Q4K weights are selected.
   - Existing int4/int8/f16/bf16/f32 paths unchanged.

6. **CLI explicit plumbing**
   - Keep `--gguf --silk` rejected clearly; update message to mention Q4K storage plumbing landed but kernels pending #1816 / use CPU path. No silent fallback.

7. **Tests**
   - Selection/validation tests: can construct session/runner Q4K-backed from synthetic GGUF raw tensors (construction/upload succeeds); unsupported combos fail clearly.
   - Mixed-artifact case: Q4_K + F32 tensors accepted.
   - Existing Silk Qwen tests still pass (targeted).
   - Pack validation/PublicAPI updated.

8. **G2 review + cleanup**
   - Review whole branch vs TODO.
   - Confirm no DocsCoveragePins update required (no docs files/citations/ADR changes expected).
   - Remove TODO after G2 clears.

## Blast radius

- `src/Nivara.Extensions/Silk/SilkWeightQuantization.cs` (public enum)
- `src/Nivara.Extensions/Silk/SilkQwenSession.cs` (public ctors/Open overloads)
- `src/Nivara.Extensions/Silk/SilkQwenGpuRunner.cs` (core plumbing)
- `src/Nivara.Extensions/Silk/SilkLauncher.cs` / maybe kernels names only if needed
- `src/Nivara.Extensions/PublicAPI.Unshipped.txt` (or shipped) per analyzer
- `samples/NivaraInference/Program.cs` (message/guard only)
- tests: Silk Qwen tests / new Q4K plumbing tests

## Verification

- `dotnet build Nivara.slnx -c Release` (or targeted projects)
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- Targeted tests (ask before running): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkQwen|FullyQualifiedName~Gguf"`
- Pack validation for Extensions if public API changed: `dotnet pack src/Nivara.Extensions/Nivara.Extensions.csproj -c Release --no-build -o artifacts/packages -p:PackageVersion=0.0.0-ci`

## Planned commits

1. `docs: plan #1815 Silk Q4_K storage and runner plumbing`
2. `feat: add Silk Q4_K quantization selection and GGUF raw tensor plumbing`
3. `test: cover Silk Q4_K construction guards and regressions`
4. `docs: remove TODO.md — plan executed`

## GitHub issues log

- [ ] #1815 — Silk Q4_K weight storage and runner plumbing (this task)
- [ ] #1816 — Q4_K GEMV/GEMM kernels + parity (next; execution guard points here)

Reminder: as each task executes, if deferred work or a concern is found outside this plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record its number here.
