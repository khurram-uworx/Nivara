# Plan: GGUF LoRA quantized-dtype support policy (#1797)

## Problem

#1787/#1796 added GGUF LoRA import+export for `Q4_0` and `Q8_0`. Every other quantized type fails fast, but the supported-set policy is implicit. The rejection message (`GgufLoraAdapterIO.DecodeTensor` / `GetBlockLayout`) names only the encountered type and the supported set; it gives no actionable remedy and does not distinguish K-quants/IQ-quants from repacked CPU-layout types. `docs/LORA.md` GGUF section lists the supported subset but has no type-id/layout table, no explicit "closed set / not planned" policy, and no repacked-layout case.

Issue: https://github.com/khurram-uworx/Nivara/issues/1797 (milestone 1.5.8)

## Grounding (G1)

- Code-memory (symbols/relationships): `Nivara.AI.GgufLoraAdapterIO.DecodeTensor` (`src/Nivara.Extensions/AI/GgufLoraAdapterIO.cs:568-579`) and `GetBlockLayout` (`591-599`) both throw the same `NotSupportedException`; `GetTensorByteLength` (`581-589`) delegates to `GetBlockLayout`. `ReadTensors` (`278-305`) is the read path. `GgmlType` enum (`src/Nivara.Extensions/AI/GgufReader.cs:204-215`) currently defines F32=0,F16=1,Q4_0=2,Q4_1=3,Q5_0=6,Q8_0=8,Q4_K=12,Q6_K=14,BF16=30 only. `GgufReader.ReadContainer` casts `uint` → `GgmlType` with no validation, so unknown IDs become unnamed enum values (numeric ToString).
- Scope boundary: `Nivara.AI.GgufTensorDecoder` (`src/Nivara.Extensions/AI/GgufTensorDecoder.cs`) is the model-weight decoder with a different/broader supported set and its own messages — out of scope; do not conflate.
- Official ggml type ids (grounded via ggml-org/ggml `include/ggml.h`): K-quants Q2_K=10,Q3_K=11,Q4_K=12,Q5_K=13,Q6_K=14,Q8_K=15; IQ 16-23,29; repacked layouts historically 31(Q4_0_4_4, removed from gguf files),32,33,36,37,38 (commented/removed) and also IQ4_NL_4_4/4_8/8_8; Q5_1=7,Q8_1=9. Issue names `Q4_0_4_4`, `Q4_0_8_8` as examples.
- .NET behavior: undefined enum values stringify as their numeric value — confirms current message is opaque for repacked IDs not in enum.
- No new/unstable .NET tensor API usage; no microsoft-learn .NET API question applies. Grounding is codebase + ggml spec.

## Decisions / red flags (for human awareness)

- Product decision follows issue recommendation: keep supported set closed at `Q4_0 + Q8_0` (plus existing float types F32/F16/BF16). K-quants/IQ-quants/repacked/other quantized remain unsupported and not planned for LoRA adapters.
- Repacked-layout IDs are mostly absent from our `GgmlType` enum (and some are commented out in upstream ggml). To produce a readable, actionable message I will (a) add the well-known missing ggml type IDs/names to the internal `GgmlType` enum (K-quants/Q8_1/Q5_1/IQ*/repacked layout names) so the type name is stable/readable, and (b) centralize message construction in one helper that classifies the type (repacked layout / K-quant / IQ-quant / other quantized / unknown) and gives the concrete remedy per issue. This is an internal enum extension only; no supported-set/decoding behavior changes.
- Repacked-layout remedy: name the unpacked equivalent (`Q4_0`) and state it is a CPU-packed runtime layout, not a storage type. (Covers Q4_0_4_4/Q4_0_4_8/Q4_0_8_8 and IQ4_NL repacked variants.)
- K/IQ remedy: "not supported and not planned for LoRA adapters; re-export/convert the adapter as q8_0 or q4_0 (or float F16/F32/BF16)". 
- No behavior change to accept/reject; message content becomes actionable. GgufTensorDecoder left untouched.

## Proposed changes

1. **`src/Nivara.Extensions/AI/GgufReader.cs` (`GgmlType` enum)**
   - Add missing well-known ggml type members for classification/name stability: `Q5_1=7, Q8_1=9, Q2_K=10, Q3_K=11, Q5_K=13, Q8_K=15, IQ2_XXS=16, IQ2_XS=17, IQ3_XXS=18, IQ1_S=19, IQ4_NL=20, IQ3_S=21, IQ2_S=22, IQ4_XS=23, IQ1_M=29, Q4_0_4_4=31, Q4_0_4_8=32, Q4_0_8_8=33, TQ1_0=34, TQ2_0=35, IQ4_NL_4_4=36, IQ4_NL_4_8=37, IQ4_NL_8_8=38` (values per ggml.h). No decoding support added.
2. **`src/Nivara.Extensions/AI/GgufLoraAdapterIO.cs`**
   - Add `static string UnsupportedTensorTypeMessage(GgmlType type, string source, string tensorName)` (or similar) that:
     - identifies repacked CPU layouts (the *_4_4/_4_8/_8_8 repacked IDs / names) -> message names type and says "CPU-packed runtime layout, not a storage type; use Q4_0 (or re-export as q8_0/q4_0/float)".
     - identifies K-quants (Q*_K/Q8_K) and IQ-quants/TQ quants -> "unsupported and not planned for LoRA adapters (quantizing small rank×dim adapter tensors buys little and costs fidelity); re-export/convert the adapter as q8_0 or q4_0, or use F16/F32/BF16."
     - otherwise -> actionable generic unsupported-quantized message with supported set + remedy to re-export as q8_0/q4_0/float.
   - Replace duplicated default arms in `DecodeTensor` and `GetBlockLayout` with the helper. Keep `GetTensorByteLength` block-alignment message as-is.
3. **`docs/LORA.md` (GGUF LoRA adapter interop section, ~line 293)**
   - Add explicit "Supported GGUF tensor dtypes (closed set)" table: type id, block layout, support status, reason.
   - State explicitly what is not supported and why (K-quants/IQ-quants/TQ not planned; repacked layouts are runtime packing, not storage; others rejected).
   - Update fail-fast bullet to say the error names an actionable next step.
4. **`tests/Nivara.Tests/AutoDiff/GgufLoraAdapterIOTests.cs`**
   - Tighten `Load_RejectsQuantizedTensorType` (Q4_1) to assert actionable remedy text (still contains "unsupported type").
   - Add `Load_RejectsKQuantTensorType_WithActionableMessage` (use Q4_K id 12, already in enum) asserting fail-fast NotSupportedException and message contains "not planned" / "q8_0" (actionable remedy) and type name.
   - Add `Load_RejectsRepackedLayoutTensorType_WithActionableMessage` (use Q4_0_8_8 id 33 / Q4_0_4_4 id 31) asserting fail-fast and message names repacked/runtime layout and points to `Q4_0`.
   - Add uint constants for needed ids.

## Blast radius

- `src/Nivara.Extensions/AI/GgufReader.cs` — internal enum only; additive members. No behavior change.
- `src/Nivara.Extensions/AI/GgufLoraAdapterIO.cs` — message text only for unsupported-type paths; no decode/encode/accept behavior changes. Same exception type (`NotSupportedException`).
- `docs/LORA.md` — documentation only.
- `tests/Nivara.Tests/AutoDiff/GgufLoraAdapterIOTests.cs` — test additions/tightening only.
- No public API shape change, no storage/engine/autodiff/kernel changes. No `GgufTensorDecoder` / model-weight GGUF path changes.
- Downstream callers of LoRA unsupported-type path: none (throws). Existing tests asserting `Contains("unsupported type")` remain compatible.

## Verification

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` (before push).
- Targeted tests (ask before running): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~GgufLoraAdapterIOTests|FullyQualifiedName~GgufLoraAdapterReferenceInteropTests|FullyQualifiedName~LoraAdapterIOAutoLoadTests"` 
- Docs namespace (because docs changed): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`
- Confirm DocsCoveragePins: expect NO movement (existing doc edited, no new docs file, no new `File.cs:NN` citation). Record arithmetic.

## Planned commits

1. `docs: plan GGUF LoRA dtype support policy (#1797)`
2. `docs: document GGUF LoRA dtype support policy` (docs/LORA.md table + policy text)
3. `fix: make GGUF LoRA unsupported dtype errors actionable` (enum members + centralized message + tests)

(Commits 2/3 may be split/merged to keep one logical change per commit; final layout decided during execution.)

## GitHub issues log

- (none yet)

Reminder: as each task executes, if deferred work or a concern is found outside this plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record its number here. Do not rely on memory.
