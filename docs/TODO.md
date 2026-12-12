# TODO: Issue #1787 — GGUF LoRA adapter quantized tensor first slice (Q4_0 + Q8_0)

## Problem

GitHub issue #1787 (khurram-uworx/Nivara, open, milestone Nice-to-Haves): "GGUF LoRA adapter: support
INT8 quantized tensors (Q8_0 first slice)".

`Nivara.AI.GgufLoraAdapterIO` (`src/Nivara.Extensions/AI/GgufLoraAdapterIO.cs`) imports/exports GGUF LoRA
adapter tensors only for `F32`/`F16`/`BF16`:

- `DecodeTensor` / `GgmlTypeSize` throw `NotSupportedException` ("Supported tensor types: F32, F16, BF16
  (no quantized types)").
- `GgufLoraWeightDType` only has `Float32`/`Float16`/`BFloat16`.
- `ReadTensors` assumes scalar element size (`elementCount * typeSize`), which is wrong for block types.

Nivara now has INT4 support in the model/runtime path (`Int4Block32Quantizer` / `SilkInt4Block32 v1`,
Silk INT4 kernels). That format is **not** GGUF Q4_0 — GGUF uses its own block layout/packing, so the
adapter slice must implement GGUF-native Q4_0 (and the sibling Q8_0 from #1787) block codecs.

User direction: land **both Q4_0 and Q8_0** in this first slice.

## Grounding / evidence (G1)

GGUF block facts confirmed against ggml (`ggml-quants.c`) and tensref (ggml type table):

- `Q4_0` = type id **2**, block **32 elements / 18 bytes**: `f16 d` + `uint8 qs[16]`.
  - Decode: `x[j] = ((qs[j] & 0x0F) - 8) * d`, `x[j+16] = ((qs[j] >> 4) - 8) * d`.
  - Encode (reference `quantize_row_q4_0_ref`): `max` = signed value with max abs; `d = max / -8`;
    `id = d ? 1/d : 0`; `q = min(15, (int8)(x*id + 8.5))`; low nibble = element j, high nibble = element j+16.
    `d` stored as fp16.
- `Q8_0` = type id **8**, block **32 elements / 34 bytes**: `f16 d` + `int8 qs[32]`.
  - Decode: `x[j] = qs[j] * d`.
  - Encode (reference `quantize_row_q8_0_ref`): `d = amax / 127`; `q = roundf(x/d)`; `d` stored as fp16.
- GGUF constraint: `ne[0] % block_elements == 0` (GGUF-012); byte count = `prod(ne) / 32 * block_bytes`.

Code-memory navigation: `Nivara.AI.GgufLoraAdapterIO` (Save/WriteCore/BuildTensorSpecs/EncodeTensor/
DecodeTensor/GgmlTypeSize/ReadTensors/BuildSlots), `Nivara.AI.GgufLoraWeightDType`, private `GgmlType`
enum; tests `Nivara.Tests.AutoDiff.GgufLoraAdapterIOTests` (includes `Load_RejectsQuantizedTensorType`
which currently uses Q4_0 type id 2 as its "unsupported quantized" example and must be re-pointed at a
still-unsupported type).

Blast radius:

- `src/Nivara.Extensions/AI/GgufLoraAdapterIO.cs` — block-aware byte sizing, Q4_0/Q8_0 decode + encode,
  class/method XML docs. No signature changes to `Load`/`Save`.
- `src/Nivara.Extensions/AI/GgufLoraWeightDType.cs` — add `Q4_0`, `Q8_0` enum members (public API addition).
- `src/Nivara.Extensions/PublicAPI.Unshipped.txt` — add the two enum members (public API gate).
- `tests/Nivara.Tests/AutoDiff/GgufLoraAdapterIOTests.cs` — adjust unsupported-type case, add Q4_0/Q8_0
  golden + round-trip + alignment tests.
- `docs/LORA.md` — add a GGUF LoRA interop subsection (no `File.cs:NN` / `docs/x.md` citations unless pins
  are revised).
- `tests/Nivara.Tests/Docs/DocsCoveragePins.cs` — revise **only if** the docs change moves a pinned count.

Non-goals (fail fast, unchanged): Q4_1/Q5_0/Q5_1/Q8_1, K-quants, IQ-quants, MXFP4/NVFP4/TQ/Q1/Q2, non-2D
tensors, non-Llama target names, quantized metadata. Import dequantizes to float32 slots; export quantizes
from float32 slots; canonical Nivara adapter semantics unchanged.

## Proposed changes

1. **Block-aware sizing + decode (`GgufLoraAdapterIO`)**
   - `GgmlType`: add `Q4_0 = 2`, `Q8_0 = 8`.
   - Replace `GgmlTypeSize` with a block descriptor (elements per block, bytes per block) and a
     `GetTensorByteLength` that validates `ne0 % blockElements == 0` and computes
     `ne0*ne1/blockElements*blockBytes`. Keep a clear unsupported-type error naming the type.
   - `ReadTensors`: use the block-aware length; keep truncation/out-of-bounds checks.
   - `DecodeTensor`: add `ReadQ4_0` / `ReadQ8_0` producing float32 in GGUF logical order (same order the
     F32 path produces before transposition), so `BuildSlots` transpose/shape/target/alpha validation is
     reused unchanged.

2. **Encode (`GgufLoraAdapterIO`)**
   - `GgufLoraWeightDType`: add `Q4_0`, `Q8_0`.
   - `EncodeTensor`: add `QuantizeQ4_0` / `QuantizeQ8_0` implementing the ggml reference logic above
     (fp16 `d` via `BinaryPrimitives.WriteHalfLittleEndian`), returning the GGUF type + block bytes.
   - `BuildTensorSpecs`: for quantized dtypes, validate `ne0 % 32 == 0` on both `lora_a` (ne0 =
     inFeatures) and `lora_b` (ne0 = rank); throw a clear "requires dimension multiple of 32" error.
   - Skip the int8 quantization-range clamp issue: Q4_0 nibbles are unsigned 0..15 by construction.

3. **Docs**
   - `docs/LORA.md`: new "GGUF LoRA adapter interop" subsection — supported dtypes (F32/F16/BF16/Q4_0/Q8_0),
     quantized block-alignment constraint (dims multiple of 32), lossy nature + loss semantics, fail-fast
     for other quantized types, import dequantizes / export quantizes.
   - Update `GgufLoraAdapterIO` / `GgufLoraWeightDType` XML remarks that currently say quantized types are
     unsupported.

4. **Tests (`GgufLoraAdapterIOTests`)**
   - Re-point `Load_RejectsQuantizedTensorType` at a still-unsupported type (e.g. Q4_1 = 3).
   - Q4_0 golden import: hand-crafted raw q4_0 blocks in a minimal GGUF with ne0 multiple of 32; assert
     dequantized values match `((nibble - 8) * d)` exactly.
   - Q8_0 golden import: `qs * d` exactly.
   - Export round-trip (both dtypes): save → load → metadata/rank/alpha/targets/slot mapping identical;
     tensor values within the format's quantization bound (compute bound from block scale, no loose
     epsilon: Q4_0 max error per element <= 0.5*|d| + fp16-scale rounding, assert <= 2*|d|; Q8_0 <= 0.5*|d|).
   - Alignment rejection: quantized export with rank 16 (ne0 of lora_b = 16) fails with the multiple-of-32
     error; quantized import with ne0 not multiple of 32 fails with a clear error.

## Verification

- `dotnet build Nivara.slnx -c Release` (targeted projects acceptable)
- Targeted tests (ask-before-tests rule already satisfied by user instruction to test):
  `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~GgufLoraAdapterIO"`
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` before push.
- If `docs/LORA.md` changes move a pin: re-measure and revise `DocsCoveragePins` with the arithmetic
  documented in the same change; otherwise no pin change.

## Planned commits

1. `docs: plan issue #1787 GGUF LoRA Q4_0/Q8_0 first slice in TODO.md`
2. `feat(gguf): accept Q4_0/Q8_0 LoRA tensors on import`
3. `feat(gguf): export LoRA tensors as Q4_0/Q8_0`
4. `test(gguf): cover Q4_0/Q8_0 golden, round-trip and alignment rules`
5. `docs: document supported GGUF LoRA tensor dtypes`
6. (only if required) `test(docs): revise DocsCoveragePins after LORA.md change`
7. `docs: remove TODO.md — plan executed`

## GitHub issues log

- [ ] #1787 — GGUF LoRA adapter quantized tensor support (this task; Q4_0 + Q8_0 first slice)
