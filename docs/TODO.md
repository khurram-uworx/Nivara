# Follow-up on #2045 — INT4 LoRA block count and SmolLM fused LoRA dispatch

Branch: `khurram/2045`. Update existing PR #2054. Do not open a new issue. Do not flip SmolLM `useSubgroupSwiGlu`.

## GitHub issues log

- [x] #2045 — subgroup fused kernels (landed on this branch).
- No new issue. The human asked to fix the remaining gaps here instead of filing them.

## Problem

Two gaps on the INT4 LoRA decode path:

1. `TryRmsNormGemvQkvRope` in `SilkQwenGpuRunner` and `SilkSmolLMGpuRunner`, when LoRA is active, computes `baseNumBlocks` from `SilkInt8Quantizer.BlockSize` even if `int4Weights` is set. `MlpBlock` and `DecodeOproj` already select the active format. Both constants are 32 today, so the count matches, but the symbol is the wrong format. The same borrowed constant is passed into `PrefillGemm` at every LoRA-capable prefill site. No-LoRA INT4 prefill ignores `numBlocks` and uses the dequantized copy. LoRA-active prefill and the LoRA-active RoPE path pass it into the packed INT4 GEMM.

2. `SilkSmolLMGpuRunner.GemmWithLora` calls `SilkLoraDecodeOps.GemmWithLora` without `int4Weights`. The parameter defaults to false. For decode (`rows == 1`, rank `<= 64`) that selects `GemmGemvLora` (F32) instead of `GemmGemvLoraInt4`, so packed INT4 bytes are read as floats. Qwen already passes the flag. This is the live failure on the LoRA-active RoPE path, which calls `GemmWithLora`.

## Proposed changes

- Add a private `QuantNumBlocks(int cols)` on each runner:

```csharp
int QuantNumBlocks(int cols)
{
    int blockSize = int4Weights ? SilkInt4Quantizer.BlockSize : SilkInt8Quantizer.BlockSize;
    return (cols + blockSize - 1) / blockSize;
}
```

- Use it in the LoRA-active RoPE block and at every `PrefillGemm` call that currently hard-codes `SilkInt8Quantizer.BlockSize`. Leave sites that are already format-selected (`MlpBlock`, `DecodeOproj`, LM head) as they are.
- Pass `int4Weights` from SmolLM `GemmWithLora`, matching Qwen.

## Tests

- Device-free: a source pin is not enough. Add a GPU test on the tiny SmolLM fixture (`SilkInt4ConstructionParityTests` shape, or a sibling in that file) that loads a rank-2 Q/V adapter and compares INT4+LoRA `ForwardCached` to an F32 runner with the same weights and adapter. A missing `int4Weights` flag makes the packed bytes read as floats, which will not match within the existing scaled residual. The block-count symbol change is numerically identical while both sizes are 32; the helper is what keeps a future size split from reviving the bug.
- Existing `SilkGemmGemvLoraTests` already pins `GemmGemvLoraInt4` against the unfused reference. Do not duplicate that kernel test.

## Blast radius

- `SilkQwenGpuRunner` and `SilkSmolLMGpuRunner` only. No public signature change. No-LoRA INT4 decode still uses the subgroup launchers from #2045. F32/BF16/INT8/GGUF paths keep the same block count they have today (INT8 constant, which the helper still returns when `int4Weights` is false).
- SmolLM fused decode LoRA starts using `GemmGemvLoraInt4`. That is a behavior change for INT4+LoRA decode, from a wrong kernel to the kernel Qwen already uses.

## Verification

- `dotnet build src/Nivara.Extensions/Nivara.Extensions.csproj -c Release`
- Targeted GPU test for the new LoRA case, plus `SilkInt4ConstructionParityTests` if the new test lives there. The human already authorized targeted verification of this PR.

## Planned commits

1. `docs: plan INT4 LoRA block-count and SmolLM fused LoRA dispatch in TODO.md`
2. `Select the INT4 block count on LoRA prefill and RoPE paths`
3. `Pass int4Weights into SmolLM fused LoRA GEMV`
4. `Cover SmolLM INT4 LoRA cached decode against the F32 adapter path`
5. `docs: remove TODO.md — plan executed` after G2.

## Reminder

Deferred work found while executing is fixed on this branch if it is the same gap. Anything else is reported to the human, not filed.
