# TODO — #1755 Silk ft-lora eval computes loss via backward path (grad-buffer side effect)

## Problem

`Program.EvaluateSilk(SilkLlamaLoRATrainer, IReadOnlyList<WorklogTokenizedExample>)` (`samples/NivaraFineTuning/Program.cs:1503-1515`) computes validation loss as:

```csharp
trainer.Forward(ex.InputIds); // projects full-vocab logits to host (discarded)
var (loss, _) = trainer.BackwardPromptMaskedCrossEntropy(ex.Labels, ex.InputIds.Length);
```

`BackwardPromptMaskedCrossEntropy` (`src/Nivara.Extensions/Silk/SilkLlamaLoRATrainer.cs:612-689`) computes the loss but also does unnecessary backward work: recomputes logits chunks for a dLogits pass, writes `dLogitsChunkBuf`, accumulates dNormed (`Gemm`/`GemmAdd` into `dTmpBuf`), and runs final `RmsNormBackward` (writes `dCurBuf`, `dLnAccBuf`). Eval never calls `ZeroLoraGradients()` / `BackwardTransformerBlocks()` / `AdamUpdateLora()`.

Impact today: no LoRA-grad corruption (LoRA `dA/dB` grads are accumulated only by `BackwardTransformerBlocks()` via `BackwardLinearWithLora`; `TrainStep` also zeroes LoRA grads before its own pass). But eval is non-grad-free, leaves stale backward scratch buffers (`dLogitsChunkBuf`/`dTmpBuf`/`dCurBuf`/`dLnAccBuf`), and does avoidable work (host logits projection + CE backward pass + RMSNorm backward).

Issue: https://github.com/khurram-uworx/Nivara/issues/1755

## Grounding (G1)

- Code-memory symbol/relationship map: `TrainStep` calls `ZeroLoraGradients -> ForwardDevice -> BackwardPromptMaskedCrossEntropy -> BackwardTransformerBlocks -> AdamUpdateLora`. `BackwardPromptMaskedCrossEntropy` calls GEMM/GemmNt/GemmAdd, ChunkedCrossEntropyMaxSumExp, ChunkedCrossEntropyBackwardChunk, RmsNormBackward, buffer ops; no LoRA-grad methods.
- Confirmed `Forward()` projects logits to host (discarded by eval); `ForwardDevice()` is the no-projection forward used by `TrainStep`.
- No existing loss-only CE kernel/method. Existing kernels: `ChunkedCrossEntropyMaxSumExp` (pass 1) and `ChunkedCrossEntropyBackwardChunk` (pass 2 writes dLogits + rowLoss). `SilkKernels`/`SilkLauncher` are internal; trainer is public sealed.
- CPU reference pattern (`WorklogLoraSftTrainer.EvaluateLoss`) does forward + loss only, no backward.
- Real-checkpoint smoke tests intentionally use backward path for loss/grad parity; leave unchanged.
- Blast radius: small/public-surface-additive in `Nivara.Extensions` (new trainer method + internal kernel/launcher entry) + sample eval call site + one GPU-gated test. No training-path behavior change. No docs pins expected (`docs/` unchanged).

Decision/red flag check: no unresolved decision. Name chosen for clarity/consistency: `EvaluatePromptMaskedCrossEntropyLoss(int[] inputIds, int[] labels)` (runs `ForwardDevice` + loss-only CE, returns `(float Loss, int ValidCount)`). Dedicated loss-only kernel added so "no unnecessary backward work" is literal (no dLogits/dNormed/RMSNorm backward).

## Proposed changes

1. **`src/Nivara.Extensions/Silk/SilkKernels.cs` (internal)**
   - Add `ChunkedCrossEntropyLossChunk` kernel name constant, register in kernel list, add OpenCL kernel source. Same shape as `chunked_cross_entropy_backward_chunk` but loss-only: computes rowLoss contribution for the label-containing chunk; does NOT take/write `dZChunk` and does NOT compute softmax gradient. (Still needs logits chunk, labels, rowMax, rowSumExp, rowLoss, n, chunkStart, chunkSize, ignoreIndex.)

2. **`src/Nivara.Extensions/Silk/SilkLauncher.cs` (internal)**
   - Add `ChunkedCrossEntropyLossChunk(...)` dispatch method mirroring existing CE launchers (no dLogits buffer arg, no scale arg).

3. **`src/Nivara.Extensions/Silk/SilkLlamaLoRATrainer.cs` (public API additive)**
   - Add `public (float Loss, int ValidCount) EvaluatePromptMaskedCrossEntropyLoss(int[] inputIds, int[] labels)`.
   - Validates args (same guards as TrainStep/Forward), runs `ForwardDevice(inputIds, seqLen)`, then loss-only CE: pass 1 max/sumexp over vocab chunks (same as existing), pass 2 recomputes logits per chunk and calls `ChunkedCrossEntropyLossChunk` to accumulate row loss only; no dLogits, no dNormed GEMM/GemmAdd, no RMSNorm backward. Returns averaged loss + valid count.
   - Keep `BackwardPromptMaskedCrossEntropy` unchanged.

4. **`samples/NivaraFineTuning/Program.cs`**
   - `EvaluateSilk(SilkLlamaLoRATrainer, ...)`: use `trainer.EvaluatePromptMaskedCrossEntropyLoss(ex.InputIds, ex.Labels)`; remove discarded `Forward()` + backward call.

5. **`tests/Nivara.Tests/Gpu/SilkLlamaLoRATrainerParityTests.cs`**
   - Add small GPU-gated test asserting eval-loss path matches backward-path loss for same synthetic input and leaves LoRA grads zero (no LoRA grad side effects). Confirms loss-only path equivalence.

## Verification steps

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` (after code changes).
- Targeted build: `dotnet build samples/NivaraFineTuning/NivaraFineTuning.csproj -c Release` (covers sample + extensions).
- Targeted tests (GPU-gated; may skip without OpenCL): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkLlamaLoRATrainerParityTests"`.
- If no GPU available, confirm compile + existing non-GPU tests unaffected by targeted build; note skip in PR.
- Review `docs/` impact: no docs files/citations changed, so DocsCoveragePins unchanged.

## Planned commits

1. `docs: plan #1755 silk eval loss-only path in TODO.md`
2. `fix: add loss-only prompt-masked CE path for Silk LoRA eval (#1755)`

## GitHub issues log

- [ ] #1755 — Silk ft-lora eval computes loss via backward path (grad-buffer side effect) (this task)

## Blast radius

- `src/Nivara.Extensions/Silk/SilkKernels.cs` — internal kernel name/source/list addition only.
- `src/Nivara.Extensions/Silk/SilkLauncher.cs` — internal launcher method addition only.
- `src/Nivara.Extensions/Silk/SilkLlamaLoRATrainer.cs` — public additive method; existing methods unchanged.
- `samples/NivaraFineTuning/Program.cs` — only `EvaluateSilk(SilkLlamaLoRATrainer,...)` call path changed.
- `tests/Nivara.Tests/Gpu/SilkLlamaLoRATrainerParityTests.cs` — new test added.
- No changes to training path (`TrainStep`/`BackwardPromptMaskedCrossEntropy`/`BackwardTransformerBlocks`/`AdamUpdateLora`).
