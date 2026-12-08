# Plan: Fix Silk LoRA degenerate generation (issue #1749)

## Problem

Issue #1749 (follow-up to #1675 / PR #1748): Silk ft-lora run-of-record (Qwen2.5-0.5B-Instruct, native BF16 storage + F32 compute, worklog 351/99, targets q,v, rank 8, alpha 16, 3 epochs, maxLen 256, seed 42) produced:

- Base eval: **0/99 (0.0%)** case success, valid_structure 0/99. Outputs coherent but schema-nonconforming (`missing_tool_call`).
- Adapted eval: **0/99 (0.0%)**, delta 0.0 pp. Outputs degenerate repetitive garbage (backtick/dash runs).
- Loss collapsed sharply: initial val 18.2411 -> 0.8736 -> 0.04282 -> **0.01271** (best, epoch 3); train 6.1951 -> 0.3272 -> 0.02525.

Artifacts confirmed locally: `release/vCurrent/ft-eval-runofrecord/run/02-lora-train-eval/` (per-case base/adapted jsonl, report). Base examples: `LogTime call with: ticket UI-77 ...` / `LogTime(tool, "DB-42", 3, "2026-07-14")`. Adapted examples: repeated `` ` `` / `-` runs.

## Root cause (grounded)

**Next-token label alignment is off by one in `WorklogSftDataset.TokenizeOne`**, so both training paths optimize the wrong objective.

- `samples/NivaraFineTuning/WorklogSftDataset.cs:200-210` builds labels as:
  - `labels[i] = i < promptCount ? IgnoreIndex : inputIds[i];` (label = *current* token at the *same* position).
- Both consumers compare logits/targets at the **same index** (no internal shift):
  - CPU reference: `LlamaForCausalLM.Forward(inputIds)` returns per-position logits `[L, vocab]` (`samples/Nivara.Samples/LlamaForCausalLM.cs:126-140`); `WorklogLoraSftTrainer` passes `(logits, ex.Labels, -100)` to `CrossEntropyLoss<T>` (`samples/NivaraFineTuning/WorklogLoraSftTrainer.cs`); `CrossEntropyLoss<T>.Forward(..., ignoreIndex)` compares `logits[i]` vs `targets[i]` same-index (`src/Nivara/AutoDiff/Nn/Functional/CrossEntropyLoss.cs:120-199`).
  - Silk trainer: `SilkLlamaLoRATrainer.TrainStep` -> `ForwardDevice(inputIds)` -> `BackwardPromptMaskedCrossEntropy(labels, seqLen)` (`src/Nivara.Extensions/Silk/SilkLlamaLoRATrainer.cs:719-735, 600-699`) computes CE against `targetIdsBuf = labels` per row (same row/index).
- For causal LM, logit at position `i` predicts token `i+1`. Correct SFT target is `labels[i-1] = inputIds[i]` for answer tokens (mask prompt; last position has no target). Current code instead trains position `i` to predict `inputIds[i]` (identity-like), which is trivially easy -> explains loss collapse to ~0.013 and adapter corruption -> degenerate autoregressive generation. Base model remains coherent because it is unmodified.

Evidence supporting this is primary (not just symptom):
- Existing test `WorklogSftDatasetTests.TokenizeOne_MasksPromptAndKeepsAnswerLabels` (`tests/Nivara.Tests/FineTuning/WorklogSftDatasetTests.cs:199+`) asserts only mask boundaries/lengths/non-masked answer presence; it does NOT assert next-token (shifted) alignment.
- Issue's own hint: "loss ~0.013 is suspiciously easy; verify prompt/label masking for one tokenized example".

## Non-causes / checked

- Adapter load/apply path is wired: `EvaluateSilkWorklogGeneration` loads adapter after base eval (`Program.cs:1919-1925`); `SilkQwenSession.LoadAdapterBundle` delegates to runner; `SilkQwenGpuRunner.LoadAdapterBundle` validates/maps slots via `SilkLoraAdapterLoader.BuildExpectedSlots/ValidateAndParse` (index/layer/target/shape/length enforced). Slot order matches trainer `EnumerateLoraPairs` (Q,K,V,O,Gate,Up,Down per layer). Scale = alpha/rank on both sides.
- Q/K LoRA delta on Qwen runner applies RoPE to delta (`ProjectQkLoRABiasRope/AddRoPELoraDelta`) consistent with trainer (RoPE after Q/K including LoRA). No obvious slot/scale mismatch.
- Eval prompt rendering matches training template (`RenderEvalPrompt` / `RenderMessages`, addGenerationPrompt true for prompt) and stop tokens shared (`<|im_end|>, <|endoftext|>, <|eot_id|>`).
- Minor side note (not root cause): `EvaluateSilk` (`Program.cs:1503-1515`) calls `BackwardPromptMaskedCrossEntropy` (writes grad buffers) without zero/step; next `TrainStep` zeroes grads so no weight corruption, but it is a small eval-side-effect.

## Proposed changes

### 1. Fix label alignment in `WorklogSftDataset.TokenizeOne` (primary fix)

Change label construction from same-position to next-token-shifted:

```csharp
var inputIds = fullIds.ToArray();
var labels = new int[inputIds.Length];
Array.Fill(labels, IgnoreIndex);
// Next-token SFT: logit at position i-1 predicts token i.
// Supervise only targets that fall in the answer region.
for (int i = promptCount; i < inputIds.Length; i++)
    labels[i - 1] = inputIds[i];

return new WorklogTokenizedExample(inputIds, labels, promptCount, answerCount);
```

Notes:
- `promptCount` is the prompt/answer boundary (index of first answer token in `inputIds` when tokenized as prefix). So first supervised label is at `promptCount-1` predicting `inputIds[promptCount]` (first answer token) — correct.
- Last sequence position remains `IgnoreIndex` (no next token) — correct.
- Supervised count remains equal to `answerCount` (same number of answer tokens), just shifted by 1.
- Guard: preserve existing `answerCount <= 0 => null`; add `promptCount <= 0 => null` guard to avoid writing `labels[-1]` in degenerate cases.

### 2. Strengthen tests (`tests/Nivara.Tests/FineTuning/WorklogSftDatasetTests.cs`)

- Update `TokenizeOne_MasksPromptAndKeepsAnswerLabels` to assert next-token shift:
  - `labels[promptCount - 1] == inputIds[promptCount]` (first answer token predicted from last prompt position)
  - for answer region positions i >= promptCount and i < inputIds.Length-1: `labels[i] == inputIds[i+1]`
  - `labels[inputIds.Length - 1] == IgnoreIndex` (no next token)
  - all labels before `promptCount-1` are `IgnoreIndex`
  - supervised label count == `AnswerTokenCount`
- Add a small deterministic case with known tokenization where prompt/answer boundary is explicit if useful; prefer readable assertions.

### 3. (Deferred, not root cause) Eval-side-effect cleanup

`EvaluateSilk` calls `BackwardPromptMaskedCrossEntropy` (grad-buffer side effect) during eval. Not a correctness bug (next TrainStep zeroes grads) but mildly dirty. Defer; create issue if still relevant.

## Blast radius

- **Code changed:** `samples/NivaraFineTuning/WorklogSftDataset.cs` (TokenizeOne label construction) — single method, single behavior.
- **Tests changed:** `tests/Nivara.Tests/FineTuning/WorklogSftDatasetTests.cs` (strengthen/add assertions).
- **Downstream impact:** both CPU (`WorklogLoraSftTrainer.Train/EvaluateLoss`) and Silk (`SilkLlamaLoRATrainer.TrainStep` / Program.EvaluateSilk) training consume tokenized labels from this dataset helper. Fixing it fixes both paths. No public library API changes (sample-only code). No storage/engine/autodiff/kernel changes.
- **Risk:** medium-low. Correctness fix to training objective; existing behavior was wrong. Main risk is off-by-one boundary (promptCount edge) — covered by strengthened test.
- **DocsCoveragePins:** no docs/citations/ADRs added or removed; expect no pin changes (verify during G2).

## Verification

- `dotnet build Nivara.slnx -c Release` (after change).
- Targeted tests (user gave permission to test): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~WorklogSftDatasetTests|FullyQualifiedName~FineTuningCliArgumentTests|FullyQualifiedName~LoraSftRunReportTests"`
- G2: review branch as a whole + against this plan; confirm DocsCoveragePins unchanged.
- PR test plan (after PR, per user instruction): run targeted fine-tuning tests above; build Release; report what was actually runnable. Real Qwen/Silk smoke requires model/data/GPU not available in this session — note as environment-limited.

## Planned commits

1. `docs: plan #1749 label-masking fix in TODO.md`
2. `Fix next-token label alignment in worklog SFT tokenization` (code + tests)
3. (only if needed) follow-up fix/test commit from G2 review
4. `docs: remove TODO.md — plan executed` (after G2 clears)

## GitHub issues log

- [ ] #1749 — investigate/fix Silk LoRA degenerate generation despite loss collapse (this work)
- [ ] (defer/create if confirmed useful) EvaluateSilk calls BackwardPromptMaskedCrossEntropy (grad-buffer side effect) during eval — consider loss-only eval path

## Grounding / G1 notes

- Grounded in code via code-memory MCP (symbols/relationships) and direct source reads: tokenization, both training paths, CE loss semantics, Silk runner/trainer LoRA load-apply, eval generation path, run-of-record artifacts.
- microsoft-learn MCP grounding: not directly applicable (bug is internal SFT masking/objective alignment, not a .NET/Tensor API usage question). No new/unstable .NET API usage introduced.
- Decision/red flag: none requiring human assumption — the off-by-one is evidenced by code + artifact symptoms. The only judgment call is whether to also clean up `EvaluateSilk` grad side-effect; default is defer (not root cause, avoid scope creep).
- Blast radius stated above (sample-only, single method + its tests).

Reminder (per skill): as each task executes, if you find deferred work or a concern outside this plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record its number in the log — don't rely on memory or wait until the end of the plan.
