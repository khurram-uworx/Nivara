# Follow-ups for #1865 (PR #1994) — NivaraGpt/MicroGpt Silk parity (no shortcuts)

## GitHub issues log

- [ ] PR #1994 / issue #1865 — this follow-up work
- [x] #1995 — MicroGpt faithful Karpathy Silk training+generation (no BatchedTransformer bridge)
- [ ] (create issues immediately for any newly discovered deferred work)

## Problem / decisions (human-confirmed)

Human direction (supersedes previous a/b/c recommendation):
1. **NivaraGpt**: make Silk implementation similar to CPU; don't take shortcuts. (No BatchedTransformer bridge as the model identity.)
2. **MicroGpt**: remain faithful to Karpathy implementation; use Silk but implementation must remain faithful (no Silk-specific tricks/shortcuts). That's the whole point of the sample.

## What "no shortcuts" means here

### NivaraGpt
- `--silk` must use `NivaraGptModel` semantics/config (same class/weights): learned `posEmb`, RMSNorm or LayerNorm (`--norm-type`), weight tying on/off (`--no-weight-tying`), dropout setting, final norm/projection behavior.
- `--save/--load` should work across CPU and `--silk` for the same model.
- No BatchedTransformer bridge, no forced sinusoidal-pos/LN-only/tied-only contract except where CPU already requires it.
- Keep CPU path unchanged.

### MicroGpt
- Keep faithful Karpathy structure: per-position forward with KV cache, per-head dot-product attention, squared ReLU MLP, RMSNorm, manual param/Adam flow, `--steps`/generation semantics.
- `--silk` uses Silk/OpenCL for compute but preserves faithful algorithm/CLI shape (no batched epoch trainer shortcut, no BatchedTransformer bridge, no `--steps -> epochs` remap).
- CPU path unchanged.

## Grounding / red flags (G1)

- Existing `SilkTinyShakespeareGpuRunner/Trainer/Session` is BatchedTransformer-shaped (sinusoidal pos, LayerNorm+bias, tied tok_emb, GELU MLP, batched epoch training). Cannot represent NivaraGptModel or Karpathy MicroGpt directly.
- NivaraGpt CPU uses core `TransformerBlock<T>` (RMSNorm default, optional LayerNorm, optional dropout, residual/MLP structure) + learned pos emb + final `PerRowRMSNorm` and optional untied lmHead.
- MicroGpt CPU uses AutoDiff per-position ops and manual Adam updates over `ReverseGradTensor` grads. Silk has no AutoDiff backend; faithful Silk training means writing explicit forward/backward/update for this exact small model (new runtime code) OR another faithful stepwise design. **RED FLAG / decision surface:** full per-position backward+Adam on Silk is a substantial new runtime implementation (kernels + runner). Need to confirm acceptable scope before coding MicroGpt training-on-Silk. Inference/generation can be made faithfully per-position on Silk more directly.
- Blast radius if we do it properly: `src/Nivara.Extensions/Silk/` (new NivaraGpt/MicroGpt runners/sessions/trainers), `samples/NivaraGpt/*`, `samples/MicroGpt/*`, tests (GPU + contract), docs.

## Proposed implementation (staged)

### A. NivaraGpt (do first)
1. Inspect NivaraGptModel parameter names/layout and TransformerBlock structure.
2. Add Silk NivaraGpt runner/session/trainer supporting: learned posEmb, normType (RMSNorm/LayerNorm), weight tying on/off, dropout=0 (and reject/dropout support decision), same hidden/head/mlp shape.
3. Add `NivaraGptModel<T>.ToSilkWeights()` / `LoadFromSilkWeights()` mapping real module parameters.
4. Switch sample `--silk` path to NivaraGptModel-native Silk path; keep CPU unchanged; preserve/restore compatible knobs.
5. GPU + contract tests; manual smoke.

### B. MicroGpt (after A, pending scope confirmation)
1. Inspect Karpathy sample/CPU model behavior and required ops.
2. Add Silk MicroGpt per-position runner/session (KV cache, per-token forward/generation) faithful to Karpathy.
3. Add faithful Silk training path (stepwise/per-position) matching CPU semantics; if not feasible without major runtime expansion, stop and escalate with options (no shortcut bridge).
4. Update sample to use faithful Silk backend while keeping Karpathy structure/CLI.
5. GPU + contract tests; manual smoke.

## Verification

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- targeted builds/tests (ask before long runs)
- `dotnet test ... --filter "FullyQualifiedName~SilkGptSampleParitySmokeTests|NivaraGpt_MicroGpt_SilkParityContract_SourceTokensPresent"`
- docs gate if docs touched
- manual CPU+Silk smokes (sequential, not parallel)

## Planned commits

1. docs: plan no-shortcut NivaraGpt/MicroGpt Silk follow-ups
2. feat: add NivaraGpt-native Silk runner/export path
3. feat: make NivaraGpt sample use native Silk path
4. test/docs: update NivaraGpt Silk parity coverage
5. feat/test/docs: faithful MicroGpt Silk path (after scope confirmation)
6. docs: remove TODO.md — plan executed
