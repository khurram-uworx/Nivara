# Follow-ups for #1865 (PR #1994) — NivaraGpt/MicroGpt Silk parity

## GitHub issues log

- [ ] PR #1994 / issue #1865 — this follow-up work
- [ ] (create issues immediately for any newly discovered deferred work)

## Problem

PR #1994 delivered Silk parity for NivaraGpt/MicroGpt, but left follow-ups:
1. NivaraGpt CPU and `--silk` paths use different model classes/checkpoint formats (CPU = `NivaraGptModel`, Silk = `BatchedTransformer` bridge). `--save/--load` are not cross-path.
2. MicroGpt long-term shape is a product decision (bridged Silk path now vs true per-position Silk runner vs retire/replace). Current bridged path is real parity but architecture-bridged.
3. No GPU-gated end-to-end smoke test for the two `--silk` sample paths; only CI-safe contract test exists. The logits-slice bug escaped until manual smoke.

## Proposed changes

### 1) NivaraGpt: same-model-class Silk export/import (clear)
- Add `ToSilkWeights()` / `LoadFromSilkWeights()` to `NivaraGptModel<T>` (map core TransformerBlock + embeddings + final norm/output projection to TinyShakespeare Silk weight keys).
- Switch NivaraGpt `--silk` path to use `NivaraGptModel<T>` (same class) for training bridge/export and generation, not `BatchedTransformer<T>`.
- Keep CPU path unchanged. Keep loud validation.
- Make `--save/--load` work with the same NivaraGptModel checkpoint on both CPU and `--silk` paths (Silk path loads/saves via NivaraGptModel).
- Add unit/contract coverage for weight export/import shape/key contract.

### 2) MicroGpt: decision (needs human)
- Recommended default: keep bridged Silk path (real parity, no compromise), document explicitly. No true per-position Silk runner in this PR (would be new kernel/runtime surface). If human wants retire/replace or a new runner, handle as explicit decision.
- I will not make this decision silently.

### 3) GPU-gated end-to-end smoke (clear)
- Add `[TestFixture][Category("Gpu")]` smoke tests that exercise the actual Silk path for NivaraGpt and MicroGpt sample flows (small config, tiny synthetic/name data or in-memory token list) and assert finite loss/logits/generation path completes.
- Keep CI-safe; GPU category excluded by default filters.

## Blast radius

- `samples/NivaraGpt/NivaraGptModel.cs`, `samples/NivaraGpt/Program.cs`, maybe README
- `samples/MicroGpt/Program.cs`/README only if decision affects it
- `tests/Nivara.Tests/` (new GPU smoke test + maybe small unit test)
- docs/SILK-PARITY*.md if behavior/claim text changes

## Verification

- Ask before running `dotnet test` (user already gave general permission for targeted tests in this session; still be explicit for long runs).
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- targeted tests: contract gate, new tests
- build both samples
- manual Silk smoke if needed

## Planned commits

1. docs: plan #1865 follow-ups in TODO.md
2. feat: make NivaraGpt Silk path use NivaraGptModel weights
3. test: add GPU-gated smokes for NivaraGpt/MicroGpt Silk paths
4. docs/test updates as needed
5. docs: remove TODO.md — plan executed
