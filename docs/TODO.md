# Follow-ups for #1865 (PR #1994) — NivaraGpt/MicroGpt Silk parity

## GitHub issues log

- [ ] PR #1994 / issue #1865 — this follow-up work
- [ ] (create issues immediately for any newly discovered deferred work)

## Status

- [x] #3 GPU-gated end-to-end smoke added (`tests/Nivara.Tests/Gpu/SilkGptSampleParitySmokeTests.cs`, 2 tests, passed locally on Intel Iris Xe OpenCL).
- [ ] #1 NivaraGpt CPU model Silk-exportable / same checkpoint class — **blocked on decision** (see below).
- [ ] #2 MicroGpt long-term shape — **blocked on human decision**.

## Problem

PR #1994 delivered Silk parity for NivaraGpt/MicroGpt, but left follow-ups:
1. NivaraGpt CPU and `--silk` paths use different model classes/checkpoint formats (CPU = `NivaraGptModel`, Silk = `BatchedTransformer` bridge). `--save/--load` are not cross-path.
2. MicroGpt long-term shape is a product decision (bridged Silk path now vs true per-position Silk runner vs retire/replace). Current bridged path is real parity but architecture-bridged.
3. No GPU-gated end-to-end smoke test for the two `--silk` sample paths; only CI-safe contract test exists. The logits-slice bug escaped until manual smoke. (DONE)

## Grounding / decision (G1)

### #1 (grounded, decision needed)
`SilkTinyShakespeareGpuRunner` hardcodes sinusoidal position encoding (no learned `posEmb`) and LayerNorm+bias + tied `tok_emb` + GELU MLP (BatchedTransformer layout). `NivaraGptModel` uses learned `posEmb` and core `TransformerBlock<T>` (RMSNorm/LayerNorm selectable, dropout) with a different final-norm/projection structure. Weight formats are not directly compatible.

Options:
- (a) Keep bridge (status quo) — real parity, now smoke-tested; CPU/Silk checkpoints remain different.
- (b) Change `NivaraGptModel` to match BatchedTransformer/Silk runner shape — unifies checkpoints but loses RMSNorm/dropout/learned-pos teaching value.
- (c) Extend Silk runner to support learned-pos + RMSNorm/NivaraGptModel layout — real runtime/kernel work, separate scope.

Recommended: (a) now, optionally (c) as separate issue.

### #2 (decision needed)
- Keep bridged Silk path (current, real parity) — recommended.
- True per-position Silk runner (new runtime surface).
- Retire/replace MicroGpt as explicit approved decision.

## Verification

- [x] `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- [x] `dotnet build tests/Nivara.Tests/Nivara.Tests.csproj -c Release -f net11.0`
- [x] `dotnet test ... --filter "FullyQualifiedName~SilkGptSampleParitySmokeTests"` (2/2 passed, local OpenCL)

## Planned commits

1. docs: plan #1865 follow-ups in TODO.md
2. test: add GPU smoke for NivaraGpt/MicroGpt Silk sample paths
3. (pending human decision on #1/#2)
