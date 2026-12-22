# Issue 1862 follow-up: close merge/runtime parity gaps

## GitHub issues log

- (none created this pass; gaps are being addressed on this branch/PR #2004)

## Problem

PR #2004 delivered the native Silk runtime-buffer merge path, but gaps remain:
- No automated GPU-gated test proves `MergeLoadedAdapter()` correctness (merged runtime weights == runtime-adapter / CPU-merged reference) for Qwen/SmolLM shapes.
- Real-checkpoint smoke evidence was captured for Qwen only; SmolLM real-checkpoint merge smoke not captured (no real SmolLM adapter artifact in repo).
- "Native merge" currently does merge math on CPU after download/upload of affected weight buffers (no whole-model CPU materialization/reload). A true on-device merge kernel would avoid host round-trips (perf follow-up, not required by #1862 acceptance).
- INT8/INT4 merge remains unsupported by explicit decision (user chose option 1).

## Proposed changes

1. **Add GPU-gated synthetic merge parity test** (`tests/Nivara.Tests/Gpu/SilkLoraMergeParityTests.cs`, `[Category("Gpu")]`).
   - Qwen-shaped synthetic runner: load adapter, capture logits with runtime adapter active (`LoadAdapterBundle` path), then on a fresh runner load+`MergeLoadedAdapter()` and confirm logits match runtime-adapter logits (and adapter buffers cleared / merge is one-way). Also confirm CPU merge reference matches (via `LoraCpuApplier`+`MergeAllAdapters` on CPU model / direct delta) where practical.
   - SmolLM-shaped synthetic runner: same pattern.
   - Assert no silent fallback (test calls Silk path directly; OpenCL required / skips when unavailable per existing GPU test convention).
   - Keep small synthetic shapes (fast, no checkpoints).

2. **Add real-checkpoint SmolLM merge smoke evidence** (manual, local OpenCL+checkpoint).
   - Create a tiny canonical SmolLM LoRA adapter artifact (matching SmolLM target shapes/rank) in temp, run `NivaraInference smollm --silk --merge-adapter <temp> --prompt ...` (or equivalent short generation) to prove path works on real SmolLM checkpoint.
   - Record command/output/device in PR comment.

3. **Docs/plan hygiene**.
   - No public API changes expected. No DocsCoveragePins changes expected.
   - Update PR body/comments with new evidence.

## Out of scope / decisions (escalate before doing)

- On-device OpenCL merge kernel (perf): larger change; current path satisfies #1862 acceptance. Needs decision/issue if wanted.
- INT8/INT4 quantized merge: explicitly out of scope by user decision (option 1).

## Verification

- `dotnet build Nivara.slnx -c Release`
- Ask before tests. Targeted: new GPU test compile + existing SilkLoRA/adapter/contract tests.
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- Manual OpenCL smokes (Qwen already done; SmolLM merge smoke).

## Planned commits

- `docs: plan #1862 merge parity gap follow-up`
- `test: add Silk LoRA merge parity GPU-gated coverage`
- (optional) `fix:` only if tests expose an issue
- `docs: remove TODO.md — plan executed`
