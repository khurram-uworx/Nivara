# Plan: #1833 — Silk parity precision/native/data-type contract (NivaraInference)

> Issue: https://github.com/khurram-uworx/Nivara/issues/1833 (open, 2026-12-13)
> Branch: `iceman/1833` (from `main`)

## Reminder (iterative-work)
As each task executes, if you find deferred work or a concern outside this plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record its number in the GitHub issues log below. Do not rely on memory.

## Problem

CPU/Silk precision/native/data-type behavior for claimed `NivaraInference` surfaces is implemented but encoded as duplicated/ad-hoc logic:
- `samples/NivaraInference/Program.cs` owns runtime validation/dispatch (`SupportedModes`, `SilkModes`, `ConsumesNarrow`, `Main` guards around ~L875-970).
- `samples/NivaraInference/SupportMatrix.cs` owns a *separate* mirror (`ConsumesNarrow`, `Evaluate`, `ComputeEntries`, `RenderMarkdown`) and the `matrix` subcommand / README-embedded table.
- The README/matrix text claims "single source of truth", but Program.Main does not consume SupportMatrix decisions; tests pin selected cases (`tests/Nivara.Tests/Inference/InferenceCliArgumentTests.cs`).

Result: accepted/rejected precision/native combos and exceptions (smollm fp16/ab, qwen fp16/bf16/native/synthetic, Silk fp16 allowlist, vision narrow CPU-vs-Silk, compare/compare_diag F32-only, decision nivara vs HTTP, embeddinggemma2 f32-only) are easy to drift and hard to audit.

## Proposed changes

1. **Single authoritative decision source (code)**
   - Make `SupportMatrix` the canonical evaluator for precision/native/mode/device support.
   - Remove duplicated `SupportMatrix.ConsumesNarrow` logic by using one canonical `ConsumesNarrow` (internal static on `SupportMatrix`; `Program.ConsumesNarrow` replaced by a call/delegate or removed in favor of `SupportMatrix.ConsumesNarrow`).
   - Add/shape a structured evaluation API on `SupportMatrix` (e.g. `Evaluate`/`EvaluatePrecision` returning supported + reason/category) that covers the cases currently enforced in Program.Main: `f32` ok; native model restriction (smollm/qwen/laya, plus decision-nivara exception handled explicitly), native+smollm ab reject, laya train reject; qwen fp16 reject; smollm fp16 cpu generation reject (ab exception) / silk reject; Silk fp16 allowlist; narrow-path (`ConsumesNarrow`) decision including qwen Silk bf16 override and decision-nivara override; preserve `synthetic` input.
   - Keep user-facing CLI rejection messages stable where tests pin them (map decision -> existing messages). Matrix rendering uses the same decision/reason classification.

2. **Program.Main uses the contract**
   - Replace the ad-hoc narrow/native/precision decision block in `Program.Main` (L875-970 area) with calls to `SupportMatrix` decisions, preserving existing guard order/messages and no-silent-misdispatch behavior.
   - Keep non-precision guards (mode/flag scope, adapter/gguf/flash-decode/plain/text/url/model) unchanged except where needed for consistency.

3. **Explicit exception classification**
   - Ensure matrix/contract explicitly classifies intentional non-parity: smollm ab (no native, no Silk), smollm fp16 generation CPU-rejected (ab kernel-benchmark only) / Silk-rejected, qwen fp16 unsupported, qwen bf16 CPU benchmark/distill only but Silk bf16 native for qwen modes per existing contract, compare_diag F32-only, modernbert CPU narrow compare F32-only, vision narrow CPU rejected / Silk allowed except compare_diag, embeddinggemma2 f32-only, decision HTTP rejects `--precision` while decision `nivara` follows Laya/native contract, synthetic-weights scope as existing.
   - Update `SupportMatrix.RenderMarkdown()` notes/rows so the rendered README matrix is consistent with the enforced contract.

4. **Tests**
   - Keep existing `InferenceCliArgumentTests` green (message-pinned cases).
   - Add/extend tests for representative accepted/rejected combinations and key exception paths driven by the contract (including matrix/CLI consistency where practical). Prefer extending existing test file.

5. **Docs**
   - Update `docs/SILK-PARITY.md` precision/native/mode notes for the affected NivaraInference surface rows and follow-up/status links (issue #1833).
   - Update `docs/SILK-PARITY-EVIDENCE.md` only if test gates/claims change; otherwise note N/A in commit/PR.

## Blast radius

- `samples/NivaraInference/Program.cs` — validation/dispatch decision for precision/native/narrow; `ConsumesNarrow` call sites (Main). No model runtime behavior changes intended.
- `samples/NivaraInference/SupportMatrix.cs` — contract/evaluator/matrix rendering used by `matrix` subcommand and README embedded matrix.
- `samples/NivaraInference/README.md` — only if matrix output changes (regenerate/refresh embedded block).
- `tests/Nivara.Tests/Inference/InferenceCliArgumentTests.cs` — existing gate; may add cases.
- `docs/SILK-PARITY.md` / `docs/SILK-PARITY-EVIDENCE.md` — documentation/status.
- Downstream: NivaraInference CLI users; CI/docs gates that read README matrix / SILK-PARITY docs. No core library (`src/Nivara*`) API changes.

## Verification

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` (after code changes).
- Targeted tests (ask before running): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~InferenceCliArgumentTests"`
- If docs changed: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` (ask before running; note snapshot 66 tests / ~25s in AGENTS).
- Confirm `dotnet run --project samples/NivaraInference -- matrix` output matches README embedded block if changed.
- Review branch + revise `DocsCoveragePins` if required (user request).

## Planned commits

1. `docs: plan #1833 NivaraInference precision/native contract`
2. `refactor: centralize NivaraInference precision/native contract`
3. `test: pin NivaraInference precision/native contract exceptions`
4. `docs: align SILK parity docs with precision/native contract` (and README matrix refresh if needed)
5. `docs: remove TODO.md — plan executed` (only after G2 reviews clear)

(Commit boundaries may split if needed, but keep one logical change per commit.)

## GitHub issues log

- [ ] #1833 — Silk parity: explicit precision/native/data-type contract and resolution of mode exceptions (this plan)
