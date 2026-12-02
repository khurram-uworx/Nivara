# TODO — Issue #1570: Silk public API guide + docs consistency sweep

## Problem

Issue: https://github.com/khurram-uworx/Nivara/issues/1570 (open, milestone 1.5.5, labels: documentation, medium)

Part of Silk CPU/parity consistency (`docs/plan/SILK-CPU-PARITY.md`). Builds on #1556 (matrix, closed), #1567 (inference API consistency, closed), #1568 (non-LoRA training parity decisions, closed).

Goal: publish a clear Silk public API guide for common scenarios and do a docs consistency sweep so Silk claims match code and the parity matrix (`docs/SILK-PARITY.md`).

## Grounding (G1) — required before implementation

- [ ] Ground plan via microsoft-learn MCP (Silk.NET/OpenCL ownership/disposal patterns are not the main question; focus on any .NET/API-doc conventions relevant to guidance docs; verify no conflicting API claims). Record findings here.
- [ ] Navigate Silk public API via code-memory MCP (symbols, signatures, public/internal visibility) and confirm actual entrypoints: `SilkRuntime`, session/runner/trainer types, `Open`/ctor patterns, disposal behavior, error behavior on no OpenCL/device.
- [ ] Verify parity-matrix claims in `docs/SILK-PARITY.md` and `docs/SILK-PARITY-EVIDENCE.md` against the docs being swept.
- [ ] State blast radius and confirm no API invention. Escalate any decision/red flag to human.

### G1 findings (to fill)

- microsoft-learn: 
- code-memory / source verification:
- Decisions/red flags for human:

## Blast radius

Docs-only change; no production code/API behavior changes expected.

Files likely touched (per issue):
- `docs/SILK-API-GUIDE.md` (new, if chosen) **or** section in `docs/SILK.md`
- `docs/SILK.md`
- `docs/ACCELERATION.md`
- `docs/HALF-F16.md`
- `docs/QWEN.md`
- `docs/DISTELBERT.md`
- `docs/LORA.md`
- `docs/DECISION-MODELS.md`
- `samples/NivaraInference/README.md`
- `samples/NivaraFineTuning/README.md`
- `samples/NivaraChat/README.md` (as applicable)
- `docs/SILK-PARITY.md` (cross-links only, if needed)
- `docs/plan/SILK-CPU-PARITY.md` (only if coordination note/update needed; avoid churn)
- `tests/Nivara.Tests/Docs/DocsCoveragePins.cs` (if doc count/citation count changes)

Couplings / gates:
- Adding a new `docs/*.md` moves `DocsCoveragePins.ExpectedDocumentCount` (+1 if new guide file added). Update pin arithmetic in same commit as the doc addition.
- Adding `File.cs:NN`/symbol citations moves `ExpectedCitationCount`/`ExpectedCitedDocumentCount`/`ExpectedCodeCitationCount` pins; avoid adding citations unless needed. If added, update pins with arithmetic.
- Adding fenced ```csharp blocks requires ADR-005 compliance (`docs/adr/005-snippet-gate-authoring-contract.md`) and snippet gate compile pass. Prefer no new gated C# snippets unless necessary; if added, annotate with `<!-- gate -->` keys as required.
- Doc changes require docs test namespace run before PR: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` (and targeted as needed).
- Formatting gate before PR: `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`.

## Proposed changes

### 1. Silk public API/usage guide

Create `docs/SILK-API-GUIDE.md` (preferred, keeps SILK.md technical deep-dive readable) and link it from `docs/SILK.md` and `docs/ACCELERATION.md`. Alternative if simpler: a short section in `docs/SILK.md`. Decide during G1/implementation; record choice.

Guide content (per issue, grounded in existing code/matrix decisions):
- **Scope/contract framing**: "Not listed => not a release claim" aligns with `docs/SILK-PARITY.md`; link to matrix/evidence docs. Do not invent APIs.
- **Recommended entrypoints per scenario** (verify public symbols before documenting):
  - Encoder/inference sessions/runners: BERT-family (`SilkBertEncoderRunner` / seam patterns as actually public), ModernBERT/Laya session patterns as actually exposed, causal LM sessions (`SilkSmolLMSession`, `SilkQwenSession`), TinyShakespeare (`SilkTinyShakespeareSession`), vision (`SilkMobileNetV2Session`, `SilkResNet18Session` + runner-lower-level note per #1567/matrix).
  - Training trainers: `SilkDistilBertTrainer`, `SilkLlamaLoRATrainer`, `SilkModernBertHeadTrainer`, `SilkLayaHeadTrainer`, `SilkTinyShakespeareTrainer` (and any other public trainers in scope) — document supported/best-effort status per matrix, not as blanket release claim.
  - Runtime/helper: `SilkRuntime` usage where caller-owned.
- **`SilkRuntime` ownership/disposal rules**: who creates/owns runtime (session convenience APIs own runtime; runners typically take injected runtime and do not own it — verify). Disposal expectations; sub-buffer/lifetime caveats where relevant (keep short, link to SILK.md deep dive).
- **Error behavior**: no OpenCL/device → clear failures (no silent fallback to CPU where promised/claimed). Call out concrete cases: `--silk` paths requiring OpenCL device, NivaraChat `--merge-adapter --silk` not supported (clear error, no silent CPU fallback), FineTuning `--silk` fails clearly when device unavailable, etc. Only state behaviors supported by code/docs.
- **Intentionally unsupported combinations / pointers**: link to `docs/SILK-PARITY.md` rows for TinyShakespeare exceptions, vision single-forward classifier scope (no KV cache/decode/LoRA/quant/flash-decode), SmolLM/Qwen fp16 rejection rules, distill F32 constraints, merge-on-Silk unsupported, native/bf16 path nuances — summarize, don't duplicate matrix.

### 2. Docs consistency sweep

Review and align listed docs against `docs/SILK-PARITY.md` (status labels, unsupported-by-design/limits, no release-claim overstatement):

- `docs/SILK.md`: add guide link/cross-link; ensure claims on supported modes/precision/unsupported combos match matrix; check "no silent CPU fallback" wording where relevant.
- `docs/ACCELERATION.md`: add guide link; ensure parity/claim language matches matrix; avoid implying release claim where matrix says best-effort/TBD.
- `docs/HALF-F16.md`: verify Silk fp16/bf16 statements match matrix/SILK/QWEN (Qwen fp16 rejected, Silk native fp16 scope as documented).
- `docs/QWEN.md`: verify Silk bf16/native/f32/fp16 rejection, distill constraints, flash-decode/INT8 opt-in, LoRA merge-on-Silk unsupported/no-silent-fallback statements align with matrix/LORA.
- `docs/DISTELBERT.md`: verify Silk precision/compare claims align with matrix; training parity wording aligns with #1568/SILK-PARITY.
- `docs/LORA.md`: already has claim boundary; verify NivaraChat merge-on-Silk unsupported and Silk adapter consumption wording consistent with matrix and sample READMEs.
- `docs/DECISION-MODELS.md`: verify Laya/Silk training/inference parity wording aligns with matrix (#1568/#1597 evidence boundaries).
- `samples/NivaraInference/README.md`: verify Silk flags/precision/native/fp16 rejection and mode claims align with matrix/CLI inventory; add guide link if helpful.
- `samples/NivaraFineTuning/README.md`: verify Silk device/no-fallback statements align; add guide/matrix link if helpful.
- `samples/NivaraChat/README.md`: verify `--silk` behavior, merge-on-Silk unsupported for LoRA adapter flows, and any parity claims align with matrix/LORA; add guide link if helpful.

Sweep rule: make minimal, factual edits; prefer linking to matrix for detailed status.

## Verification steps

- [ ] `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- [ ] `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` (ask before running long/full runs; this namespace is the docs gate target and may take ~25s+)
- [ ] If any gated C# snippet added/changed: confirm `EveryGatedBlock_CompilesWithoutErrors` passes in Docs run.
- [ ] If doc/citation counts changed: `DocsCoveragePins` updated with arithmetic in same commit.
- [ ] Targeted grep/read sanity check: new guide linked from `docs/SILK.md` and `docs/ACCELERATION.md`; no contradictions spotted against `docs/SILK-PARITY.md` for touched claims.
- [ ] G2 pre-deletion review: branch-as-a-whole + branch-vs-TODO; only then `git rm docs/TODO.md`.

## Planned commits

1. `docs: plan issue #1570 Silk API guide and docs sweep`
2. `docs: add Silk public API guide and cross-links` (guide + SILK/ACCELERATION links + DocsCoveragePins if needed)
3. `docs: align Silk docs and sample READMEs with parity matrix` (sweep edits; may be split by area if large)
4. `docs: remove TODO.md — plan executed` (only after G2 clears)

(Additional fix commits allowed if review/gates surface issues; re-run G2.)

## GitHub issues log

- [ ] (none yet — create immediately if deferred work/concern found during execution)

## Notes / risks

- Do not invent APIs; verify public signatures/ownership before documenting.
- Do not overclaim release certification; follow `Supported (best-effort / documented limits)` / `TBD` / `Not supported (by design)` language from matrix.
- New doc file means DocsCoveragePins ExpectedDocumentCount must be updated (AGENTS coupling rule).
- Avoid adding code citations unless needed (moves citation pins). Prefer linking to docs/matrix.
- Sample READMEs are large; keep edits targeted.
- I am in execution mode now (Plan mode exited by system update). I will still follow iterative-work G1/G2 rigor. Push/PR only with explicit confirmation (user already asked to push/create PR when ready - I will confirm at the natural checkpoint before pushing). Pushes are never done without confirmation.
