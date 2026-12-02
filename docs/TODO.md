# TODO — Issue #1570: Silk public API guide + docs consistency sweep

## Problem

Issue: https://github.com/khurram-uworx/Nivara/issues/1570 (open, milestone 1.5.5, labels: documentation, medium)

Part of Silk CPU/parity consistency (`docs/plan/SILK-CPU-PARITY.md`). Builds on #1556 (matrix, closed), #1567 (inference API consistency, closed), #1568 (non-LoRA training parity decisions, closed).

Goal: publish a clear Silk public API guide for common scenarios and do a docs consistency sweep so Silk claims match code and the parity matrix (`docs/SILK-PARITY.md`).

## Grounding (G1) — required before implementation

- [x] Ground plan via microsoft-learn MCP. Attempted; microsoft-learn is useful for Microsoft/Azure docs, not Silk.NET/OpenCL. Grounding for this issue relies primarily on source/code-memory + parity matrix + existing docs, which is the authoritative source here.
- [x] Navigate Silk public API via code-memory MCP (symbols/public visibility) and spot-check source files.
- [x] Verify parity-matrix claims in `docs/SILK-PARITY.md` and `docs/SILK-PARITY-EVIDENCE.md` against the docs being swept.
- [x] State blast radius and confirm no API invention. No blocking red flag requiring human decision; decisions recorded below.

### G1 findings

- microsoft-learn: not applicable for Silk.NET/OpenCL-specific API behavior; used code-memory/source + parity docs as source of truth.
- code-memory / source verification (spot-checked):
  - `SilkRuntime` (`src/Nivara.Extensions/Silk/SilkRuntime.cs`) is `public sealed unsafe class`, implements `IDisposable`; ctor `SilkRuntime(bool enableSubgroups = true, bool enableQueueProfiling = false)` builds context/program/kernels and throws (no CPU fallback) when no OpenCL GPU reachable. Exposes device/capability properties, buffer/upload/download/copy/set/run/finish helpers, `Dispose()`.
  - Session pattern: convenience public sessions own runtime + runner and dispose both (e.g. `SilkSmolLMSession` creates `SilkRuntime`, creates runner in try/catch disposing runtime on failure, `Dispose()` disposes runner then runtime; `SilkMobileNetV2Session` same pattern, has `Open(...)`).
  - Public session types seen: `SilkSmolLMSession`, `SilkQwenSession`, `SilkTinyShakespeareSession`, `SilkMobileNetV2Session`, `SilkResNet18Session`. `SilkModernBertSession` and `SilkLayaSession` appear internal in symbol scan — guide must not present them as public convenience APIs; document actual public seam/session/runner entrypoints as they exist.
  - Runners: many public (`SilkBertEncoderRunner`, `SilkSmolLMGpuRunner`, `SilkQwenGpuRunner`, `SilkModernBertGpuRunner`, `SilkLayaHeadGpuRunner`, vision runners, etc.); some internal (e.g. `SilkTinyShakespeareGpuRunner`). Vision runners are lower-level runtime-injected APIs; session wrappers own runtime (per SILK.md §13b / parity matrix #1567).
  - Trainers: `SilkDistilBertTrainer`, `SilkLlamaLoRATrainer`, `SilkModernBertHeadTrainer`, `SilkLayaHeadTrainer`, `SilkTinyShakespeareTrainer` are public (per scan).
  - Parity/behavior claims to preserve: no silent CPU fallback where promised (FineTuning `--silk` requires OpenCL, NivaraChat `--merge-adapter --silk` not supported clear error, LORA/SILK-PARITY wording); fp16/native/bf16 constraints per matrix; vision/TinyShakespeare intentional exceptions per matrix #1567.
- Decisions (low risk, recorded):
  - Create `docs/SILK-API-GUIDE.md` (separate short guide) and link from `docs/SILK.md` and `docs/ACCELERATION.md`; issue allows either, separate file keeps SILK.md deep-dive readable.
  - No C# fenced code blocks in new guide to avoid snippet-gate/classification churn; use plain text/inline code. Avoid adding `File.cs:NN` citations to keep citation pins stable.
  - New `docs/*.md` file requires `DocsCoveragePins.ExpectedDocumentCount` update (+1) and likely `ExpectedDocumentReferenceCount` update for new links; update arithmetic in same commit.
  - Keep claims factual and aligned to `docs/SILK-PARITY.md`; do not invent APIs or overclaim release certification.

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

- [x] `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` — passed.
- [x] `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` — passed (66/66, docs-1570-r2.trx).
- [x] No new gated C# snippets added (guide uses no fenced csharp blocks). `EveryGatedBlock_CompilesWithoutErrors` covered by docs namespace run.
- [x] `DocsCoveragePins.ExpectedDocumentCount` (+1, #1570) and `ExpectedDocumentReferenceCount` (+28, #1570) updated with arithmetic. Citation pins unchanged.
- [x] Sanity check: guide linked from `docs/SILK.md` and `docs/ACCELERATION.md`; scoped docs reviewed against `docs/SILK-PARITY.md`; stale vision fp16/narrow-path claims aligned.
- [x] G2 pre-deletion review: branch-as-a-whole + branch-vs-TODO reviewed; no unresolved red flags. Removing TODO in final commit.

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
