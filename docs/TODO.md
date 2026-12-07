# TODO: #1675 Qwen worklog LoRA run-of-record (W5)

## Problem

Issue #1675 asks for a human-run run-of-record showing Qwen worklog base-vs-LoRA case-success (`x% -> y%`) with provenance. Runs are slow/heat-heavy (subcontinent), so the workflow must be one-shot, logged, and resumable without rerunning expensive completed steps.

Prereqs closed: #1672 (W1 metric), #1673 (W2 harness/report/provenance), #1674 (W4 docs). Plan reference: `docs/plan/FINETUNING-EVALS.md` (W5).

## Grounding / findings (G1)

- Code-memory (`SymbolRecord` sql) + source read: `Program.RunFtLora`/`RunFtLoraSilk`/`RunFtEval`/`RunFtEvalSilk`/`EvaluateSilkWorklogGeneration` (`samples/NivaraFineTuning/Program.cs`), `WorklogSftEvaluator`/`WorklogEvalMetrics` (`WorklogSftEvaluator.cs`), `WorklogSftGeneration` (`WorklogSftGeneration.cs`), `LoraSftRunReport` (`LoraSftRunReport.cs`), `WorklogLoraSftTrainer` (`WorklogLoraSftTrainer.cs`).
- W1/W2 present: case-success metric, per-case JSONL, provenance fields (dataset provenance hash, command line, timestamp, adapter SHA256, decode/max-new-tokens) are implemented.
- Qwen weights present locally (`samples/data/qwen2.5-0.5b-instruct/model.safetensors`); worklog dataset/provenance present (`samples/data/worklog/`).
- Rerun traps confirmed in code:
  1. Silk ft-lora saves adapter as `lora-adapter.json` (`RunFtLoraSilk`); CPU trainer saves `lora_adapters.json`. Script must use the Silk name.
  2. Silk ft-lora integrated eval already produces base-vs-adapted metrics when `--eval` is enabled; a 3rd separate ft-eval would duplicate 99x2 generations (~14 min heat) with no new evidence. Happy path = baseline ft-eval (base only) + ft-lora with integrated eval.
  3. Silk ft-lora report sets `InitialValLoss = BestValLoss = bestVal` and omits train-loss-per-epoch from loss curve (train loss computed but not stored). Provenance defect to fix before real run.
  4. Program captures no console log / status sentinel; reports overwrite. Runner script must own logging, status, validation, and idempotent skip-on-validated-output.

## Blast radius

- `samples/NivaraFineTuning/Program.cs` — Silk ft-lora report provenance fix only (initial val loss + train-loss curve). No behavior change to training/eval math.
- `release/` — new run-of-record scripts (`run-ft-eval-runofrecord.ps1`, `run-ft-eval-runofrecord.cmd`) and README note. No existing benchmark runner behavior changed.
- `tests/Nivara.Tests/FineTuning/*` — only if a targeted report test is needed for the fixed fields (prefer existing suite; keep small).
- Docs: no `docs/*.md` change planned (plan doc already exists); `DocsCoveragePins` unaffected unless a gated doc is added.

## Proposed changes

1. **Fix Silk ft-lora report provenance (Program.cs)**
   - Capture `initialValLoss` before the epoch loop.
   - Record per-epoch train loss alongside val loss.
   - Emit `InitialValLoss=initialValLoss`, `BestValLoss=bestVal`, and loss curve with train+val.
   - Keep all training/eval behavior unchanged.

2. **Add run-of-record runner scripts (release/)**
   - `release/run-ft-eval-runofrecord.ps1`: strict fail-fast; preflight (repo/commit, dotnet info, model+dataset presence/sizes, provenance copy, Release build, stale-status cleanup); smoke and full modes; writes under `release/vCurrent/ft-eval-runofrecord/`; captures `*> console.log` per step; validates report JSON/key fields + adapter SHA256; writes `run-summary.txt`; writes `status.txt` only on PASS; idempotent skip only when a step's validated PASS marker+artifacts exist.
   - `release/run-ft-eval-runofrecord.cmd`: thin cmd launcher (same pattern as other release runners) passing through to pwsh script.
   - Layout:
     - `preflight/env.txt`
     - `smoke/ft-eval-smoke/*`, `smoke/ft-lora-smoke/*`
     - `run/01-baseline-eval/*`, `run/02-lora-train-eval/*`
     - `run-summary.txt`, `status.txt` (PASS only)

3. **Canonical full-run commands (scripted)**
   - R1 baseline ft-eval (base only, 99): `--mode ft-eval --silk --precision native --max-new-tokens 128 --out-dir .../run/01-baseline-eval --per-case-out .../eval-cases.jsonl` (no adapter).
   - R2 ft-lora + integrated base-vs-adapted eval (99): `--mode ft-lora --silk --precision native --epochs 3 --max-len 256 --rank 8 --alpha 16 --targets q,v --seed 42 --max-new-tokens 128 --val-data samples/data/worklog/test.jsonl --out-dir .../run/02-lora-train-eval --per-case-out .../eval-cases.jsonl`.
   - No 3rd redundant eval. Recovery-only separate ft-eval with `--adapter .../lora-adapter.json` documented in script/comments.

4. **Smoke (supervised, before full run)**
   - S1: ft-eval `--max-examples 1`.
   - S2: ft-lora `--max-examples 1 --epochs 1 --max-len 128` (with eval) to confirm adapter name, per-case split, report fields, and the fixed initial/train-loss fields.
   - Inspect smoke artifacts; rerun only smoke after any fix. Full run only after G-smoke passes.

## Verification

- `dotnet build Nivara.slnx -c Release`
- Targeted tests (ask before running): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~WorklogSftEvaluatorTests|FullyQualifiedName~LoraSftRunReportTests|FullyQualifiedName~WorklogSftGenerationTests"`
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- Smoke script/mode run is human-run (GPU/heat) — not executed by agent; script validated by static inspection + `--help`/parse where safe.
- No full test suite / no 90-min Qwen run unless explicitly asked.

## Planned commits

1. `docs: plan #1675 Qwen worklog run-of-record in TODO.md`
2. `fix: record Silk ft-lora initial/train loss in run report`
3. `chore: add ft-eval run-of-record scripts for #1675`

(If smoke reveals a real gap, add a focused fix commit before G2.)

## GitHub issues log

- [ ] #1675 — run-of-record execution/evidence capture (this branch prepares the safe runner + fixes provenance gap; actual overnight run is human-executed).

Reminder: as each task executes, if you find deferred work or a concern outside this plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record its number here.

## PR / evidence handoff

- Push + PR only after G2 and explicit confirmation (user already requested PR creation/push in this session).
- PR test plan: build, targeted ft-eval/lora tests, format check, script static review; confirm no docs pin changes required.
- Actual 90-min Silk run remains human-run overnight using the generated script; results recorded back to #1675 with artifact paths/hashes (no numbers without artifacts).
