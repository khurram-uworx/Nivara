# TODO: #1674 Fine-tuning eval harness docs (W4)

## Problem

Issue #1674 (milestone 1.5.6): the Qwen + worklog LoRA before/after evaluation harness exists in code (W1 #1672 case-success metric, W2 #1673 report/provenance surfacing on branch `khurram/1673`) but is not documented as a discoverable, runnable, honest harness. `samples/NivaraFineTuning/README.md` and `LORA-TUNING.md` lack the explicit metric definition, canonical Qwen worklog commands, report-reading guide, and limits.

Depends on W1 (#1672, closed) and W2 (#1673, done on this branch) for final field/command names. This branch is based on `khurram/1673` and PR will target `khurram/1673`.

## Grounding / reality check (W2 final names)

Code-memory symbols (sql_query/trace_dependency): `WorklogEvalMetrics` record + `WorklogSftEvaluator.Evaluate` (`samples/NivaraFineTuning/WorklogSftEvaluator.cs`), `WorklogSftGeneration.Evaluate` (`WorklogSftGeneration.cs`), `Program.RunFtEval/RunFtEvalSilk/EvaluateSilkWorklogGeneration/PrintWorklogEvalSummary/FormatWorklogEvalDeltas/PerCasePath` + `RunFtLora/RunFtLoraSilk` (`Program.cs`), `LoraSftRunReport` (`LoraSftRunReport.cs`). Relationships: eval flow runs through Program -> WorklogSftGeneration -> WorklogSftEvaluator; report carries `BaseWorklogMetrics`/`AdaptedWorklogMetrics`.

W2-final behavior (verified in code):
- Headline metric: `WorklogEvalMetrics.CaseSuccessCorrect/CaseSuccessTotal/CaseSuccessRate`; `ToReport()` leads with `case_success`. Definition: tool-call case (`ExpectedClarification == false`) succeeds only when structurally valid tool-call response AND predicted `LogTime` calls exactly match expected as multiset of `(ticket,hours,date)` with correct count; clarification case (`ExpectedClarification == true`) succeeds only when clarification AND no `LogTime` tool call.
- Console: `PrintWorklogEvalSummary` prints `Tool-call/behavior success (base|adapted): X/Y (P%)` and `FormatCaseSuccessDelta` prints `Delta: +R pp (x% -> y%)`; then component `ToReport(...)` blocks; then `FormatWorklogEvalDeltas` text (`case_success` in pp + component pp/percent lines).
- Report JSON (additive): includes `baseWorklogMetrics`/`adaptedWorklogMetrics`, `baseMetrics`/`adaptedMetrics`, `evalDeltas`, and provenance fields `datasetPath`, `datasetName`, `datasetProvenanceHash` (from nearby `provenance.json`), `decodeMode` (`greedy`), `evalMaxNewTokens`, `timestampUtc`, `commandLine`; plus existing config/adapter/loss/memory fields.
- Report MD: top `## Summary` (headline base/adapted + delta), then config, `## Provenance`, params/training/memory/adapter/eval/metric blocks/deltas/parity.
- Per-case: `--per-case-out <path>`; when comparing base+adapted writes `<name>.base<ext>` and `<name>.adapted<ext>` (`.jsonl` default ext); base-only writes the given path.
- CLI flags (Program.cs): `--mode ft-eval|ft-lora`, `--model-dir`, `--test-data`/`--val-data`/`--train-data`, `--template qwen|smollm`, `--max-new-tokens` (default 128), `--adapter`, `--out-dir`, `--per-case-out`, `--silk`, `--eval/--no-eval` (ft-lora default on), `--max-examples`, `--max-len`, etc. ft-lora default out `data/worklog/lora-output`; ft-eval report defaults next to adapter/out-dir.
- Data/provenance: `samples/data/worklog/train.jsonl`, `test.jsonl`, `provenance.json` (deterministic).

## Proposed changes

1. **`samples/NivaraFineTuning/LORA-TUNING.md`** — add `## Evaluation harness (Qwen worklog LoRA)` section (or expand Evaluation) containing:
   - what "tool-call/behavior case success" means (explicit definition; component metrics are diagnostic).
   - canonical Qwen + worklog commands (human-run, `-c Release`): baseline `ft-eval` (no adapter), `ft-lora` (train + integrated eval), base-vs-adapted `ft-eval` with `--adapter` (use actual adapter filename produced by ft-lora: `lora_adapters.json` in out-dir; note bundle format). Include `--test-data samples/data/worklog/test.jsonl`, `--template qwen`, `--max-new-tokens 128`.
   - how to read JSON/MD report: Summary headline (base/adapted X/Y P% + delta pp `x% -> y%`), component breakdown (`case_success` + valid_structure/ticket/hours/date/multi_ticket/clarification/convention), `evalDeltas`, provenance fields/section, per-case JSONL option and naming.
   - honest limits/non-goals: synthetic deterministic worklog domain (controlled in-domain split), greedy decode, small-model/template-specific, structure != semantic/business intent, base prompt-sensitivity is part of baseline, not general tool-calling/agent/multi-turn/sampling benchmark, reproducibility conditional, slow/human-run (no agent polling / no unprompted long runs). No x%/y% numbers without a run-of-record artifact with provenance.
   - Silk note: `--silk` is separate backend (OpenCL required, fails clearly, no CPU fallback); do not mix CPU and Silk numbers in one before/after claim without labeling backend.

2. **`samples/NivaraFineTuning/README.md`** — add a short "Evaluation harness" subsection/pointer under Track B / Quick start that points to LORA-TUNING.md and states the headline metric name + honesty constraints (no numbers without run-of-record artifact, domain-specific). Keep README concise.

3. **No `docs/` changes.** No x%/y% run-of-record numbers. No model weights. If command/flag names differ from plan text, docs follow code (they do).

## Blast radius

- Only `samples/NivaraFineTuning/README.md` and `samples/NivaraFineTuning/LORA-TUNING.md` (sample documentation). No `src/` code, no tests, no `docs/` docs, no public API.
- No DocsCoveragePins impact: pins cover `docs/*.md` citations/counts (per AGENTS.md / `DocsCoverageTests`); samples docs are outside that scope.
- Risk: doc drift from real CLI/report names. Mitigated by grounding against current code (W2) and verifying flags/field names in text.

## Verification

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` (before commit/PR; CI-enforced).
- Docs namespace tests not required (no `docs/` changes) — confirm by diff.
- Review DocsCoveragePins only if `docs/` changed (not expected).
- Manual sanity: commands/flags/field names match `Program.cs`/`LoraSftRunReport.cs`/`WorklogSftEvaluator.cs`.
- Ask before running any `dotnet test` / long-running command. No full test suite.

## Planned commits

1. `docs: plan #1674 fine-tuning eval harness docs` (this file)
2. `docs(samples): document worklog fine-tuning eval harness` (README + LORA-TUNING)
3. (only if needed) follow-up fix from review
4. `docs: remove TODO.md — plan executed` (only after G2 reviews clear)

## GitHub issues log

- [ ] #1674 — Fine-tuning eval: document Qwen worklog evaluation harness (W4) (this task)
- [x] #1673 — W2 harness/report/provenance (dependency; done on base branch)
- [x] #1672 — W1 case-success metric (dependency; closed)

No deferred work identified during planning; create issue immediately if discovered during execution.
