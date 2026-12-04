# Fine-tuning evaluation harness (worklog tool-call SFT)

**Status:** plan, drafted 2026-12-05. Not executed as a run-of-record; partial eval infrastructure exists in `samples/NivaraFineTuning`.
**Scope:** `samples/NivaraFineTuning` and its tests/docs. No `src/` library behavior changes required for the core harness (only sample + report + test changes expected).
**Related:** #1016 (v1.5.6 release umbrella), #1637 (LoRA showcase / NivaraFineTuning), #1619 (NivaraChat eval harness for RAG scenarios — reference shape).
**Tracking issues:** #1672 (W1 metric), #1673 (W2 harness/report/provenance), #1674 (W4 docs), #1675 (W5 run-of-record). Completing these issues completes this plan.

## Context

We added an evaluation harness for RAG scenarios in NivaraChat (`--rag-eval`, tracked in issue #1630) and we added the native-weights / LoRA SFT story in NivaraFineTuning (Qwen2.5-0.5B-Instruct headline, SmolLM-135M verification; worklog `LogTime` tool-call domain).

The missing piece is a clear, reproducible **before/after** evaluation story for fine-tuning:

> run base Qwen on worklog cases → measure tool-call/behavior success rate (x%) → fine-tune with LoRA → measure again (y%) → report delta with evidence.

This plan defines that harness with the same discipline as the RAG eval plan: honest limits first, explicit metric definition, deterministic inputs, reproducible commands, and a report that can be trusted.

---

## Honest limits (read these first)

1. **Domain-specific, not general tool-calling.** This measures the worklog `LogTime` schema (`ticket`, `hours`, `date`) rendered through the Qwen/SmolLM chat templates. A gain here does not imply general agent or tool-use improvement.
2. **Synthetic deterministic eval set.** `samples/data/worklog/test.jsonl` is generated deterministically (`WorklogSftDataset.GenerateSynthetic`, provenance in `samples/data/worklog/provenance.json`). Good for regression and showcase; not a real-user distribution.
3. **Small model + greedy decode.** Results depend on model checkpoint, template, max length/new tokens, and greedy decoding. This is not a sampling-robustness or multi-model benchmark.
4. **Structure is not the same as semantic success.** A parseable tool call can still be wrong; field-correct but wrong business intent is out of scope for this schema. The headline metric must be defined (see Evaluation design).
5. **Base-model prompt sensitivity is part of the measurement.** A base (non-SFT) model may emit non-conforming text. That is a real baseline gap, but the report must not describe it as “tool calls failed” without showing the defined metric.
6. **No leakage claim beyond the controlled split.** Train/test are deterministic disjoint splits from the same generator (same provenance policy, different split). Report this as controlled in-domain evaluation, not out-of-distribution proof.
7. **Reproducibility is conditional.** Same dataset + same model weights + same template/decoding + same adapter + same code path is expected to reproduce. Different model downloads/quantization/runtime/build config can move numbers. Run-of-record claims require a committed report with provenance.
8. **Slow / human-run.** Qwen inference and LoRA training are slow. Runs are human-run, captured to files; agents must not poll or run long benchmarks unprompted (AGENTS.md).

---

## 1. What exists, and what is missing

### What exists (verified)

| Area | Current state | Notes |
| --- | --- | --- |
| Eval metric logic | `samples/NivaraFineTuning/WorklogSftEvaluator.cs` (`ParseLogTimeCalls`, `IsClarification`, `Evaluate`) computes valid structure, ticket/hours/date accuracy, multi-ticket exactness, clarification accuracy, convention accuracy. | No single headline “case success / successful tool call” metric. |
| Generation eval | `samples/NivaraFineTuning/WorklogSftGeneration.cs` renders eval prompts (Qwen/SmolLM template), generates greedy output (CPU model or delegate/cached Silk path), decodes, evaluates. | Reusable; already used by ft-eval and ft-lora. |
| CLI eval mode | `Program.RunFtEval` / `RunFtEvalSilk` evaluate base and optionally adapted model (`--adapter`) on `test.jsonl`; print metrics and deltas; write `ft-eval-report.json` + `ft-eval-report.md`. | Works, but framed as field breakdown, not a named “harness” with headline success rate. |
| Training-time eval | `Program.RunFtLora` / `RunFtLoraSilk` train LoRA and (default `--eval`) evaluate base vs adapted, then write `ft-lora-report.json` + `.md`. | Good integration; should share the same headline metric/report shape. |
| Report model | `samples/NivaraFineTuning/LoraSftRunReport.cs` stores config, params, loss curve, base/adapted metrics (`WorklogEvalMetrics`), deltas, adapter hash/path, memory budget note. | Missing headline success field(s) and dataset/provenance/decode metadata. |
| Dataset | `samples/data/worklog/train.jsonl` (351), `test.jsonl` (99), `provenance.json` (deterministic seed/baseDate/ratios/hash). | Fixed, reviewable, deterministic. |
| Tests | `tests/Nivara.Tests/FineTuning/WorklogSftEvaluatorTests.cs`, `LoraSftRunReportTests.cs` (and related fine-tuning tests). | Must be extended for new metric/report fields; do not weaken existing cases. |

### Gaps

- No explicit **headline metric** named/reported as tool-call/behavior success rate.
- No single **evaluation harness contract** (what “success” means, canonical command, expected artifacts, provenance).
- Report lacks **dataset/provenance/decode/command** metadata needed for run-of-record claims.
- No optional **per-case output** for debugging failures (which cases regressed and why).
- Docs do not present the Qwen + worklog before/after story as an evaluation harness.

---

## 2. Evaluation design

### 2.1 Headline metric (definition fixed before implementation)

Add a first-class case-success metric to `WorklogEvalMetrics` (code name: `CaseSuccess` / exact-match counters; report label: “tool-call/behavior success”).

A case is **successful** when output matches the expected behavior for that case:

- **Tool-call case** (`ExpectedClarification == false`): prediction is structurally valid for a tool-call response and the predicted `LogTime` calls exactly match expected calls as a multiset of `(ticket, hours, date)` with correct count. (This implies ticket/hours/date correctness and correct multi-ticket handling.)
- **Clarification case** (`ExpectedClarification == true`): prediction is a clarification and contains no `LogTime` tool call.

A case is **unsuccessful** otherwise.

Reported values:

- `case_success = passed / total` (headline, overall).
- Existing component rates remain: `valid_structure`, `ticket`, `hours`, `date`, `multi_ticket`, `clarification`, `convention`.
- Slices in report/console (derived from existing totals): tool-call cases, clarification cases, multi-ticket cases, convention cases.

This makes the showcase claim precise:

> Base Qwen: `X/Y` case success (`P%`). After LoRA: `X/Y` case success (`Q%`). Delta: `+R pp`.

“Tool-call success” is the user-facing shorthand in docs; the report must include the definition above.

### 2.2 Comparison

The harness compares two configurations on the same fixed eval set:

| Configuration | Meaning |
| --- | --- |
| `base` | Base Qwen/SmolLM model, no adapter, greedy decode, worklog eval prompt template. |
| `adapted` | Same base model + LoRA adapter bundle (`nivara-lora-sft-adapters-v1`) loaded, greedy decode. |

Primary claim is **paired by dataset** (same cases, same order): report per-case success and aggregate delta. No statistical test is required for the 99-case synthetic showcase unless a larger real eval set is introduced later.

### 2.3 Dataset / strata

Use the committed deterministic worklog split as-is:

| Split | Path | Purpose |
| --- | --- | --- |
| Train | `samples/data/worklog/train.jsonl` | LoRA SFT training (existing). |
| Eval/Test | `samples/data/worklog/test.jsonl` | Fixed harness evaluation (99 cases). |
| Provenance | `samples/data/worklog/provenance.json` | Deterministic generation metadata/hash. |

Report slices by case kind (not new files): tool-call, clarification, multi-ticket, convention. The headline is overall case success; slices diagnose where gains come from.

### 2.4 Reproducibility contract

A run is comparable when these are identical:

| Element | Source |
| --- | --- |
| Eval cases + order | `samples/data/worklog/test.jsonl` |
| Dataset provenance | `samples/data/worklog/provenance.json` (hash/seed/baseDate/ratios recorded) |
| Model | model dir / model id (Qwen2.5-0.5B-Instruct headline) |
| Template/decode | template (`qwen`), greedy decode, `maxNewTokens`, max length |
| Adapter | adapter path + SHA256 (for adapted runs) |
| Code | git commit / build version (record in report) |

The report must record these fields. A run without provenance fields is a demo run, not a run-of-record.

---

## 3. Work items

### W0 — Decision gate (no code)

- Confirm headline metric definition: case success = exact expected behavior (tool-call exact tuple multiset match; clarification = clarification with no tool call).
- Confirm headline showcase: Qwen2.5-0.5B-Instruct + `samples/data/worklog/test.jsonl`.
- Confirm claim boundary text: “worklog LogTime tool-call/behavior success”, not general tool use.
- Decide run-of-record artifact policy: local-only report vs committed report under a decided path.

### W1 — Headline metric in evaluator (code + tests)

- Extend `WorklogEvalMetrics` with case-success counters/rate (additive; preserve existing fields/JSON names).
- Update `WorklogSftEvaluator.Evaluate` to compute case success per definition.
- Update `ToReport()` to lead with `case_success` and keep component breakdown.
- Tests in `WorklogSftEvaluatorTests`: perfect case, wrong field, missing multi-ticket call, clarification success/failure, malformed tool call, convention mismatch; existing tests remain valid.

### W2 — Harness/report surfacing (code + tests)

- `ft-eval` console output: headline “Tool-call/behavior success” for base/adapted + delta, then component table/lines.
- `ft-lora` integrated eval: same headline metric and same report fields.
- `LoraSftRunReport`: additive provenance fields (dataset path/name/hash or provenance hash, eval max new tokens, decode mode=`greedy`, command/argv snapshot optional, report timestamp UTC, code/runtime note). Keep JSON backward compatible (new nullable fields).
- Markdown report: top Summary block with before/after success and delta; keep existing sections.
- Tests: report round-trip / markdown contains summary + case-success fields.

### W3 — Per-case evidence (optional but recommended)

- Add optional per-case JSONL output (e.g. `--per-case-out <path>` or `eval-cases.jsonl` in out dir): index/id, case kind, expected, predicted text, parsed calls, success/failure, reason.
- Keep default off or write only when path provided to avoid noisy outputs.
- Test: per-case writer emits one record per eval case and marks success/failure consistently with aggregate.

### W4 — Docs / showcase

- Update `samples/NivaraFineTuning/README.md` and `LORA-TUNING.md` with an “Evaluation harness” section:
  - metric definition (one paragraph, explicit)
  - canonical Qwen commands (base, ft-lora, base-vs-adapted ft-eval)
  - how to read the report
  - honest limits
- If W0 chooses committed run-of-record: add a small `samples/NivaraFineTuning/EVAL.md` or report artifact with provenance and exact command; do not claim numbers without the artifact.

### W5 — Run-of-record (human-run, gated)

- Human runs canonical Qwen commands on a pinned environment and captures output/report files.
- Review numbers against G2 (sanity: adapted >= base on case success for the intended demo; if not, investigate before publishing).
- If committing report, include provenance and adapter hash; do not commit model weights.

---

## 4. Commands (canonical, human-run)

All commands are slow/model-dependent; run explicitly and capture logs/reports to files.

```powershell
# 1) Baseline eval (base model, no adapter)
dotnet run -c Release --project samples/NivaraFineTuning -- --mode ft-eval `
  --model-dir samples/data/qwen2.5-0.5b-instruct `
  --test-data samples/data/worklog/test.jsonl `
  --template qwen --max-new-tokens 128 `
  --out-dir out/worklog-eval-base

# 2) LoRA fine-tune (Qwen headline path)
dotnet run -c Release --project samples/NivaraFineTuning -- --mode ft-lora `
  --model-dir samples/data/qwen2.5-0.5b-instruct `
  --train-data samples/data/worklog/train.jsonl `
  --val-data samples/data/worklog/test.jsonl `
  --template qwen --epochs 3 --max-len 256 `
  --rank 8 --alpha 16 --targets q,v --seed 42 `
  --out-dir out/worklog-lora-qwen

# 3) Before/after eval (base vs adapted)
dotnet run -c Release --project samples/NivaraFineTuning -- --mode ft-eval `
  --model-dir samples/data/qwen2.5-0.5b-instruct `
  --test-data samples/data/worklog/test.jsonl `
  --template qwen --max-new-tokens 128 `
  --adapter out/worklog-lora-qwen/lora_adapters.json `
  --out-dir out/worklog-eval-qwen
```

Notes:
- Verify flag names against `--help` before publishing; adjust if CLI names differ.
- Add `--silk` only on a machine with working OpenCL and after CPU baseline is understood (Silk path has no CPU fallback).
- For smoke checks during development use `--max-examples` small values, but do not label smoke numbers as run-of-record.

---

## 5. Gates

| Gate | Question | Blocks |
| --- | --- | --- |
| G0 | Is the metric definition (“case success”) agreed? | W1 |
| G1 | Does the harness report base/adapted/delta with provenance on the fixed test set? | W5 / any public claim |
| G2 | Is the run-of-record reviewed (numbers sane, no parser artifact, adapter/model/data provenance recorded)? | README/release/blog claims |

Verification for code changes:

```powershell
dotnet build Nivara.slnx -c Release
dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~WorklogSftEvaluatorTests|FullyQualifiedName~LoraSftRunReportTests|FullyQualifiedName~WorklogSftGenerationTests"
dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore
```

If docs under `docs/` change, also run the Docs namespace tests per AGENTS.md:

```powershell
dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"
```

Do not run the full test suite unprompted.

---

## 6. Artifacts

| Artifact | Location | Commit? |
| --- | --- | --- |
| Plan | `docs/plan/FINETUNING-EVALS.md` | Yes (this file) |
| Eval report (JSON/MD) | `out/...` (local) or agreed `samples/`/`release/` path | Local by default; commit only as run-of-record with provenance |
| Per-case JSONL (optional) | `out/...` | No (debug artifact) |
| Adapter bundle | `out/worklog-lora-qwen/lora_adapters.json` (local) | No by default (large/generated; hash recorded in report) |
| Dataset + provenance | `samples/data/worklog/*` | Already committed |

If a run-of-record report is committed, it must include: model id/dir, dataset provenance hash, eval count, template, decode settings, base/adapted case success + components, delta, adapter SHA256, command, timestamp, commit.

---

## 7. Risks and follow-ups

- **Metric gaming / ambiguity:** “valid structure” alone can overstate success. The headline must use case-success (exact match / expected behavior), with components for diagnosis.
- **Template/tokenizer drift:** prompt rendering or stop-token changes can shift results; covered by tests and provenance fields.
- **Adapter/base mismatch:** loader validates shapes/rank/targets; report must record adapter hash and config.
- **Small synthetic set:** good for regression, limited for generalization. Follow-up: curated real anonymized worklog cases (human-reviewed) as a separate stratum/file.
- **Silk/CPU parity:** Silk eval exists but is a different backend; do not mix CPU and Silk numbers in one before/after claim without labeling backend.
- **Out of scope:** general tool-calling benchmarks, multi-turn agent eval, non-worklog schemas, sampling/temperature sweeps, automatic model download/provisioning.

---

## 8. Acceptance criteria

- `WorklogEvalMetrics` exposes a defined case-success metric; evaluator computes it; tests cover success/failure/clarification/multi-ticket cases.
- `ft-eval` reports base (and adapted when provided) with headline case-success rate + delta + component metrics.
- `ft-lora` integrated eval uses the same metric/report shape.
- JSON/MD report records enough provenance to reproduce/compare runs (dataset, model, template, decode, adapter hash when present).
- Docs explain the metric, commands, and limits; no unqualified general tool-calling claims.
- Canonical Qwen worklog run can be executed by a human to produce a base-vs-adapted report showing `x% -> y%` case success.
- Targeted tests, build, and whitespace gate pass; Docs tests pass when docs change.

---

## 9. Suggested next-release cut

| Wave | Include now? | Rationale |
| --- | --- | --- |
| W0 | Yes | Locks definition and avoids misleading “success” claims. |
| W1 | Yes | Small code/test change; enables the headline number. |
| W2 | Yes | Makes ft-eval/ft-lora tell the before/after story clearly. |
| W3 | Maybe | Helpful for debugging; low risk if optional. |
| W4 | Yes | Needed for the showcase to be discoverable and honest. |
| W5 | Human-run, when model/data available | Produces the actual x% -> y% evidence; do not fake it. |
