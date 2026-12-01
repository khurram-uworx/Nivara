# Plan: #1574 PerformanceTests machine-parsable output and agent regression workflow

## Problem

`tests/Nivara.PerformanceTests` is used for release perf evidence, but it is not easy for agents/humans to query release-to-release improvement/regression consistently from committed `release/vX.Y.Z/nivara-perf.json` files.

Issue: #1574 (khurram-uworx/Nivara). User request: create branch `khurram/1574`, implement, review DocsCoveragePins if needed, push/create PR, test PR test plan and fix issues, update PR with concluding comment.

## Current state

- Harness: `tests/Nivara.PerformanceTests/Program.cs`
  - `--json <path>` writes `HarnessReport` (`Runtime`, `Machine`, `Timestamp`, `Runs`, `Results[]`).
  - `ScenarioResult` has `Name, OpsPerSec, NsPerOp, BytesPerOp, Gen0PerOp` (`Program.cs:1251`).
  - Compare (`--compare`) matches rows by `Name`; missing baseline row is `NEW (no baseline row; not gated)`. Gating semantics: stable ops/s >= tolerance (default 90%), bandwidth-bound (`Qwen ` prefix) ops/s >= 25%, all rows B/op <= baseline*1.01, gen0 <= baseline+0.05. Exit 0 pass/1 fail/2 unreadable (`Program.cs:1196-1247`, `GateEvaluator.cs`).
  - JSON uses `JsonSerializerDefaults.Web` (camelCase), indented, `UnsafeRelaxedJsonEscaping`.
- Docs: `tests/Nivara.PerformanceTests/README.md` describes schema/workflow informally; `RELEASING.md` requires `release/vX.Y.Z/nivara-perf.json`.
- Existing consumers/artefacts: `release/regen_perf_table.py` reads `results[].name/opsPerSec/bytesPerOp/gen0PerOp`; release dirs contain versioned files like `nivara-perf-v1.5.4.json`; qwen baseline JSONs live under `tests/Nivara.PerformanceTests/*.json`.
- Tests: `tests/Nivara.Tests/PerfGate/GateEvaluatorTests.cs` covers GateEvaluator (linked compile).

## Gaps / acceptance criteria

1. **Stable scenario identity**: add stable `Id` (or versioned key) in JSON while keeping `Name` for display, or document strict rename policy.
2. **Schema/versioning**: add `SchemaVersion`/`FormatVersion` to JSON report so tooling can evolve safely.
3. **Comparison helper**: documented way (script or harness flag) to produce release-to-release comparison summary from two committed JSON files (markdown/JSON summary, top regressions/improvements by Δops%, B/op/gen0 changes), aligned with RELEASING rules (same machine/runtime caveats).
4. **Machine/runtime comparability hints**: emit structured fields more explicitly than current `Machine` string to reduce miscompares.
5. **Docs polish**: README clearly states which scenarios are bandwidth-bound (`Qwen …` prefix) and how that affects gating vs planning interpretation; final schema and comparison workflow unambiguous.
6. Keep `--compare` gating semantics unchanged unless explicitly discussed.
7. Prefer small, reviewable changes; avoid breaking existing `release/*/nivara-perf.json` consumers without migration note.

## Proposed changes

### A. Schema/model (Program.cs)

- Add `SchemaVersion` (int, const/current = 1) to `HarnessReport`.
- Add stable `Id` to `ScenarioResult`. Keep `Name` as display string.
- Add `Id` to `ScenarioDefinition`. Extend `Run(...)` with optional `string? id = null`; default id = deterministic slug from Name (lowercase, trim, non-alnum -> `-`, collapse/retrim dashes). Document: Id is the stable comparison key; display Name may change only if explicit Id is preserved/pinned; prefer explicit id when renaming.
- Add structured machine/runtime fields to `HarnessReport` while keeping `Machine` string for backward compat: e.g. `MachineDetail`/structured object or flat fields (`Cpu`, `LogicalProcessors`, `Architecture`, `Os`, `RuntimeVersion`/keep `Runtime`). Prefer additive flat/structured fields that serialize clearly in Web defaults; avoid breaking existing readers.
- `WriteJson` emits new fields. `JsonSerializerDefaults.Web` remains.

Code sketch:

```csharp
internal sealed record ScenarioDefinition(string Id, string Name, int Warmup, int Iterations, Func<Action> Create);

internal sealed record ScenarioResult(string Id, string Name, double OpsPerSec, double NsPerOp, double BytesPerOp, double Gen0PerOp);

internal sealed class HarnessReport
{
    public int SchemaVersion { get; set; } = CurrentSchemaVersion;
    public string Runtime { get; set; } = "";
    public string Machine { get; set; } = "";
    public MachineInfo MachineInfo { get; set; } = new();
    public DateTimeOffset Timestamp { get; set; }
    public int Runs { get; set; }
    public List<ScenarioResult> Results { get; set; } = [];
}

internal sealed class MachineInfo
{
    public string Cpu { get; set; } = "";
    public int LogicalProcessors { get; set; }
    public string Architecture { get; set; } = "";
    public string Os { get; set; } = "";
}
```

(Exact shape to be finalized during G1 grounding / implementation; keep additive and Web-camelCase friendly.)

### B. Compare compatibility

- When comparing, key baseline/current rows by `Id` when present; fall back to `Name` for old reports missing `Id`/SchemaVersion. This preserves behavior for existing JSON baselines.
- Keep gate criteria/thresholds/exit codes unchanged (`GateEvaluator` unchanged unless needed for reporting). `NEW (no baseline row; not gated)` behavior preserved.
- Comparison summary/report should surface Id and Name.

### C. Comparison helper

- Add a documented comparison command/script that reads two JSON files and emits markdown (default) or JSON summary: matched rows, missing/new rows, top regressions/improvements by Δops%, B/op and gen0 changes, machine/runtime comparability warnings (different machine/runtime/processor count/OS/arch => warn, do not claim numeric regression). 
- Preferred: small harness mode `--diff <a.json> <b.json>` or `--compare-report <baseline.json> --json-out/--markdown-out`? Need to fit existing arg parsing cleanly; alternatively `release/perf-diff.py` script. Decision: prefer a small Python script in `release/` or `tests/Nivara.PerformanceTests/`? `release/` fits release tooling; but a harness flag keeps logic near schema. Either satisfies "script or harness flag". I'll choose the least disruptive documented path after grounding (likely harness `--report <baseline.json>` / standalone `--diff` mode, or a `release/perf_diff.py`). 
- Update RELEASING/README with exact command.

### D. Docs / tooling

- `tests/Nivara.PerformanceTests/README.md`: document final schema (fields, types, Id strategy, SchemaVersion, compatibility), bandwidth-bound `Qwen ` prefix rule and how it affects gating vs planning interpretation, compare/gate workflow, diff/report workflow.
- `RELEASING.md`, `release/README.md`, `tests/README.md`: update any schema-sensitive wording if needed; add migration note for old JSON consumers.
- `release/regen_perf_table.py`: remains compatible (uses name/opsPerSec/bytesPerOp/gen0PerOp only) — verify, no change expected.
- Check `.github/PULL_REQUEST_TEMPLATE/release.md`, `release/TASK-TEMPLATE-BENCHMARKS.md`, `release/run-benchmarks.cmd` for name/schema assumptions.

### E. DocsCoveragePins / docs gates

- `docs/TODO.md` is plan file; excluded by scan (`DocSnippetExtractor.ScanExcludedDocuments`) — no pin change expected.
- No new `docs/*.md` file planned. README/RELEASING edits only.
- Before finalizing, run docs coverage/tests as required by AGENTS.

## Blast radius

- **Code**: `tests/Nivara.PerformanceTests/Program.cs` (schema types, Run/ScenarioDefinition, WriteJson, Compare, arg parsing, new diff/report helper), possibly new small file in `tests/Nivara.PerformanceTests/` or `release/`.
- **Tests**: `tests/Nivara.Tests/PerfGate/GateEvaluatorTests.cs` should be unaffected (GateEvaluator unchanged). May add/extend tests if there is existing harness test coverage pattern; otherwise validate by running harness commands / targeted tests.
- **Docs/tooling**: `tests/Nivara.PerformanceTests/README.md`, `RELEASING.md`, `release/README.md`, `tests/README.md`, maybe `release/regen_perf_table.py` comments only.
- **Artifacts/consumers**: existing `release/*/nivara-perf*.json` and `tests/Nivara.PerformanceTests/qwen-*.json` are old-schema; compare/report must read them (backward compat). New JSON gains fields.
- **Risk**: changing ScenarioResult record shape breaks positional construction/call sites inside Program.cs and any external consumer compiling against it (unlikely; internal to harness). Compare keying change is behavioral - must preserve gating semantics and old-baseline compatibility.

## Verification

- `dotnet build Nivara.slnx -c Release` (or at least affected projects) before commits as appropriate.
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` before PR.
- Ask before running `dotnet test`. Targeted: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~GateEvaluatorTests"`; docs gate if docs touched: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` only after asking/appropriate.
- Manual harness smoke: `dotnet run --project tests/Nivara.PerformanceTests -c Release -- --help` (if any), `--json` on a small `--only` subset, `--compare` old baseline vs new output, diff/report command on two JSON files, confirm old qwen baseline can be read.
- Check `release/regen_perf_table.py` still parses new JSON shape.

## Planned commits

1. `docs: plan #1574 PerformanceTests perf JSON workflow in TODO.md`
2. `feat: add schema version and stable scenario ids to perf harness JSON` (schema/model/Run/WriteJson/Compare compat)
3. `feat: add perf report diff helper for release JSON comparisons` (script or harness mode + docs)
4. `docs: document perf harness schema and comparison workflow` (README/RELEASING/release docs/migration notes)
5. `docs: remove TODO.md — plan executed` (only after G2 clear)

(Commit boundaries may be adjusted if needed; keep one logical change per commit.)

## GitHub issues log

- [ ] None yet.

Reminder: as each task executes, if you find deferred work or a concern, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record its number in the log — don't rely on memory or wait until the end of the plan, as compaction during execution can lose important items.
