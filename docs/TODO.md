# Plan: NivaraChat `.nva` LoRA-adapter showcase for issue #1764

Branch: `khurram/1764` (off `main` @ `8d1a8ed8`, i.e. #1765 merged).

## Problem

Issue #1764: the verified Qwen2.5-0.5B worklog LoRA run-of-record (base 0/99 → adapted
96/99, Silk/iGPU 2026-12-09) lives in `release/vCurrent/ft-eval-runofrecord/`, but
`NivaraChat` only exposes adapter loading as a flag-level touchpoint (`--adapter` /
`--merge-adapter`). There is no discoverable demo that *shows* the adapter doing something,
and no in-repo consumer of the committed canonical `.nva`.

Deliverable: a discoverable `--qwen worklog` sub-mode (plus a menu entry) that loads the
committed adapter over in-process Qwen, runs the worklog prompts greedy/deterministic, and
shows base vs adapted — where the adapted model's Hermes `LogTime` call is executed as a
real Microsoft.Extensions.AI (MEAI) tool call (`AIFunction` + `FunctionInvokingChatClient`),
not just printed.

## Constraints / decisions already settled

- `.nva` only (`Nivara.AI.LoraAdapterIO`); no other adapter formats, no new third-party deps.
- Model scope: **Qwen only**. `--smollm` keeps its existing `--adapter` touchpoint; no
  `worklog` sub-mode there (no committed SmolLM worklog adapter).
- Demo input: first N cases of `samples/data/worklog/test.jsonl` (default 6), plus
  `--text "<free-form>"` for arbitrary user input.
- Greedy/deterministic only (temperature 0, fixed stop ids), matching the run-of-record.
- **MEAI owns dispatch**: a thin `WorklogToolCallClient : DelegatingChatClient` translates the
  adapter's Hermes output into `FunctionCallContent`, then `FunctionInvokingChatClient`
  invokes the `LogTime` `AIFunction`. `MaximumIterationsPerRequest = 2`; iteration 2 is
  intercepted so MEAI never asks the adapter for an untrained `<tool_response>` turn.
- Default first-N is honest: case 0 is a known run-of-record miss, so adapted shows 3/4 at
  `--max-cases 4`. The README states this rather than hiding it.
- Backend boundaries unchanged: `--merge-adapter --silk` stays unsupported (no silent CPU
  fallback).
- Claim scope: worklog `LogTime` domain only — not a general tool-calling claim.

## Proposed changes

### 1. Adapter artifact (committed copy)

- Copy `release/vCurrent/ft-eval-runofrecord/run/02-lora-train-eval/lora-adapter.nva`
  (2,180,244 bytes, SHA256 `7522dff1…a9e2d6`) → `samples/data/worklog/lora-adapter.nva`.
- Verify SHA256 after copy.
- `samples/data/worklog/` is already tracked and `.nva` is not gitignored; add an explicit
  `*.nva binary` rule to `.gitattributes`.
- Document source/config/SHA in `samples/data/worklog/README.md`.

### 2. `samples/NivaraChat/Qwen/WorklogShowcase.cs` (new, `internal`)

- `WorklogCase` (system, user, expected assistant, expected calls, expected clarification).
- Hermes parser mirroring `WorklogSftEvaluator.ParseLogTimeCalls`:
  `<tool_call>…<function>LogTime</function>…<parameter=name>value</parameter>…</tool_call>`,
  plus `IsClarification`; order-insensitive multiset `Matches` for success reporting.
- `WorklogToolCallClient : DelegatingChatClient`:
  - no `FunctionResultContent` in history → call inner Qwen client, capture decoded text via
    `turnCallback`, parse Hermes → `FunctionCallContent("LogTime", {ticket,hours,date})`;
    no calls → return `TextContent` (base replies / clarifications);
  - `FunctionResultContent` present → return a neutral final assistant message without
    re-generating.
- `CreateLogTimeFunction(Action<string>? sink = null)` using `AIFunctionFactory.Create` over a
  named `LogTime(string ticket, decimal hours, string date)` that emits
  `[LogTime] UI-77 · 4h · 2026-07-11` (sink lets tests capture; default `Console.WriteLine`).
- `RunCpu(...)` / `RunSilk(...)`:
  - base pass on one loaded model → apply adapter (`LoraCpuApplier.Apply` /
    `session.LoadAdapterBundle`, which calls `ReleaseAllLora` first) → adapted pass;
  - load/validate the adapter with `LoraAdapterIO.Validate(artifact,
    expectedBaseModelId: "qwen2.5-0.5b-instruct")`, require `Manifest.Template == "qwen"`,
    print path/rank/alpha/targets;
  - force greedy (`temperature 0`, `topP 1`, `seed 42`);
  - `--text` runs one custom prompt with the dataset's system message instead of the set.
- Lifecycle: `CausalLmGenerator` resets the KV cache at the start of each generate, so
  sequential base → adapted passes on one model/session are safe. A `SilkQwenChatClient`
  disposes the session on `Dispose()`, so per-pass clients are not disposed — the caller
  disposes `SilkQwenSession` once in `finally`.

### 3. `samples/NivaraChat/Qwen/QwenMode.cs`

- Allow `worklog` in the sub-mode allow-list, usage, and help.
- New options: `--worklog-data <path>` (default `samples/data/worklog/test.jsonl`),
  `--max-cases <n>` (default 6, validate `>= 1`); `--adapter` overrides the committed
  `samples/data/worklog/lora-adapter.nva` default.
- Fail loudly (exit 1) before model load for: `--merge-adapter` with `worklog`,
  `--temperature`/`--top-p`/`--seed` with `worklog` (greedy is fixed), `--max-cases < 1`.
- CPU: branch to `WorklogShowcase.RunCpu` **before** the existing adapter-apply block (so the
  base pass runs unadapted).
- Silk: branch to `WorklogShowcase.RunSilk` **before** the existing `LoadAdapterBundle` block;
  `try/finally { session.Dispose(); }`.
- Make `ApplyCpuAdapter`, `ParseCpuTargets`, `GetRepoRoot` reusable (`internal`).
- Missing adapter/data → actionable stderr + exit 1.

### 4. `samples/NivaraChat/Program.cs`

- Menu item `7. Worklog LoRA — committed worklog adapter, base vs adapted LogTime calls`
  → `QwenMode.Run(new[] { "worklog" })`.
- Update the top-level `--qwen` usage line to mention `worklog`.

### 5. Docs

- `samples/NivaraChat/README.md`: new subsection under the LoRA touchpoint with exact
  commands (CPU, `--silk`, `--text`, `--adapter`, `--max-cases`), what the MEAI
  `AIFunction`/`FunctionInvokingChatClient` path does, committed adapter path + SHA, honest
  run-of-record scope (0/99 → 96/99; worklog `LogTime` only; case 0 known miss), and
  cross-links to `../NivaraFineTuning/LORA-TUNING.md`, `docs/LORA.md`, `docs/QWEN.md`.
- `samples/NivaraFineTuning/LORA-TUNING.md`: add the one-command NivaraChat showcase under
  "Adapter format and how to use it".
- `samples/data/worklog/README.md`: list `lora-adapter.nva` with source/SHA/config and the
  `--qwen worklog` pointer.

### 6. Tests

- `tests/Nivara.Tests/NivaraChat/WorklogShowcaseTests.cs` (fast, no model):
  Hermes parse (single/multi/malformed), clarification heuristic, order-insensitive match,
  `LogTime` `AIFunction` invocation with a capture sink.
- `NivaraChatCliArgumentTests`: `worklog --merge-adapter` rejected, `worklog --temperature`
  rejected, `--max-cases 0` rejected; README contains `--qwen worklog` and the committed
  adapter path.
- Provenance guard: SHA256 of `samples/data/worklog/lora-adapter.nva` equals `7522dff1…a9e2d6`
  (pins the artifact; ~2 MB hash).

## Blast radius

- `samples/NivaraChat/` (`QwenMode.cs`, new `Qwen/WorklogShowcase.cs`, `Program.cs`,
  `README.md`) — sample-only; `NivaraChat` has `InternalsVisibleTo` from `Nivara.Samples`, so
  it can reuse `QwenChatClient`/`QwenChatTemplate`/`QwenIds` internals.
- `samples/data/worklog/` (+2.18 MB committed binary + README note).
- `samples/NivaraFineTuning/LORA-TUNING.md` (docs only).
- `tests/Nivara.Tests/NivaraChat/` (new + extended tests).
- No `src/` changes, no public API change, no package-version change.
- Docs pins: adding a sample README section with `docs/*.md` links can move
  `DocReferenceTests`; new docs files are not added, so document/citation pins should not
  move. Re-check pins before the PR.

## Verification

- `dotnet build samples/NivaraChat/NivaraChat.csproj -c Release`
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~NivaraChat"`
- `dotnet test … --filter "FullyQualifiedName~Nivara.Tests.Docs"` (sample READMEs are scanned)
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- Smoke demo (`--silk --max-cases 4` and a CPU run) — slow; human-run or human-approved,
  capture under `release/vCurrent/worklog-showcase/`.
- Full filtered suite only with explicit human approval.

## Planned commits

1. `docs: plan NivaraChat LoRA adapter showcase in TODO.md`
2. `Add committed worklog LoRA adapter artifact` (`.nva` copy + `.gitattributes` +
   `samples/data/worklog/README.md`)
3. `Add worklog LoRA showcase with MEAI tool dispatch` (`WorklogShowcase.cs`)
4. `Wire --qwen worklog sub-mode and menu entry` (`QwenMode.cs`, `Program.cs`)
5. `Document the worklog LoRA showcase` (NivaraChat README + LORA-TUNING)
6. `Test worklog showcase parsing and CLI contract`
7. `docs: remove TODO.md — plan executed`

## GitHub issues log

- (none yet)
