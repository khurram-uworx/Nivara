# TODO: Broaden SampleArgs adoption for consistent CLI parsing (#1704)

## Problem

Issue #1704 (milestone 1.5.7): `samples/Nivara.Samples/SampleArgs.cs` was introduced during #1696 and adopted only for NivaraVdm/NivaraChat embedder paths. Other samples still use ad-hoc CLI parsing (manual loops/switches, inconsistent missing-value handling, duplicated int/float/double parsing), which makes behavior inconsistent and easy to drift.

Constraints from issue:
- Keep behavior explicit; no silent defaults where samples require user choice.
- Do not break sample-specific modes unless documented.

## Grounding (G1)

- Code-memory MCP used to locate `Nivara.Samples.SampleArgs` (`samples/Nivara.Samples/SampleArgs.cs:7-41`) and confirm symbol surface (`Get`, `HasFlag`, `Require`, `RequireChoice`).
- Code-memory `find_related_code` did not surface cross-file references (index limitation); actual source usages confirmed by grep: `samples/NivaraVdm/Program.cs` and `samples/NivaraChat/Helpers/EmbedderFactory.cs` only.
- Samples referencing `Nivara.Samples` (can use SampleArgs directly): `NivaraChat`, `NivaraClassifier`, `NivaraFineTuning`, `NivaraIncident`, `NivaraInference`, `NivaraVdm`.
- Samples with ad-hoc arg parsing but no `Nivara.Samples` reference: `MicroGpt`, `NivaraGpt`, `NivaraChess`, `NivaraTimeSeries`, `NivaraVAE` (`Nivara.SampleApp` has no CLI args; `NivaraTorch` no args parsing found).
- Microsoft Learn grounding: not required for this change (no new/unstable .NET BCL/Tensor API usage; change is sample-local CLI parsing). No external API assumptions.

## Decisions / assumptions (escalate if wrong)

- **Extend SampleArgs minimally** with typed helpers to remove duplicated parsing while keeping explicit errors: `GetInt/GetLong/GetFloat/GetDouble` with `(args, name, defaultValue)` and explicit format error naming the flag; malformed values throw `ArgumentException`. Missing flag returns supplied default (not a silent required-choice). Required choices remain `Require`/`RequireChoice`.
- **Last-wins flag/value lookup**: make `Get` scan from end so repeated flags behave like existing manual loops (last wins). Existing uses pass a flag once; no behavior change.
- **Malformed/missing value is explicit**: where current code used `int.Parse`/`float.Parse` directly, typed helper will throw with flag name (clearer, still explicit). "Flag present but value missing" stays explicit where we touch it; "flag absent" keeps default for optional args.
- **Non-Nivara.Samples samples**: add `ProjectReference` to `Nivara.Samples` for MicroGpt/NivaraGpt/NivaraChess/NivaraTimeSeries/NivaraVAE so they can use the shared parser (keeps one parser). These are sample apps, not shipped libraries; dependency addition is low risk.
- **NivaraInference**: keep bespoke validation/dispatch structure and custom error messages (CLI contract). Use `SampleArgs.HasFlag/Get` only where semantics are identical; do not flatten mode/model/URL/range validation.

## Planned changes

1. **Extend `SampleArgs`** (`samples/Nivara.Samples/SampleArgs.cs`)
   - Make `Get` scan from end (last wins).
   - Add typed helpers: `GetInt`, `GetLong`, `GetFloat`, `GetDouble` with `(args, name, defaultValue)` and explicit format/missing-value errors.
   - Keep existing methods/source-compatible.

2. **NivaraVdm remaining args** (`samples/NivaraVdm/Program.cs`)
   - Replace `args.Contains("--no-serve")` with `SampleArgs.HasFlag(args, "--no-serve")`.

3. **NivaraChat Program.cs** (`samples/NivaraChat/Program.cs`)
   - Replace manual loop with `SampleArgs.Get/HasFlag` + typed helpers.
   - Preserve special `--ollama` optional-value behavior.
   - Preserve defaults; make malformed numeric values explicit.

4. **NivaraChat mode parsers** (`samples/NivaraChat/Qwen/QwenMode.cs`, `samples/NivaraChat/SmolLM/SmollmMode.cs`, `samples/NivaraChat/Transformer/TransformerMode.cs`)
   - Adopt SampleArgs for flag/value extraction where it fits; keep mode-specific unknown-option/help/positional behavior.

5. **NivaraInference** (`samples/NivaraInference/Program.cs`)
   - Use `SampleArgs.HasFlag` for boolean flags where exact same behavior; keep manual index loop for value-bearing args with custom errors/range validation. Minimal safe adoption.

6. **Other Nivara.Samples-referencing samples** (`NivaraFineTuning/Program.cs`, `NivaraIncident/Program.cs`, `NivaraClassifier/Program.cs`)
   - Adopt SampleArgs/typed helpers; keep command/mode semantics and explicit validation.

7. **Non-referencing samples** (`MicroGpt/Program.cs`, `NivaraGpt/Program.cs`, `NivaraChess/Program.cs`, `NivaraTimeSeries/Program.cs`, `NivaraVAE/Program.cs`)
   - Add ProjectReference to `Nivara.Samples`; adopt SampleArgs.

8. **Docs/coverage pins review**
   - No `docs/*.md` file added/removed by this work (TODO.md is plan-only and removed before conclusion). Review DocsCoveragePins only if a gated doc/count changes; expect no change.

## Blast radius

- `samples/Nivara.Samples/SampleArgs.cs` — shared sample helper; callers: Vdm, NivaraChat EmbedderFactory (existing) + touched samples after adoption.
- Sample Program/mode files listed above only; no `src/` product code changes.
- No public Nivara package API changes. No docs/gates expected to change.
- Risk: CLI parse behavior drift. Mitigated by preserving defaults/mode semantics, keeping NivaraInference bespoke validation, and building affected sample projects.

## Verification

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` (after code changes).
- Targeted builds for touched sample projects (`dotnet build` per project) — ask before long-running full test suite; no product tests expected to be affected.
- Manual smoke: `--help`/no-arg paths where applicable; verify Vdm/NivaraChat still accept previous flags.

## Planned commits

1. `docs: plan SampleArgs adoption for #1704`
2. `feat: extend SampleArgs with typed explicit parsing helpers`
3. `refactor: adopt SampleArgs in Vdm and NivaraChat arg parsing`
4. `refactor: adopt SampleArgs in NivaraInference and remaining samples`
5. `docs: remove TODO.md — plan executed` (only after G2 review clears)

(Commits may be split/merged to keep one logical change each.)

## GitHub issues log

- [ ] #1704 — Samples: broaden SampleArgs adoption for consistent CLI parsing (this plan)
