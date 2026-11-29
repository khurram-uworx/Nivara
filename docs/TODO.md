# Plan: Harden benchmark runner and document batch-file rules (#1514)

## Problem

Issue [#1514](https://github.com/khurram-uworx/Nivara/issues/1514) (milestone 1.5.5) reports three gaps:

1. Past regressions included broken `release/run-benchmarks.cmd` parsing/behavior and CRLF/LF pitfalls (`cmd.exe` expectations). There is no cheap smoke check that validates the runner parses/runs its argument path.
2. LF/CRLF rules for `.cmd`/`.bat` are not prominent enough, and `AGENTS.md` currently contains a contradictory statement saying `.bat/.cmd` are checked out with LF while `.gitattributes` forces them to CRLF.
3. Runner usage/output folder conventions need to stay aligned across `release/run-benchmarks.cmd`, `RELEASING.md`, and `release/README.md`.

## User direction (resolved decision)

- Do **not** add a CI job/workflow check (avoid CI cost). The release process is run on Windows by an agent; add the smoke-check step in `RELEASING.md` (and supporting docs as appropriate) so it is caught during release prep.

## Grounding (G1)

- `.gitattributes` source of truth: `* text=auto eol=lf` with `*.cmd text eol=crlf` and `*.bat text eol=crlf` (`.gitattributes:4-6`). `git ls-files --eol` confirms `release/run-benchmarks.cmd` is `i/lf w/crlf attr/text eol=crlf`.
- `cmd.exe` does not reliably parse LF-only batch files; CRLF is required for `.cmd/.bat`. This is already noted in `RELEASING.md:193-196` but not prominent enough and contradicted by `AGENTS.md:95`.
- Runner argument path: `--help/-h/?` routes to `:usage` and exits `2` (`release/run-benchmarks.cmd:35-37,158-161`). Invoking `cmd /c release\run-benchmarks.cmd --help` is a cheap parse/arg-path smoke check; expected exit code is `2`. A syntax/parse error yields a different non-2 failure.
- Runner conventions reviewed: usage `release\run-benchmarks.cmd <version> [options]`, output `release\v<version>\`, `run-summary.txt` every run, `status.txt` only on full PASS, stale status deleted at start, recovery flags `--only-missing/--legs/--skip/--allow-missing`. `release/README.md`, `RELEASING.md`, and `release/TASK-TEMPLATE-BENCHMARKS.md` are aligned with the runner on reviewed points.
- No new/unstable .NET tensor/vector APIs involved. No runtime probe needed. No microsoft-learn API behavior beyond general git/cmd semantics; repo source of truth is `.gitattributes` and the runner itself.

## Blast radius

| File | Change | Risk |
|---|---|---|
| `RELEASING.md` | Add prominent runner smoke-check step (Windows/agent-run) before benchmark execution; keep/promote CRLF note; verify alignment. | Low - release-process doc only. |
| `release/README.md` | Add smoke-check command and prominent LF/CRLF/batch-file rules section; verify alignment. | Low - release tooling doc only. |
| `AGENTS.md` | Fix incorrect line-ending statement at Code Style line-endings bullet; keep it accurate and prominent. | Low-medium - repo-wide agent guidance; wording must stay precise. |
| `release/run-benchmarks.cmd` | No behavior change planned; only verify conventions/arg path remain aligned. | None unless a real drift is found. |
| `tests/Nivara.Tests/Docs/DocsCoveragePins.cs` | Revise only if doc/reference/citation coverage pins change due to edits. | Low - test pin maintenance. |

No production code, no C# API, no CI workflow, no benchmark behavior changes. Downstream impact is documentation/process guidance only.

## Proposed changes

1. **RELEASING.md smoke check (item 1, no CI cost)**  
   - Add a "Runner smoke check (Windows, agent-run)" step in Step 5 before launching benchmarks/canonical runner.  
   - Command (PowerShell, from repo root):  
     ```powershell
     cmd /c release\run-benchmarks.cmd --help; if ($LASTEXITCODE -ne 2) { throw "run-benchmarks.cmd smoke check failed: expected exit 2 (usage), got $LASTEXITCODE" }
     ```  
   - State what it proves: cmd.exe parses the batch file and the argument/help path executes. State what it does not prove: benchmark leg execution, model/data/tool dependencies.  
   - Require running it before `release/run-benchmarks.cmd <version>` / recovery runs.

2. **Prominent LF/CRLF rules (item 2)**  
   - `AGENTS.md`: replace the incorrect line-endings bullet with an accurate rule: default `* text=auto eol=lf`; `*.cmd`/`*.bat` override to `eol=crlf` because `cmd.exe` cannot reliably parse LF-only batch files; do not override. Mention `.gitattributes` as source of truth.  
   - `release/README.md`: add a "Batch-file line endings (CRLF)" / rules note in Rules or a dedicated subsection; include `.gitattributes` expectation and `cmd.exe` reason.  
   - `RELEASING.md`: keep existing CRLF note but make it prominent (near smoke check/canonical runner or as a clearly labeled note) and ensure it covers `.cmd/.bat`, `.gitattributes`, and the `^)` escaping pitfall.

3. **Alignment audit (item 3)**  
   - Verify runner usage/options/leg names/output dir/artefact names/status-summary contract across `release/run-benchmarks.cmd`, `release/README.md`, `RELEASING.md`, `release/TASK-TEMPLATE-BENCHMARKS.md`. Fix any drift found.

## Verification

- Run the smoke check command on Windows: `cmd /c release\run-benchmarks.cmd --help`; confirm exit code 2. Run the PowerShell assertion form as documented.
- `git diff --check` for whitespace/patch sanity.
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` before PR (repo rule).
- Review DocsCoveragePins impact: changes are in root/release docs, not `docs/*.md`; verify counts unchanged or update pins with arithmetic if any count moves.
- Targeted docs tests if needed: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` (ask before running; long-running namespace per AGENTS).
- Confirm no CI workflow files changed.

## Planned commits

1. `docs: plan issue 1514 benchmark runner hardening`
2. `docs: add benchmark runner smoke check and CRLF rules` (RELEASING/release README/AGENTS alignment fixes)
3. `docs: remove TODO.md — plan executed` (only after G2 reviews clear)

## GitHub issues log

- [ ] #1514 — harden benchmark runner smoke-check/CRLF docs and keep conventions aligned (this plan)

## Review notes

- G2 pre-deletion review required: (a) branch work as a whole, (b) branch work against this TODO. No deletion before both clear.
- User requested push/PR/test/fix/report after implementation; those steps require explicit user confirmation already given in-session, but I will still report clearly at each milestone.
