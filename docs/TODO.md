# Close the two follow-ups on khurram/blas

PR #2070 renamed `--blas` to `--openblas` and left two gaps. Both stay on this branch and update that PR. No new issues.

## GitHub issues log

- (none — the human asked to fix these here instead of filing them)

## Decisions

- Branch stays `khurram/blas`. Push updates PR #2070. The human asked for that.
- An unrecognized token that starts with `-` is rejected in `NivaraInference` and `NivaraIncident`. Same message in both: `Unknown option '{token}'.` No sentence that names `--openblas` or `--blas`.
- A non-dash extra token is unchanged. Inference still reads the first free positional as the mode or image path. Incident still reads flag values through `SampleArgs`.
- `-h` and `--help` stay the Inference usage path, including when they are not the first token. Incident has no help flag; `--help` there is an unknown option.
- The document-reference pin moves because `main` is already 830. The extra hit is `` `CHANGELOG.md` `` backticked in `RELEASING.md` Step 10 (`d0b6d925`). This branch did not add it. Reconcile the pin here so the release-readiness gate is not red for an unrelated line.

## Proposed changes

### Unknown option

`samples/NivaraInference/Program.cs`: in the parse loop, before the engine/mode fallthrough, a token that starts with `-` and is not a recognized flag returns 1 with `Unknown option '{token}'.` `-h` and `--help` print the existing usage block and return 1.

`samples/NivaraIncident/Program.cs`: the existing argv walk knows every flag. A boolean flag is skipped. A value-taking flag skips its value, so `--scale -1` is not an unknown option. Any other token that starts with `-` is `Unknown option '{token}'.` and returns 1.

`InferenceCliArgumentTests`: `minilm benchmark --blas` and `minilm benchmark --nope` both exit 1 with `Unknown option`. `minilm --blas benchmark` is the same reject, not an unsupported mode. The reject fires before a model-file lookup.

`IncidentCliArgumentTests`: one process test. `streamix --blas` and `analyze --nope` exit 1 with `Unknown option`. A known flag still parses (`streamix --openblas` is not this error). Do not require a dataset for the reject.

`SilkParityContractGateTests`: pin `Unknown option` in both program sources.

`CHANGELOG.md` Unreleased bullet: say an unrecognized dash token is rejected, not dropped.

### Pin

`DocsCoveragePins.ExpectedDocumentReferenceCount`: 829 + 1 (`RELEASING.md` Step 10 backticks `CHANGELOG.md`, `d0b6d925`). The constant becomes 830. Extend the arithmetic comment. Do not touch the other five pins.

## Blast radius

| Surface | Change | Gate |
|---|---|---|
| Inference parse loop | dash token that is not a known flag | `InferenceCliArgumentTests` |
| Incident argv walk | same, values of known flags skipped | new process test |
| `DocsCoveragePins` | one reconciled count | `DocsCoverageTests` (ReleaseReadiness) |

No library API change. No runner argv change.

## Verification

- Build the two samples and the test project.
- Targeted: `InferenceCliArgumentTests`, `SilkParityContractGateTests`, `IncidentCliArgumentTests`, `DocsCoverageTests`.
- Do not start the full suite.

## Planned commits

1. `docs: plan unknown-option reject and pin reconcile in TODO.md` — this file.
2. `Reject unknown dash options in Inference and Incident` — parsers, tests, changelog.
3. `Reconcile the document-reference pin to the GitHub Release step` — pin only.
