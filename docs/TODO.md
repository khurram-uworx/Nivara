# Rename sample `--blas` to `--openblas`

Sample CLIs keep knob names consistent through the Silk parity knob contract (`docs/SILK-PARITY.md`, gated by `SilkParityContractGateTests`). `--blas` already means one library: both samples call `NivaraBlas.UseOpenBlas` and register the host-span provider. The generic name blocks a later `--clblast` or `--cublas` flag. This change renames the flag. It does not add another backend.

## GitHub issues log

- (none yet)

As each task executes, if deferred work or a concern appears outside this plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record its number here. Do not hold it in memory.

## Decisions already made

- Branch: `khurram/blas` (human named it).
- `--blas` gets no alias, no migration message, and no extra reject branch. A leftover token is an unknown token. `NivaraInference` drops an unrecognized token once the mode slot is filled; `NivaraIncident` only looks up flags it knows. Both therefore ignore a leftover `--blas` and run the managed path. That is existing parser behavior. This change does not add a special path for the old name.
- `--blas-threads` becomes `--openblas-threads` (`openblas_set_num_threads`). The old spelling is also just an unknown token.
- `--threads` stays the Nivara row-block count. It is valid only with `--openblas`. It is not an OpenBLAS pool and a later device backend will not use it.
- Library API (`UseOpenBlas`, `UseClBlast`) does not change. This is not a package break.
- `--clblast` is not in this change. `UseClBlast` does not register `IGemmProvider` (ADR-013). A sample flag would not make MiniLM or Incident use CLBlast.
- Runner leg id `inference-blas` stays. It names the capture column, not the CLI flag.
- Historical records that quote a command that was actually run stay: `release/v1.5.8/`, the LAYA and DISTELBERT waiver lines, old CHANGELOG entries, SimdProbe's positional `blas` mode.

## Red flag (accepted)

`release/run-benchmarks.cmd` passes `benchmark --blas`. If that argv is not updated in the same change, the next `inference-blas` leg times the managed path and can be published as the BLAS column. The runner, its REM header, `RELEASING.md`, and `release/README.md` move with the flag.

## Proposed changes

### Samples

`samples/NivaraInference/Program.cs` and `samples/NivaraIncident/Program.cs`:

- Recognize `--openblas` and `--openblas-threads`. Delete the `--blas` and `--blas-threads` arms. Do not add a branch that mentions the old names.
- Reject `--threads` / `--openblas-threads` unless `--openblas` is set. Message shape stays: `--threads is an option of '--openblas' only; add --openblas or drop --threads.`
- Help and usage say OpenBLAS, not "BLAS" as the flag name. Registration failure names `--openblas`.
- Locals that would lie (`useBlas`) become `useOpenBlas`. `blasThreads` is the row-block count; rename only if the edit is already touching the declaration. Do not refactor the registration call.

`samples/NivaraInference/SupportMatrix.cs`: the prose line that says `` `--silk`/`--blas` `` becomes `` `--silk`/`--openblas` ``.

### Contract

`docs/SILK-PARITY.md` knob row "device / threads (CPU BLAS)":

- Actual names: `--openblas` (opt-in), `--threads <positive int>` (Nivara row-block count), `--openblas-threads <positive int>` (OpenBLAS pool size).
- Unsupported combo: `--threads` / `--openblas-threads` without `--openblas` rejected loudly.
- Applicability text uses `--openblas`. FineTuning, Chat, and Classifier stay N/A.

`SilkParityContractGateTests` pins move with that row and with the Incident source/README tokens. Do not leave a pin that requires the string `"--blas"`. `"--openblas"` does not contain the quoted token `"--blas"`, so the gate will fail until the pin moves. That is the point of the same-commit rule.

`InferenceCliArgumentTests` keeps the same rejects under the new names. No test whose only job is to mention `--blas`.

### Current-contract docs and the runner

- `samples/NivaraInference/README.md` and `samples/NivaraIncident/README.md`: commands, tables, and prose that tell the reader to pass the flag.
- `RELEASING.md` and `release/README.md`: the flag names in the live instructions.
- `release/run-benchmarks.cmd`: every live command and the REM header. Leg ids (`inference-blas-minilm` and the rest) stay.
- `tests/Nivara.PerformanceTests/README.md` and the `CpuGemvProbe` comment: they document the sample opt-in.
- `CHANGELOG.md`: new `## [Unreleased]` section above `[1.5.9]`, Breaking bullet for the sample CLI rename. Do not edit the 1.5.9 or older sections. Version prefix is already `1.6.0-preview`; do not invent a released version heading.

### Not edited

- `src/Nivara.Extensions/Blas/**` and ADR-013.
- `release/v1.5.8/**`, `docs/LAYA.md` waiver sentence, `docs/DISTELBERT.md` carried-artefact sentence, historical CHANGELOG bullets.
- `tests/Nivara.SimdProbe` positional `blas` mode.
- No mutual exclusion between `--silk` and `--openblas`. Silk does not call `IGemmProvider`. Combining them stays as it is.

## Blast radius

| Surface | What changes | Callers / gates |
|---|---|---|
| `NivaraInference.Program` parse/help | flag strings and reject text | `InferenceCliArgumentTests` (process), help text is not a separate gate |
| `NivaraIncident.Program` parse/help | same | `SilkParityContractGateTests.NivaraIncident_KnobContract_SourceTokensPresent` (source tokens, not a process) |
| `docs/SILK-PARITY.md` knob row | canonical names | `SilkParityContractGateTests` token list |
| Sample READMEs | reader commands | Incident README tokens are gated; Inference README OpenBLAS section is reader-facing and must match the runner |
| `release/run-benchmarks.cmd` | argv only | next human-run `inference-blas` leg |
| `UseOpenBlas(int, int)` | unchanged | samples still pass row-blocks, then OpenBLAS pool size |

No public package symbol moves. `DocsCoveragePins` should not move: no new `docs/*.md`, no new `File.cs` citation, `docs/TODO.md` is scan-excluded. Re-check at G2 and revise the pin only if a count actually moved.

## Verification

- Build the two samples and the test project.
- Targeted tests, after asking: `FullyQualifiedName~InferenceCliArgumentTests|FullyQualifiedName~SilkParityContractGateTests`.
- If a doc pin moves, `FullyQualifiedName~DocsCoverageTests` in the same run.
- Do not start the full suite unless the human asks.
- Do not run benchmarks.

## Planned commits

1. `docs: plan openblas CLI rename in TODO.md` — this file.
2. `Rename sample --blas to --openblas` — samples, contract, tests, current-contract docs, runner, changelog. One commit because the contract gate fails if any pinned token is left behind.

## Grounding note

This change does not call a new BCL tensor API. G1 still checks the parse behavior in source (unknown-token fallthrough) and confirms `UseOpenBlas` parameter order before the implementation commit.
