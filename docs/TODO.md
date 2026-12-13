# Plan: #1835 — Silk parity support-matrix and CLI dispatch/precision gates

## Problem

Issue: https://github.com/khurram-uworx/Nivara/issues/1835

Code-side CPU/Silk CLI contracts exist but are not enforced as parity gates:

- `samples/NivaraInference/SupportMatrix.cs` (canonical precision/native/mode/device decision + `RenderMarkdown()`)
- `samples/NivaraInference/Program.cs` (`SupportedModes`, `SilkModes`, `ConsumesNarrow` delegation)
- `samples/NivaraFineTuning/SupportMatrix.cs` (mode/device/precision matrix + `RenderMarkdown()`)
- `samples/NivaraFineTuning/Program.cs` (`CliArgs.ValidatePrecision`, `CliArgs.Parse` default/normalization, `matrix` mode)

Docs-side contract: `docs/SILK-PARITY.md` (CLI/sample coverage inventory + matrices) and sample READMEs contain rendered authoritative precision matrices. Drift can happen silently (issue cites examples: distilbert_sst compare coverage, precision/native exception coverage, closed follow-ups but contract drift risk remains).

## Goal

Add automated, non-GPU parity gates (normal CI) that fail when the CLI mode/precision/device support drifts from the declared parity contract, and update docs to reference the gate.

## Proposed changes

### 1) Add CI-safe gate test

Add `tests/Nivara.Tests/Inference/SilkParityContractGateTests.cs` (plain NUnit test, no `[Category]` so it runs in default CI; no OpenCL/GPU/model files).

**NivaraInference (source vs declared contract):**
- Assert `Program.SupportedModes` and `Program.SilkModes` match the expected contract (keys + mode sets), including known exception: `decision` present in SupportedModes but absent from SilkModes; `smollm ab` absent from SilkModes.
- Assert every SupportedModes model/mode is represented by `SupportMatrix.ComputeEntries()` / `RenderMarkdown()` rules (and Silk rows exist only where `SilkModes` contains the mode).
- Assert the README authoritative matrix section (`samples/NivaraInference/README.md`, "### Precision/mode/device support matrix (authoritative)") matches `SupportMatrix.RenderMarkdown()` (or the equivalent canonical rendered contract) so code-vs-doc drift fails.
- Assert `docs/SILK-PARITY.md` NivaraInference inventory covers the model/mode surfaces and carries the key exception cases named by #1835 (qwen fp16 rejection, smollm fp16 restrictions, compare/compare_diag narrow exceptions, vision narrow rules, decision/typesafe non-Silk model, native-only models / native contract).

**NivaraFineTuning (source vs declared contract):**
- Assert `SupportMatrix.FtModes` / `DistilBertModes` match expected mode sets.
- Assert `SupportMatrix.RenderMarkdown()` matches the authoritative matrix section in `samples/NivaraFineTuning/README.md`.
- Assert `CliArgs.ValidatePrecision` (runtime guard) agrees with `SupportMatrix` evaluation for the declared mode/device/precision cases (catches FineTuning split-brain drift: guard vs matrix renderer).
- Assert `docs/SILK-PARITY.md` FineTuning inventory covers train/eval/predict/ft-lora/ft-eval/ft-generate and `--silk`/precision validation rules/exception cases.

**Guardrail style:**
- Use source/contract parsing helpers local to the test (small, deterministic). Prefer asserting on canonical source structures (`SupportMatrix` + mode tables) rather than brittle full-doc prose parsing.
- Failure messages must name the drifted model/mode/device/precision.

### 2) Update docs (same PR)

- `docs/SILK-PARITY.md`: clarify contract where needed and reference the gate (test name/location + "runs in normal CI, no GPU"). Document any intentional exception surfaced/confirmed by the gate.
- `docs/SILK-PARITY-EVIDENCE.md`: add gate entry (location/category/CI policy, what it proves, limits - static/contract gate, not runtime parity).

### 3) Docs coverage pins

- If adding a new test file does not affect `docs/*.md` file/reference counts, no pin changes. Verify `DocsCoveragePins` expectations remain correct after doc edits (citation/reference counts can change when editing docs). Run the Docs namespace gate as part of verification.

## Verification

- Ask before running long/full test suites.
- Targeted: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkParityContractGateTests"` (new gate).
- Targeted existing: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~InferenceCliArgumentTests|FullyQualifiedName~FineTuningCliArgumentTests"` (if affected/for confidence).
- Docs gate (since docs change): `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` and `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`.
- Build: `dotnet build Nivara.slnx -c Release` as needed.

## Blast radius

- New test file only under `tests/Nivara.Tests/Inference/` (or similar CI-safe location) — no production code behavior change.
- Doc edits limited to `docs/SILK-PARITY.md` and `docs/SILK-PARITY-EVIDENCE.md` (and only if needed: sample READMEs only when drift is proven and intentional to fix; prefer not touching README matrices unless required).
- No public API changes, no package/CI workflow changes.
- Risk: brittle parsing if gate overfits narrative docs. Mitigation: anchor on canonical source structures (SupportMatrix/SupportedModes) and exact README matrix section match.

## Planned commits

1. `docs: plan #1835 parity contract gate in TODO.md`
2. `test: add Silk parity contract gate for inference/finetuning CLI matrices (#1835)`
3. `docs: reference #1835 parity contract gate in silk parity docs (#1835)`
4. `docs: remove TODO.md — plan executed` (only after G2 reviews clear)

## GitHub issues log

- [ ] (none yet) — create immediately if deferred work/concern found during execution.
