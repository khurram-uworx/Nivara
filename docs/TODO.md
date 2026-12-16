# Plan: enforce strict PEFT base-model provenance (#1870)

## Problem

`PeftLoraAdapterIO` documents that strict mode rejects adapters whose
`base_model_name_or_path` is missing or set to the library's `"unknown"` sentinel, but
`ValidateConfig` only rejects missing/whitespace values. An explicit `"unknown"` value
therefore passes `requireBaseModelNameOrPath: true`, even though `"unknown"` is the
sentinel used when provenance is intentionally absent.

## Proposed changes

### `src/Nivara.Extensions/AI/PeftLoraAdapterIO.cs`

- Introduce a private `const string UnknownBaseModelId = "unknown"` and use it for the
  existing non-strict fallback so the sentinel has one definition.
- In `ValidateConfig`, keep the existing missing/whitespace rejection and add a
  strict-mode rejection when the trimmed value equals the sentinel using
  `StringComparison.OrdinalIgnoreCase`.
- Use a distinct, actionable message naming `base_model_name_or_path`, the `unknown`
  sentinel, and `requireBaseModelNameOrPath: false`.
- Keep non-strict behavior unchanged: missing values fall back to `"unknown"` and an
  explicit sentinel remains accepted.
- Do not change XML docs; they already describe the intended behavior.

### `tests/Nivara.Tests/AutoDiff/PeftLoraAdapterIOTests.cs`

- Add a strict-mode test for an explicit `"unknown"` sentinel through the directory
  overload (which delegates to the config + weights overload).
- Add a strict-mode test for a trimmed, case-insensitive sentinel variant such as
  `" UNKNOWN "`.
- Add a non-strict test proving the explicit sentinel remains accepted and surfaces as
  `Manifest.BaseModelId == "unknown"`.

## Blast radius

- `Nivara.AI.PeftLoraAdapterIO.Load` directory and config + weights overloads, both of
  which delegate to `ValidateConfig`.
- No public API change; no `PublicAPI.*.txt` update and no package-validation impact.
- Existing callers with `requireBaseModelNameOrPath: false` see no behavior change.
- Covered by `tests/Nivara.Tests/AutoDiff/PeftLoraAdapterIOTests.cs`; unrelated LoRA
  auto-load and Silk interop tests exercise the non-strict path.

## Verification

- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~PeftLoraAdapterIOTests"`
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- Review `DocsCoveragePins` after the branch is complete; this change adds no docs,
  citations, ADRs, or fenced snippets, so no pin change is expected.

## Planned commits

1. `docs: plan strict PEFT provenance fix in TODO.md`
2. `fix: reject unknown PEFT base-model sentinel in strict mode`
3. `test: cover unknown PEFT base-model sentinel in strict mode`
4. `docs: remove TODO.md — plan executed`

## GitHub issues log

- [ ] #1870 — strict PEFT provenance must reject the `unknown` base-model sentinel
  (existing issue being implemented)
