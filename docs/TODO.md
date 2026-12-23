# Plan: #1953 follow-up gaps (same PR)

## GitHub issues log

- [ ] (none yet — create immediately if deferred work/concern is found during execution)

## Problem

PR #2033 meets the stated #1953 acceptance criteria, but two small gaps remain on the same branch:
- `TryVerifyMerged` currently treats diagnostic metadata fields (format/kind/version/rank/alpha/targets)
  as "fail if present but mismatched", but does not fail when they are missing. The exporter always
  writes these keys; treating them as required makes missing-key detection complete for the emitted
  provenance block and matches the issue's "missing keys" intent.
- Only one golden vector pins the encoder; a second deterministic vector with a different shape/rank/targets
  guards another encoder path.

## Grounding / evidence (G1)

- Code-memory: `LoraAdapterProvenance.TryVerifyMerged` (`src/Nivara.Extensions/AI/LoraAdapterProvenance.cs`) checks required kind/version/base_model_id/content_sha256, then only diagnoses optional fields when present.
- Exporter (`LoraMergedModelExporter.BuildProvenanceMetadata`) always writes format/kind/version/rank/alpha/targets/content_sha256/source? (source optional by overload).
- Existing tests (`tests/Nivara.Tests/AutoDiff/LoraAdapterProvenanceTests.cs`) cover missing content_sha256 but not missing format/rank/targets etc.
- Public API is unshipped (`PublicAPI.Unshipped.txt`) so tightening verification behavior is not a released-compat break; reason strings remain the same surface.
- Blast radius: `LoraAdapterProvenance.TryVerifyMerged` behavior + tests only; no hash encoding change.

## Proposed changes

1. Make diagnostic metadata keys required in `TryVerifyMerged`: `nivara.adapter.format`, `nivara.adapter.kind`,
   `nivara.adapter.version`, `nivara.adapter.rank`, `nivara.adapter.alpha`, `nivara.adapter.targets`.
   Missing => false with reason (same pattern). Keep mismatch checks.
2. Add tests: missing-key cases for the newly required keys; second golden vector (different artifact shape/rank/targets).
3. Update PR body/comment if needed.

## Verification

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~LoraMergedModelExporterTests|FullyQualifiedName~LoraAdapterProvenance"`

## Planned commits

1. `docs: plan #1953 provenance verification follow-up gaps`
2. `fix: require full merged provenance metadata block for verification`
3. `test: cover required provenance keys and second golden vector`
4. `docs: remove TODO.md — plan executed`
