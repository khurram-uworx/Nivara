# PR #1961 follow-up: SpaceOps doc polish

## GitHub issues log

- (none - follow-up items requested by human on the same PR; no deferred issues created)

## Problem

Follow-up suggestions after #1934 / PR #1961:
1. README agent-tool snippet is manually reconciled but not mechanically guarded (sample README is outside snippet-gate scan scope).
2. The gated SpaceOps frame example compiles but does not dispose frames/results and leaves values unused, which is a rough copy/paste pattern.
3. `docs/DECISION-MODELS.md` contains an illustrative VDM block marked with a `<!-- gate exclude ... -->` comment while the doc is in `UngatedDocuments`, so the gate marker is misleading (never compiled).

## Proposed changes

1. **README sync guard test** — add a small docs test asserting `samples/NivaraVdm/README.md` contains the key SpaceOps agent-tool registration/invocation tokens (`SpaceOpsAIFunctions.CreateAll()`, `ChatOptions`, `Tools = [.. tools]`, `SpaceOpsAIFunctions.NearestReferenceToolName`, `AIFunctionArguments`, `JsonSerializer.SerializeToElement`, `--space-ops-tools`). Keep it targeted/stable.
2. **Polish frame example** — use `using var` for frame/results in `docs/SPACEOPS.md` so the gated example models disposal; keep semantics identical and gate-compilable.
3. **Normalize misleading gate comment** — replace the DECISION-MODELS VDM illustrative `<!-- gate exclude ... -->` with a plain HTML comment (doc is ungated; gate marker is not acted on) preserving the reason.

## Blast radius

- `docs/SPACEOPS.md` (example only)
- `docs/DECISION-MODELS.md` (comment only)
- `tests/Nivara.Tests/Docs/` (one small new/updated test)
- No src/public API/sample code changes.

## Verification

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --no-restore --filter "FullyQualifiedName~Nivara.Tests.Docs"` (ask before running)

## Planned commits

1. `docs: plan PR 1961 follow-up polish in TODO.md`
2. `docs: polish SpaceOps examples and normalize illustrative comment`
3. `test: guard SpaceOps README agent-tool snippet shape`
4. `docs: remove TODO.md — plan executed` (after G2)
