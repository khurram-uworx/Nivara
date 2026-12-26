# Close the two doc-gate holes

A missed probe-doc rename stays green, and a new ungated fence does not fail the PR job. Close both. Do not pull the 13-second snippet compile into every CI run.

## GitHub issues log

None yet. As each task executes, if deferred work or a concern appears outside this plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record its number here. Do not hold it in memory.

## Problem

1. `DocReferenceExtractor` counts `docs/...md` and bare `.md` names. It does not count `tests/`, `samples/`, or `src/` markdown paths, including when they sit behind `../`. A bare link target `](NAME.md)` whose sibling is missing still resolves if `docs/NAME.md` or a unique basename exists. That is why a stale `[BLAS.md](BLAS.md)` in the SimdProbe README stayed green after the rename: the sibling was gone and `docs/BLAS.md` satisfied the fallback.
2. `Coverage_IsFullyAccountedForAcrossTheWholeRepository` lives on `DocumentationSnippetTests`, which is `[Category("ReleaseReadiness")]`. CI excludes that category. Release Readiness is `workflow_dispatch` only. A new ungated fence does not fail the PR job. That is how the #2076 call-order fence shipped at 268 against a pin of 267.

## Measured shape (do not widen past this)

A repo-root probe of the current scan scope, before any code change:

- Bare link targets `](NAME.md)`: 219 resolve as siblings. Zero depend on the docs/ or repo-root fallback. Sibling-only resolution for link targets breaks nothing that exists today.
- Bare backtick names that are not siblings: 47, and they are real repo-root documents (`README.md`, `EXAMPLES.md`, `RELEASING.md`, `AGENTS.md`). Backtick fallthrough stays.
- `(?<![A-Za-z0-9_])(tests|samples|src)/...md`: 164 mentions, 0 missing, 24 distinct files. Probe estimate for the pin is 836 + 164. The extractor's own count is the number that gets committed, not this estimate.
- Do not start matching `adr/`, `plan/`, or `release/vX.Y.Z` paths. A wider pass found 44 non-resolving mentions, including placeholders. That is a different audit.

## Proposed changes

1. Extend `DocumentPattern` with the same shape already used for `docs/`, for `tests/`, `samples/`, and `src/`. The existing lookbehind keeps `../tests/Nivara.SimdProbe/OPENBLAS.md` captured as `tests/Nivara.SimdProbe/OPENBLAS.md`, resolved from the repo root. `Resolves` already does that for any target that contains `/`.
2. A bare name that is a markdown link target resolves only as a sibling of the containing document. A bare backtick keeps sibling, then repo root, then `docs/`, then a unique basename. `ScanDocumentRefs` has to tell those two forms apart.
3. Negative control: `tests/Nivara.Tests/Docs/Fixtures/BrokenReferences.md` gains `](BLAS.md)`. `docs/BLAS.md` exists. The fault list must include `BLAS.md`. The existing `` `tests/Nivara.GpuProbe/ILGPU.md` `` line must still not be a fault, and after this change that assertion is no longer vacuous.
4. Set `ExpectedDocumentReferenceCount` from the extractor count. Extend the arithmetic comment. A drop needs a reason. Do not touch the other five pins unless the extractor run shows they moved.
5. CI enforcement, cheap tests only:
   - Move `Coverage_IsFullyAccountedForAcrossTheWholeRepository` to a fixture with no category, so `Category!=ReleaseReadiness` runs it.
   - Remove `ReleaseReadiness` from `DocReferenceTests` and from `DocsCoverageTests`. Both are file scans, not the 13-second compile. Without this, the sibling-link fix and the new pin still do not run on a PR.
   - Leave `EveryGatedBlock_CompilesWithoutErrors` as `ReleaseReadiness`. Do not pull that compile into every push.
6. Update `tests/README.md` so it no longer says every Docs check is excluded from CI. The inventory count, the reference resolver, and the coverage pins run in CI. Snippet compilation stays ReleaseReadiness.

## Blast radius

- `tests/Nivara.Tests/Docs/DocReferences.cs`, `DocReferenceTests.cs`, `DocsCoveragePins.cs`, `DocsCoverageTests.cs`, `DocumentationSnippetTests.cs`, the broken-reference fixture, `tests/README.md`.
- No production code, no public API, no kernel. Callers of the extractor are the doc tests only.
- Pin movement is an increase (new references), not a coverage drop.
- `AGENTS.md` still says the compile gate stays in the filtered suite. That sentence is already false, and this plan does not make it true. Do not rewrite it as if the compile moved.

## Verification

1. After the extractor change, run the Docs fixture in Release and set the pin from that count if the probe estimate is off. Ask is already granted for this targeted run: the human said to test the branch changes.
2. Run the same fixture with `Category!=ReleaseReadiness` and confirm the inventory count, `EveryReferenceInTheProductTrees_Resolves`, and `Coverage_IsAccountedForAcrossTheRepositoryAndWidenedScope` execute, and `EveryGatedBlock_CompilesWithoutErrors` does not.
3. `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` before the PR update.

## Planned commits

1. `docs: plan the doc-gate holes in TODO.md` (this file).
2. `test: fail a probe-doc link that does not resolve` (regex, sibling-only link targets, negative control, pin).
3. `test: run the doc inventory checks in CI` (category move and `tests/README.md`).
4. `docs: remove TODO.md — plan executed` after both G2 reviews clear.

## Grounding (G1)

Cleared. No plan amendment.

Microsoft Learn ([selective unit tests, NUnit](https://learn.microsoft.com/dotnet/core/testing/selective-unit-tests#nunit-examples)): `Category` and `TestCategory` are the same filter. A class-level category is inherited, and a method category is added, not substituted. `DocReferenceTests.EveryReferenceInTheProductTrees_Resolves` carries the category twice; both have to go or CI still skips it. `Category!=ReleaseReadiness` is the CI filter that then includes the test.

Code-memory: `DocReferenceExtractor` is called only from the doc tests. No production caller. Blast radius is unchanged.
