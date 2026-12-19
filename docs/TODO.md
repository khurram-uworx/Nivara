# v1.5.8 release prep

## GitHub issues log

- [x] #1980 — [release v1.5.8] Docs refresh (Step 2/Step 6) (created during release prep)
- [x] #1981 — [release v1.5.8] Refresh benchmark README tables from release/v1.5.8 artefacts (created during release prep)

## Problem

Prepare and finalize release `v1.5.8` (next release after `v1.5.7`, 2026-12-12). Address the process issues recorded in `release/v1.5.7/RELEASE-REVIEW.md` so they do not recur.

Carried/actionable items from v1.5.7 review:
1. **Runner partial-recovery misleading PASS / summary overwrite** (v1.5.7 §7): a `--legs ...` / recovery run overwrote `run-summary.txt` and emitted global `PASS` for a partial selection. Fix: partial/recovery runs must not emit `PASS`; they report `PASS_PARTIAL` in summary, leave `status.txt` absent, exit 0 when selected legs pass. (Addressed in working tree before this plan commit? no — fix will be committed as a discrete step.)
2. **Docs refresh applied unevenly** (carried): do full Step 2/Step 6 review with named owner/status per file; create tracking issue from `release/TASK-TEMPLATE-DOCS.md`.
3. **Changelog completeness** (carried): draft from `git log v1.5.7..HEAD` (520 commits), group by user-visible impact, review for missed/stale entries before tagging.
4. **Benchmark evidence / partial-capture friction** (carried): use canonical runner; smoke-check first; run sequentially only with explicit human approval; if env-blocked, compose/carry-forward with manifest + waiver (no fabricated/cross-session ratios). Create benchmark refresh tracking issue from `release/TASK-TEMPLATE-BENCHMARKS.md`.
5. **Stable package depends on prerelease deps** (carried): confirm no prerelease dependency / no NU5104 regression; run pack validation for both packages.
6. **Docs coverage accounting mechanical** (structural, carried): no action; release review lives under `release/v1.5.8/RELEASE-REVIEW.md` (not `docs/`).
7. **distilbert_sst weights missing on benchmark machine** (env): record if encountered; not a code fix.

## Grounding / constraints (G1)

- Follow `RELEASING.md` as the source of truth for release mechanics.
- Follow `AGENTS.md`: no push/tag/PR without explicit human confirmation; no full test suite without asking; targeted tests may run autonomously; long-running commands need confirmation; run benchmarks only with explicit human approval and sequentially in background via canonical runner.
- .NET 10 / `global.json` pinned SDK; solution is `Nivara.slnx`.
- Package version source of truth: `Directory.Build.props` `VersionPrefix` (currently `1.6.0-preview`, post-v1.5.7 dev line). Both csproj `PackageValidationBaselineVersion` already `1.5.7` (post-release housekeeping done). Public API shipped/unshipped already promoted for 1.5.7.
- No `docs/` retrospective — write `release/v1.5.8/RELEASE-REVIEW.md`.
- Breaking/public API changes: none expected in release prep itself; changelog must accurately describe breaks already on main since v1.5.7 (confirm from commits/public API diff).

## Proposed changes

1. **Branch** — `release/v1.5.8` (created). Confirmed by user request.
2. **Fix runner partial-run PASS misleading status** (addresses v1.5.7 §5/§7):
   - `release/run-benchmarks.cmd`: mark partial runs (`--profile != full`, `--only-missing`, `--legs`, `--skip`, `--allow-missing`); when partial and selected legs pass, write `overall=PASS_PARTIAL` to summary, exit 0, do **not** write `status.txt`.
   - `RELEASING.md`: document `PASS_PARTIAL`/partial-run contract.
   - Smoke check: `cmd /c release\run-benchmarks.cmd --help` exits 2.
3. **Changelog** — replace nothing (there is no Unreleased section currently; top is 1.5.7). Add `## [1.5.8] - 2026-12-19` (or actual release date) above 1.5.7 with user-visible changes since v1.5.7, grouped (Breaking/Added/Changed/Fixed/Docs/Perf as needed). Review `git log v1.5.7..HEAD --oneline` for completeness/staleness.
4. **Version bump** — `Directory.Build.props` `VersionPrefix` `1.6.0-preview` -> `1.5.8`. Update `PackageReleaseNotes` in `src/Nivara/Nivara.csproj` and `src/Nivara.Extensions/Nivara.Extensions.csproj` for v1.5.8.
5. **Docs refresh (Step 2/6)** — review and update as needed:
   - `README.md`, `GETTING-STARTED.md`, `ARCHITECTURE.md`, `docs/AUTODIFF.md`, `EXAMPLES.md`, `samples/README.md`, `AGENTS.md`, `RELEASING.md`, `docs/adr/*` as applicable.
   - Verify tooling/publishing/dependency/measured-figure claims against source of truth.
   - Create GitHub issue from `release/TASK-TEMPLATE-DOCS.md` (or record if created/closed). Link in PR.
6. **Benchmarks (Step 4/5)** — requires explicit human approval before running. 
   - Smoke-check runner first.
   - Ask human whether to run benchmarks now (and which profile/legs) or carry forward from accepted baseline. Default recommendation: run `core` + `incident` at minimum (required per RELEASING) if env allows; carry forward heavy/inference legs with waiver/provenance if not affected or env-blocked, per policy.
   - If run: sequential only, background, canonical runner, capture under `release/v1.5.8/` (or vCurrent then compose).
   - Create benchmark refresh tracking issue from `release/TASK-TEMPLATE-BENCHMARKS.md`.
7. **Release evidence/review** — create `release/v1.5.8/RELEASE-REVIEW.md` (this file's pattern) recording what ran, waivers/provenance, verification outcomes, and how v1.5.7 issues were addressed.
8. **Verification** (before PR/push): `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`; `dotnet build Nivara.slnx -c Release -v minimal`; targeted doc tests `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`; pack validation for both packages. Ask before full suite / benchmarks.
9. **Commit/PR/tag** — commit prep on branch; offer to push/open PR only with explicit confirmation; tag/push only after merge + green CI + human confirmation.

## Blast radius

- `release/run-benchmarks.cmd` + `RELEASING.md` — benchmark runner contract (doc + script). No runtime library impact.
- `CHANGELOG.md`, `Directory.Build.props`, `src/Nivara/Nivara.csproj`, `src/Nivara.Extensions/Nivara.Extensions.csproj` — release metadata/notes.
- Docs files listed above — documentation only.
- `release/v1.5.8/RELEASE-REVIEW.md` — release record (not in docs/ coverage pins).
- No source/API behavior changes planned.

## Verification

- [ ] `cmd /c release\run-benchmarks.cmd --help` exits 2 (smoke check)
- [ ] `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- [ ] `dotnet build Nivara.slnx -c Release -v minimal`
- [ ] `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` (targeted)
- [ ] `dotnet pack src/Nivara/Nivara.csproj -c Release --no-build -o artifacts/packages -p:PackageVersion=0.0.0-ci`
- [ ] `dotnet pack src/Nivara.Extensions/Nivara.Extensions.csproj -c Release --no-build -o artifacts/packages -p:PackageVersion=0.0.0-ci`
- [ ] Changelog reviewed against `git log v1.5.7..HEAD --oneline`
- [ ] Benchmarks: only with explicit human approval; sequential; canonical runner.

## Planned commits

1. `docs: plan v1.5.8 release prep in TODO.md`
2. `fix(release): make partial benchmark recovery runs report PASS_PARTIAL` (runner + RELEASING contract)
3. `docs: draft v1.5.8 changelog from v1.5.7..HEAD`
4. `chore: bump versions and package release notes for v1.5.8`
5. `docs: refresh release docs for v1.5.8` (only files with real drift/required updates)
6. `docs: add v1.5.8 release review` (+ benchmark evidence if/when captured)
7. `docs: remove TODO.md — plan executed` (only after G2 reviews clear)

Additional commits allowed for real gaps found by review; no unrelated bundling.
