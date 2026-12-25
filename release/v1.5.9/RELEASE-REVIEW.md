# v1.5.9 Release Retrospective

Observations and improvement ideas from the v1.5.9 release process.
Items below are recorded as retrospective lessons; unfiled suggestions are explicitly
closed as **no action** unless a future issue is created and linked here.

## What went well

- **Branch/prep started from clean `main`.** Release prep performed on `release/v1.5.9` branched from `main` at `cbc739d1` (`v1.5.8..HEAD` = 412 commits, 362 non-merge commits).
- **Last-release review consulted before prep.** `release/v1.5.8/RELEASE-REVIEW.md` reviewed; carried issues addressed explicitly (see below).
- **Human constraint honored.** No benchmark was run. Canonical legs were composed from `release/v1.5.8`. Supplementary captures were copied from `release/vCurrent/` without renaming them onto runner-owned filenames.
- **Version bump and changelog cut.** `VersionPrefix` moved from `1.6.0-preview` to `1.5.9` in `Directory.Build.props`. Both csproj `PackageReleaseNotes` replaced (not accumulated). `CHANGELOG.md` `## [1.5.9] - 2026-12-25` replaces `## Unreleased` after reviewing `git log v1.5.8..HEAD`. Breaking entries match `src/Nivara.Extensions/CompatibilitySuppressions.xml` against baseline `1.5.8`.
- **Compose contract left alone, by decision.** A `CARRIED_PARTIAL` status was proposed so `pytorch-refs` could copy the five files that exist. The human rejected that change. Compose was not edited.

## Bugs / Tech Debt carried from v1.5.8

### 1. `docs/` coverage accounting is mechanical (carried from v1.5.0-v1.5.8)

**Status:** Still deferred (structural). This review is `release/v1.5.9/RELEASE-REVIEW.md`, not under `docs/`. `docs/TODO.md` is scan-excluded and is removed when the plan is done.

### 2. Stable package depends on prerelease dependencies (carried)

**Status:** No regression observed. No prerelease `Version=` pins in `Directory.Packages.props`. `PackageValidationBaselineVersion` stays `1.5.8` until Step 10b (after NuGet publish). Confirm again before tagging if dependencies change.

### 3. Docs refresh step applied unevenly (carried)

**Status:** Addressed for this prep. Required Step 2/Step 6 set reviewed. Removed BLAS names (`UseBlas`, `EnterBlas`, `BlasOptions`) are not taught as current API. `docs/BLAS.md` already documents `UseOpenBlas` / `UseClBlast`. ADR-013 is indexed in `AGENTS.md`. Two stale current-format claims that predate this range were corrected: `docs/AUTODIFF.md` and `EXAMPLES.md` no longer describe `ModelSerializer` as JSON + base64. Tracking issue: #2064.

### 4. Changelog completeness (carried)

**Status:** Addressed for prep. `CHANGELOG.md` was drafted from `git log v1.5.8..HEAD` and the compatibility suppressions, not from the short `## Unreleased` stub alone. CLBlast is not claimed as a speedup. The reverted INT8 SIMD prefill path is not claimed as a speedup. A pre-deletion review caught one stale claim (MicroGpt `--silk` was added and then removed; MicroGpt stays CPU-only) and corrected it before this review was treated as final. Re-review before tagging if commits land after this prep.

## Release Process

### 5. Benchmarks

**Status:** **Not run.** Human instruction: use existing artefacts and README numbers. No canonical runner invocation.

**Composition:** `python release/compose-benchmarks.py --target 1.5.9 --from vCurrent --baseline 1.5.8 --allow-missing pytorch-refs` produced `PASS_COMPOSED`. Fresh: none (`vCurrent` has no runner-owned filenames). Carried from `release/v1.5.8`: `core`, `incident`, `incident-1m-nivara`, `incident-1m-polars`, `inference-cpu`, `inference-silk`, `inference-blas`, `finetuning`, `embeddinggemma2`. Waived: `pytorch-refs`.

**Hand copy (not a composed leg):** compose does not copy any pytorch file when the leg is waived, because the owned map requires `pytorch-distilbert-sst.txt` and that file is absent from both v1.5.8 and vCurrent. The five files that do exist were copied by hand from `release/v1.5.8/` after compose. The manifest still says `WAIVED_MISSING`. The note is `release/v1.5.9/pytorch-refs-hand-copy.txt`. Do not re-run compose with `--force`; that deletes those five names.

**Waiver record:** reason=human instructed no benchmark run; owner=release prep; baseline=`release/v1.5.8` (`PASS_COMPOSED`); carried=the nine legs above; waived=`pytorch-refs` (hand copy of five files; `pytorch-distilbert-sst.txt` not captured); Silk/BLAS chain=v1.5.9 carries v1.5.8, which carried v1.5.7 (laya `rc=1`, missing checkpoint; later commits named the blocker and recorded gates exiting 0, then the capture was cancelled; not remeasured); no numbers fabricated and no cross-session/cross-machine ratios computed.

**Supplementary promotion:** tracked `release/vCurrent/` files other than `_placeholder.txt` were copied into `release/v1.5.9/` under the same relative names (embeddinggemma2 probes, incident quick captures, int8/int4 prefill, spaceops bench, `qwen-bench/`, `silk-parity-evidences/`). They are not canonical legs. `incident-analyze-silk-A-quick.txt` was not renamed to `nivaraincident-silk.txt`.

**v1.5.8 friction addressed without a rerun:** README and model-doc provenance now says v1.5.9 did not rerun. Numeric cells were not rolled or recomputed. `python release/check-benchmark-rules.py` passed. Two inference rows had said `carried` in the same row as a same-session CPU slowdown; the baseline cells now say `v1.5.7 baseline, not rerun`, and the footnote states the carry. `samples/NivaraFineTuning/BERT-TUNING.md` paired matrix stays on the v1.5.4 capture because the v1.5.8 artefact does not contain it.

### 6. CI / local verification during prep

- `cmd /c release\run-benchmarks.cmd --help` — exit 2.
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` — passed (workspace-load warnings only).
- `dotnet build Nivara.slnx -c Release -v minimal` — passed (0 warnings, 0 errors).
- `dotnet pack` both projects `-c Release --no-build -p:PackageVersion=0.0.0-ci` — passed against baseline 1.5.8.
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --no-build --filter "FullyQualifiedName~Nivara.Tests.Docs"` — passed (66/66).
- Full filtered suite — not run locally. CI is the gate.

### 7. Missed steps / process friction

- **Compose cannot carry a partial `pytorch-refs` leg.** Adding `pytorch-distilbert-sst.txt` to the owned map made the previous baseline incomplete. `--allow-missing` drops the files that do exist. Hand copy was the chosen workaround. #2067 tracks a real fix. Do not treat the hand copy as a composed leg.
- **`incident-silk` is a runner leg and not a compose leg.** `--allow-missing incident-silk` would exit 2 (unknown leg). No canonical artefact exists. #2067.
- **Uncaptured canonical rows remain.** The runner comment lists Laya, distilbert_sst, modernbert, smollm, the Qwen plain pair, and the finetuning Silk device line. Capture was cancelled before this prep. #2066. Do not full-replay the inference profile to collect them.
- **Package validation baseline is `1.5.8`.** Correct. Bump to 1.5.9 only after v1.5.9 is published (RELEASING Step 10b). Next dev line after publish remains `1.6.0-preview` unless the human chooses otherwise.
- **Tag and push were not done.** A `v*` tag publishes to NuGet. Offered only after the human confirms.

## Local verification outcome

- [x] `cmd /c release\run-benchmarks.cmd --help` exits 2
- [x] `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- [x] `dotnet build Nivara.slnx -c Release`
- [x] `dotnet pack` (Nivara + Nivara.Extensions, `PackageVersion=0.0.0-ci`, against 1.5.8 baseline)
- [x] Targeted docs tests (66/66, `FullyQualifiedName~Nivara.Tests.Docs`)
- [ ] Full filtered suite — not run locally; CI is the gate
- [x] Benchmarks not run; evidence composed: `release/v1.5.9/status.txt` = `PASS_COMPOSED`. `pytorch-refs` waived, five files hand-copied. Supplementary vCurrent files promoted.
- [x] `python release/check-benchmark-rules.py` passed after provenance edits
- [x] Changelog reviewed against `git log v1.5.8..HEAD` and compatibility suppressions (re-review before tagging if commits land)
- [x] Release review written to `release/v1.5.9/RELEASE-REVIEW.md` (not under `docs/`)
- [x] Docs refresh tracking issue: #2064
- [x] Benchmark carry-forward tracking issue: #2065
- [x] Uncaptured rows: #2066
- [x] Compose/runner drift: #2067

---

*Recorded during the v1.5.9 release prep on 2026-12-25.*
