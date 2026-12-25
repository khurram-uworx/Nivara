# v1.5.9 release prep

Prepare and finalize Nivara v1.5.9 on `release/v1.5.9` (from `main` at `cbc739d1`). Follow `RELEASING.md`. Do not run benchmarks. Do not push, open a PR, or tag until the human confirms.

Reminder: as each task executes, if deferred work or a concern appears outside this plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record it here. Do not hold it in memory.

## GitHub issues log

- [ ] (pending) docs-refresh tracking issue from `release/TASK-TEMPLATE-DOCS.md`
- [ ] (pending) benchmark carry-forward / table-provenance tracking issue from `release/TASK-TEMPLATE-BENCHMARKS.md`
- [ ] (pending) uncaptured canonical benchmark rows (runner comment in `release/run-benchmarks.cmd`; no open issue found)

## Problem

`main` is 412 commits / 362 non-merge commits past `v1.5.8` (2026-12-20). `VersionPrefix` is still `1.6.0-preview`. `CHANGELOG.md` `## Unreleased` covers only the BLAS choice break, CLBlast/OpenBLAS sessions, the BF16 INT8 upload fix, and LoRA target canonicalization. It does not describe the rest of the range (INT4, SpaceOps, VDM calibration, classifier INT8, incident Silk, sample Silk paths).

v1.5.8 retrospective (`release/v1.5.8/RELEASE-REVIEW.md`) left process gaps. This prep must close the ones that can be closed without a new benchmark run, and must not repeat the ones that were process mistakes.

## Constraints (human)

- Branch name is `release/v1.5.9` (confirmed).
- Do not run any benchmark. Use existing artefacts and numbers from `release/vCurrent/` and the READMEs / model docs.
- Do not fabricate numbers. Do not compute cross-session or cross-machine ratios.
- Release review goes to `release/v1.5.9/RELEASE-REVIEW.md`, not `docs/`.
- Push, PR, and tag stay human-confirmed. A `v*` tag publishes to NuGet via `.github/workflows/cd.yml`. Do not tag in this prep.

## Last-release issues and what this prep does

1. **Docs coverage pin churn** (carried since v1.5.0). No structural fix. Review stays under `release/`. `docs/TODO.md` is scan-excluded (`DocSnippetExtractor.ScanExcludedDocuments`).
2. **Prerelease package dependencies.** No `Version=` prerelease pins in `Directory.Packages.props` at plan time. Reconfirm before the version-bump commit. Do not bump dependency versions in this prep.
3. **Docs refresh applied unevenly.** Create the Step 2/Step 6 tracking issue from `release/TASK-TEMPLATE-DOCS.md` and actually review the required set. Named owner: release prep.
4. **Changelog completeness.** Replace `## Unreleased` with `## [1.5.9] - 2026-12-25` only after reviewing `git log v1.5.8..HEAD`. Describe shipped behavior, not abandoned probes (CLBlast is not a speed claim; INT8 SIMD was reverted).
5. **Silk/BLAS Laya `rc=1`.** Diagnosed after v1.5.8 (missing checkpoint named; Silk/BLAS gates recorded exiting 0; capture then cancelled). Do not rerun. Carry the v1.5.8 silk/blas artefacts, which themselves were carried from v1.5.7. Record the chain. Do not publish a fresh ratio.
6. **Runner deleted partial artefacts / partial runs wrote `PASS`.** Fixed on the v1.5.8 line and still present in `release/run-benchmarks.cmd`. Verify, do not regress. Smoke-check `--help` (exit 2) is a parse check, not a benchmark, and is in scope.
7. **README tables skipped at v1.5.8 tag time.** Current `main` model docs and `samples/NivaraInference/README.md` already cite v1.5.8 evidence with carry marks. For v1.5.9, update provenance to "carried from v1.5.8 into v1.5.9; not rerun". Do not roll Current to Prev or recompute Δ%.
8. **New friction that would block this composition** (found while reading the runner vs compose map). Address it in this prep so the release folder can be honest:
   - `release/run-benchmarks.cmd` owns `incident-silk` → `nivaraincident-silk.txt`. `release/compose-benchmarks.py` does not know that leg, so a compose silently drops it.
   - Compose `pytorch-refs` now requires `pytorch-distilbert-sst.txt`. `release/v1.5.8/` does not have that file (the command was added after the baseline). A strict compose therefore marks the whole leg missing and writes nothing unless the leg is waived, which also drops the five pytorch files that do exist.

## Decisions

Resolved by the human instruction (not re-opened):

- No benchmark run. Canonical legs come from baseline `release/v1.5.8` (`status.txt` = `PASS_COMPOSED`), not from a new runner invocation.
- `release/vCurrent/` is supplementary evidence, not a canonical-leg source. Its files do not use runner-owned names. Do not rename a quick capture onto a canonical artefact name.

Recommended and included in this plan (tooling, release-folder only; stop at G1 if the human rejects it):

- Teach compose a `CARRIED_PARTIAL` status. When the baseline has a non-empty subset of a leg's owned files and `--from` does not supply the missing ones, copy the files that exist, record the absent names as `baseline_absent`, and do not fail a non-required leg for that gap. A required leg that is only partial still fails. A leg with zero files in both sources stays `MISSING` and still needs `--allow-missing`.
- `PASS_COMPOSED` remains valid only when no leg is `MISSING`. `CARRIED_PARTIAL` and `WAIVED_MISSING` are recorded gaps, not missing required evidence.
- v1.5.9 composition: `--from vCurrent --baseline 1.5.8 --allow-missing incident-silk`. Expected result: every other leg `CARRIED` except `pytorch-refs` = `CARRIED_PARTIAL` (`pytorch-distilbert-sst.txt` baseline-absent). `incident-silk` = `WAIVED_MISSING`. No leg `FRESH` (vCurrent has no canonical owned file).

Rejected alternatives:

- `--allow-missing pytorch-refs` alone. Compose would not copy the five existing pytorch captures.
- Hand-writing `status.txt` / the manifest after a failed compose. That forges the success marker the policy treats as evidence.
- Copying `incident-analyze-silk-A-quick.txt` to `nivaraincident-silk.txt`. Different protocol (1 iteration, quick capture, 2026-12-22). It is supplementary only.

## Proposed changes

### 1. Compose contract (process fix)

In `release/compose-benchmarks.py`:

- Add `incident-silk`: `["nivaraincident-silk.txt"]` to `LEG_ORDER` / `OWNED_ARTIFACTS`, in the same order as the runner.
- When `not fresh_ok` and baseline has some but not all owned files, and the leg is not `--require-fresh`: status `CARRIED_PARTIAL`, copy present files only, record `baseline_absent` and `copied`.
- Do not add that case to `errors` unless the leg is required.
- Totals gain `carried_partial`. `status.txt` `PASS_COMPOSED` when `missing == 0`. Summary lines name absent files.
- Document the status in `release/README.md` and `RELEASING.md` (Step 5 composition contract). Do not weaken the "missing `status.txt` means incomplete" rule.

Sketch of the new branch, after the existing `base_ok` checks:

```python
elif not must_be_fresh and len(base_missing) < len(OWNED_ARTIFACTS[leg]) and len(base_missing) > 0:
    # baseline has a non-empty subset; copy those files, record the rest
    status = "CARRIED_PARTIAL"
    if is_required:
        errors.append(...)
```

`copy_leg_artifacts` must skip names that are not present. Do not copy from `--from` for a partial leg (vCurrent must not be mixed into a baseline leg).

### 2. Compose the release folder

```powershell
python release/compose-benchmarks.py --target 1.5.9 --from vCurrent --baseline 1.5.8 --allow-missing incident-silk --dry-run
python release/compose-benchmarks.py --target 1.5.9 --from vCurrent --baseline 1.5.8 --allow-missing incident-silk
```

Waiver record (required, goes in the review, the benchmark issue, and the PR body later):

- Reason: human instructed no benchmark run for v1.5.9. Use existing artefacts only.
- Owner: release prep.
- Baseline: `release/v1.5.8` (`PASS_COMPOSED`, 2026-12-19).
- Carried legs: all canonical legs whose owned files are complete in v1.5.8.
- Partial: `pytorch-refs` missing `pytorch-distilbert-sst.txt` (runner command added after v1.5.8; not captured).
- Waived: `incident-silk` (leg added after v1.5.8; no canonical artefact in v1.5.8 or vCurrent).
- Silk/BLAS chain: v1.5.9 carries v1.5.8, which carried v1.5.7. Laya `rc=1` was a missing-checkpoint failure; later commits named the blocker and recorded gates exiting 0, then the capture was cancelled. Not remeasured.
- No numbers fabricated. No cross-session ratios computed.

After compose, copy supplementary vCurrent evidence into `release/v1.5.9/` without overwriting owned leg files:

- `embeddinggemma2-*.txt` (2026-12-23 probes; not `nivarainference-embeddinggemma2.txt`)
- `incident-analyze-cpu-A-quick.txt`, `incident-analyze-silk-A-quick.txt`
- `int8-int4-prefill-2043.txt`, `int8-int4-prefill-2043-quick-allshapes.txt`
- `spaceops-silk-bench.txt`
- `qwen-bench/`
- `silk-parity-evidences/`
- Do not copy `_placeholder.txt`.

### 3. Version and changelog

- `Directory.Build.props`: `<VersionPrefix>1.5.9</VersionPrefix>`.
- Both csproj `PackageReleaseNotes`: one self-contained paragraph for v1.5.9, not accumulated. Leave `PackageValidationBaselineVersion` at `1.5.8` (Step 10b is after NuGet publish).
- `CHANGELOG.md`: cut `## [1.5.9] - 2026-12-25` from a full `v1.5.8..HEAD` review. Style matches the 1.5.8 entry (Breaking / Added / Changed / Fixed / Performance, issue refs where the log has them).

Changelog outline to verify against the log (not a substitute for the review):

- Breaking: BLAS choice API (`UseBlas` / `EnterBlas` / `BlasOptions` removed; `UseOpenBlas` / `UseClBlast` return sessions or null). Audit `PublicAPI` shipped removals and `CompatibilitySuppressions.xml` for any other intentional break (SpaceOps result-shape / `PopulationShiftResult` rename is a candidate) and include only what the diff confirms.
- Added: CLBlast device-buffer session (ADR-013; probe is not a speed claim), OpenBLAS host-span session, INT4 block-32 weight/kernels and Llama INT4 dispatch, INT8 block-32 dequantize and classifier INT8 runtime, LoRA provenance verify API, Silk-native LoRA merge, SpaceOps decision client / corpus tools / GPU distance+MMD, VDM calibration diagnostics and threshold selection, NivaraGpt/MicroGpt `--silk`.
- Changed: quantization / Silk prefill uses native INT8/INT4 weights; benchmark runner names the Laya missing-checkpoint blocker and adds still-uncaptured commands.
- Fixed: BF16 INT8 upload quantizes the transposed layout once; INT4/INT8 CPU matmul accumulation aligned with Silk prefill; INT4 kernel registration/indexing/RoPE; LoRA manifest target canonicalization; SilkRuntime.Dispose drain; incident Silk null-mask schema.
- Performance: branchless INT4 prefill adopted; INT8 SIMD tried and reverted (do not claim a speedup); EmbeddingGemma2 device-resident gather+scale fusion.

### 4. Docs provenance (no new measurements)

Update recording / "last reading" lines so a v1.5.9 reader is not told these numbers were measured for v1.5.9:

- `tests/Nivara.PerformanceTests/README.md`
- `samples/NivaraIncident/README.md`
- `samples/NivaraInference/README.md` (summary + OpenBLAS section)
- `samples/NivaraFineTuning/README.md` and `samples/NivaraFineTuning/BERT-TUNING.md`
- Model docs that already say "v1.5.8 evidence": `docs/DISTELBERT.md`, `docs/MODERNBERT.md`, `docs/LAYA.md`, `docs/VISION.md`, `docs/SMOLLM.md`, `docs/QWEN.md`, `docs/EMBEDDINGS.md`

Rule: keep the numeric cells. Change the provenance sentence to carried-from-v1.5.8-into-v1.5.9. Where a cell is already `(carried)` or `—`, leave it. Do not recompute Δ%, speedup, or slowdown.

Where a doc already cites a vCurrent supplementary capture (SpaceOps bench, Qwen GGUF, EmbeddingGemma2 probe, INT8/INT4 prefill), retarget the path to the `release/v1.5.9/` copy and keep that capture's own date/machine line. Do not merge it into the canonical release table.

Step 2 review set, each with owner "release prep" and a status:

| Doc | Check |
|---|---|
| `README.md` | version/install claims, no stale 1.5.8-as-current if it states a version |
| `GETTING-STARTED.md` | API drift, especially BLAS choice if mentioned |
| `ARCHITECTURE.md` | ADR-013 / device BLAS if the architecture text names the old BLAS API |
| `docs/AUTODIFF.md` | INT4 / mixed precision claims vs shipped API |
| `EXAMPLES.md` | removed `UseBlas` / `EnterBlas` / `BlasOptions` |
| `samples/README.md` | sample inventory |
| `AGENTS.md` | version facts, publishing, dependency claims vs `cd.yml` / csproj |
| `RELEASING.md` | compose contract after the partial-carry change; OIDC claims already match `cd.yml` (`id-token: write`, `NuGet/login@v1`, `--skip-duplicate`) |
| `docs/adr/` | ADR-013 is the release's decision record; confirm the index line in `AGENTS.md` still matches |

Also grep the reviewed docs for `UseBlas`, `EnterBlas`, `BlasOptions`, `1.6.0-preview`, and `TypeSafeAI` / `typesafe` leftovers.

### 5. Tracking issues and review

- Create the two release issues from the templates (body file, not inline `--body`). Title them for v1.5.9. Fill the inventories with the waiver above. Close them in the same prep only if every row is reviewed or explicitly carried/waived; otherwise leave open and link from the review.
- Create an issue for the uncaptured canonical rows named in `release/run-benchmarks.cmd` (Laya CPU/Silk/BLAS, distilbert_sst, modernbert, smollm, qwen plain pair, finetuning Silk device line) if none exists. That is the follow-up so the next release does not rediscover the runner comment.
- Write `release/v1.5.9/RELEASE-REVIEW.md` on the v1.5.8 pattern: what went well, carried bugs, benchmark waiver, local verification, missed steps.

### 6. Explicitly out of this prep

- Step 8 tag and Step 9 NuGet watch. Offered only after the human asks to push.
- Step 10 version reset and baseline bump. After publish only. Baseline stays `1.5.8`.
- Any benchmark command, including `--profile smoke`.
- Full filtered `dotnet test`. Ask before any `dotnet test`. Targeted docs tests are the planned check if `docs/` changes besides `docs/TODO.md`; ask before running them.

## Verification

- `cmd /c release\run-benchmarks.cmd --help` exits 2 (parse smoke, not a benchmark).
- Compose dry-run matches the expected leg statuses, then the real compose writes `PASS_COMPOSED`.
- `python release/check-benchmark-rules.py` after provenance edits. Carried rows must not gain a new ratio.
- `dotnet build Nivara.slnx -c Release` before the version-bump commit is treated as release evidence.
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` before the prep is called complete.
- `dotnet pack` both projects `-c Release --no-build -p:PackageVersion=0.0.0-ci` against baseline `1.5.8`.
- Ask before `dotnet test`. If docs other than `docs/TODO.md` change, the planned targeted run is `FullyQualifiedName~Nivara.Tests.Docs`.

## Planned commits

1. `docs: plan v1.5.9 release in TODO.md` (this file)
2. `fix: carry partial benchmark legs and register incident-silk` (compose + README/RELEASING contract)
3. `chore: compose v1.5.9 benchmark evidence from v1.5.8 and vCurrent` (folder + supplementary copies; no number invention)
4. `chore: prepare v1.5.9 release (version bump, release notes, changelog)`
5. `docs: mark v1.5.9 benchmark tables carried from v1.5.8` (provenance only)
6. `docs: add v1.5.9 release review` (and issue links)

Extra commits only for review findings. Do not amend.

## Blast radius

- `release/compose-benchmarks.py`, `release/README.md`, `RELEASING.md`: composition contract. Callers are humans and release prep. No library consumer. No existing test project covers the script; the dry-run is the check.
- `release/v1.5.9/**`: new folder. Must not modify `release/v1.5.8/` or older.
- `Directory.Build.props`, both packable csproj `PackageReleaseNotes`: package version metadata. Baseline version unchanged, so pack validation still compares to published 1.5.8.
- `CHANGELOG.md` and the listed docs: reader-facing. Doc pin risk is real if a `docs/*.md` file is added or a citation count changes. This plan does not add a doc file other than `docs/TODO.md` (excluded). Provenance edits must not add `File.cs:NN` citations. If a citation count would move, stop and record it rather than bumping pins inside a release commit.
- No `src/` behavior change planned. If the changelog audit finds a doc that still calls the removed BLAS API, that is a doc fix, not an API change.

## Grounding (G1, filled before implementation)

- NuGet trusted publishing (Microsoft Learn, 2026-12-25 fetch): OIDC short-lived key, `id-token: write`, policy must match the workflow file name. `cd.yml` uses `NuGet/login@v1` and `id-token: write`. `RELEASING.md` already matches. No publish-mechanism edit required. Temporary keys last 1 hour; the workflow requests the key immediately before push, which matches the doc.
- Package validation baseline must stay at the published version (`1.5.8`) until Step 10b. Do not bump it in this prep.
- Code navigation was by reading `compose-benchmarks.py`, `run-benchmarks.cmd`, `cd.yml`, `Directory.Build.props`, both `PublicAPI.Unshipped.txt` heads, and the v1.5.8 manifest. code-memory was not required: this prep does not change a library symbol graph.
- Red flag carried into the Decisions section: compose cannot produce an honest `PASS_COMPOSED` from v1.5.8 under the current owned map without the partial-carry change or a hand-forged marker. Implementation of that change waits for human clearance of this plan.
