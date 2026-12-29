# Releasing Nivara

This document describes how to cut a new release of the `Nivara` and `Nivara.Extensions`
NuGet packages. Publishing is automated by the tag-triggered CD workflow
(`.github/workflows/cd.yml`), so the main work is updating docs, bumping versions, creating the tag, and
publishing the GitHub Release.

## Prerequisites

- Push access to `khurram-uworx/Nivara`.
- **NuGet publishing (OIDC / trusted publishing)** — the CD workflow (`.github/workflows/cd.yml`) publishes via GitHub Actions OIDC: it requests `id-token: write`, uses `NuGet/login@v1` to exchange the workflow OIDC token for a short-lived NuGet API key, and passes that temporary key to `dotnet nuget push`. No long-lived `NUGET_API_KEY` repository secret is required by the workflow. A matching trusted publishing / federated-credential policy must be configured for this repository/workflow in the NuGet account (nuget.org) so the token exchange can succeed.
- **.NET SDK** — use the version pinned in `global.json` (the repo target framework is declared in the `.csproj` files; `global.json` is the SDK pin CI honours).
- **Python 3 + PyTorch** — required for the NivaraInference and NivaraFineTuning
  benchmarks only. Install from https://pytorch.org/get-started/locally/. Verify with
  `python -c "import torch; print(torch.__version__)"`.
- **Model weights** — download HuggingFace weights before running inference benchmarks
  (see `samples/NivaraInference/README.md` Quick start for `hf download` commands).
- **NivaraIncident dataset** — generate before running incident benchmarks, then delete after benchmarks complete (the generated data is large and not needed once captured). Use the `NivaraIncident` project (not a `.Cli` suffix):
  ```powershell
  dotnet run --project samples/NivaraIncident -c Release -- generate --dataset ./samples/data/benchmark-1m --scenario A --scale 1
  ```
  Cleanup after benchmarks:
  ```powershell
  Remove-Item -Recurse -Force samples/data/benchmark-1m, samples/data/incident-lab
  ```

## Release checklist

### Step 1 — Draft the changelog

In `CHANGELOG.md`, replace the `## Unreleased` heading (if any) with
`## [X.Y.Z] - YYYY-MM-DD` and make sure every user-visible change since the last tag is
captured — breaking changes first, then features/fixes. Use the previous release entry as a
style template.

Before finalizing, review `git log <previous-tag>..HEAD --oneline` (and the merged PRs/issues it
represents) against the draft. Add any missed user-visible changes. Revise or remove entries that
became stale because later work enhanced, narrowed, or replaced an earlier approach — the
changelog should describe the shipped behavior, not an abandoned intermediate attempt. Record the
review in the release PR/checklist, naming the actual previous tag and outcome, e.g.
`Changelog reviewed against git log <previous-tag>..HEAD; no missed or stale user-visible entries`
(or list the adjustments made).

### Step 2 — Update public docs

Review these files for anything that changed since the last tag and refresh as needed:
- `README.md`
- `GETTING-STARTED.md`
- `ARCHITECTURE.md`
- `docs/AUTODIFF.md`
- `EXAMPLES.md`
- `samples/README.md`
- `AGENTS.md`
- `RELEASING.md` (if release/publish/tooling mechanics changed)
- The `docs/adr/` decision records, when a change matches an ADR decision.

For `README.md`, `AGENTS.md`, and `RELEASING.md`, explicitly verify claims about tooling, publishing, dependencies, and measured figures against the current source of truth (`.github/workflows/*`, `*.csproj`, and current test/build artifacts) so drift does not carry into the release.

**Always create a GitHub issue** to track docs refresh for the release (use `gh issue create --repo khurram-uworx/Nivara`). Use `release/TASK-TEMPLATE-DOCS.md` as the canonical issue body/checklist template so the full Step 2/Step 6 review set, named owners, source-of-truth checks, and scope justifications are consistent. Title it clearly, e.g. `[release vX.Y.Z] Docs refresh (Step 2/Step 6)`, and link it from the PR. If the full review is completed before opening the PR, still create the issue and close it with a note (or reference it in the PR) so the release process always produces this tracking issue. See #1507 for the standing enforcement policy.

### Step 3 — Bump package versions

In `Directory.Build.props`, set `<VersionPrefix>` to the new version. This is the single
repo source of truth for the package version (both `Nivara` and `Nivara.Extensions` inherit it).

In both `src/Nivara/Nivara.csproj` and `src/Nivara.Extensions/Nivara.Extensions.csproj`,
update `<PackageReleaseNotes>` to summarize the new release (the previous release's notes
are not accumulated).

The CD workflow overrides the version at pack time via `-p:PackageVersion=$(VERSION)`, but
keeping `VersionPrefix` in sync means a plain local `dotnet pack` also produces the right
version.

### Step 4 — Capture machine configuration

Before measuring, record the machine config **once** and reuse it across all perf documents.
Include it in each document's recording line using the format:

```
*Recorded YYYY-MM-DD — <CPU model>, <logical cores> logical processors, .NET <version>, <extra context>.*
```

For example:
```
*Recorded 2026-08-21 — Intel Core Ultra 7 255H, 16 logical processors, .NET 10.0.11, 10M records, scenario A.*
```

Record at minimum: CPU model and core count, .NET SDK/runtime version, and any
environment-specific notes (OS, RAM, whether the machine was idle or busy, GPU present
but unused, etc.).

### Step 5 — Run benchmarks and update docs

> **⚠️ Record only real measured numbers. Do NOT update recording dates, machine info, or
> table values without first running the corresponding benchmark command and capturing its
> output.** If a benchmark is not run, do not fake or carry forward stale numbers as if they
> were fresh. Use the carry-forward/waiver flow below when a leg is intentionally not rerun.

**Always create a GitHub issue** to track benchmark table refresh work for the release (use `gh issue create --repo khurram-uworx/Nivara`). Use `release/TASK-TEMPLATE-BENCHMARKS.md` as the canonical issue body/checklist template so the scope, artefact inventory, carry-forward rules, and verification are consistent. Title it clearly, e.g. `[release vX.Y.Z] Refresh benchmark README tables from release/vX.Y.Z artefacts`, and include links/paths to the committed evidence under `release/vX.Y.Z/`. If tables are fully refreshed before opening the PR, still create the issue and close it with a note (or reference it in the PR) so the release process always produces this tracking issue.

#### Required vs optional / carry-forward policy (issue #1615)

Benchmark evidence is **leg-based** (same ownership map as `release/run-benchmarks.cmd`).

| Leg | Default class | When to rerun | Carry-forward / waiver |
|---|---|---|---|
| `core` | Required (present) | Every release by default; may be carried only with explicit recorded waiver | Allowed only with explicit waiver + baseline provenance |
| `incident` | Required (present) | Every release by default; may be carried only with explicit recorded waiver | Allowed only with explicit waiver + baseline provenance |
| `incident-silk` | Affected-area / waivable | When Silk/OpenCL incident path is affected, or by opt-in/cadence | Carry forward from accepted baseline with manifest/provenance + PR note |
| `incident-1m-nivara` | Affected-area / waivable | When incident/query/perf path or 1M comparison is affected, or by opt-in | Carry forward from accepted baseline with manifest/provenance + PR note |
| `incident-1m-polars` | Affected-area / waivable | When 1M comparison is affected and Python/Polars env available, or by opt-in | Carry forward / waive with reason; no cross-basis ratios |
| `inference-cpu` | Affected-area / waivable | When inference/runtime/model-loading/quant/kernel paths affected, or by opt-in/cadence | Carry forward from accepted baseline with manifest/provenance + PR note |
| `inference-silk` | Affected-area / waivable | When Silk/OpenCL/GPU inference paths affected, or by opt-in/cadence | Carry forward with waiver; if rerun, Silk comparability rules apply |
| `inference-blas` | Affected-area / waivable | When BLAS/CPU inference paths affected, or by opt-in/cadence | Carry forward with waiver; if rerun, BLAS comparability rules apply |
| `pytorch-refs` | Affected-area / waivable | When inference numbers are refreshed and reference comparison is needed | Carry forward with waiver; keep same-model comparability |
| `finetuning` | Affected-area / waivable | When training/fine-tuning paths affected, or by opt-in/cadence | Carry forward with waiver |
| `embeddinggemma2` | Affected-area / waivable | When EmbeddingGemma2 path affected, or by opt-in/cadence | Carry forward / waive with reason |

- **Default required:** `core` and `incident` must be present in the final release evidence (fresh or carried). Carrying them forward is allowed only with an explicit maintainer waiver recorded in PR/review; when composing, waiving a required leg requires both `--allow-missing <leg> --waive-required` so `waived_required` is recorded in the manifest, summary, and `status.txt`.
- **Heavy legs are opt-in by area/cadence:** run the legs affected by the release; carry forward unaffected legs from an explicit baseline. A full run is still recommended for perf-sensitive releases or periodic cadence.
- **Waiver record (required):** reason, owner, baseline release, carried/waived legs, affected-area justification, and confirmation that no numbers were fabricated and no cross-session/cross-machine ratios were computed.
- **Baseline:** explicit versioned folder with canonical artefact names and known provenance (`status.txt` `PASS` or `PASS_COMPOSED`, or maintainer-accepted evidence). Do not assume `N-1`.

#### Accumulate in vCurrent, compose at release time

Run only the affected legs into `release/vCurrent/` during active work (runner appends/owns per-leg artefacts):

```powershell
cmd /c release\run-benchmarks.cmd Current --profile smoke
cmd /c release\run-benchmarks.cmd Current --legs inference-silk
```

Then compose the canonical release folder from fresh + baseline artefacts:

```powershell
python release\compose-benchmarks.py --target X.Y.Z --from vCurrent --baseline 1.5.5 --dry-run
python release\compose-benchmarks.py --target X.Y.Z --from vCurrent --baseline 1.5.5 --allow-missing <legs-with-waiver>
# Only if a required leg (core/incident) is explicitly waived:
python release\compose-benchmarks.py --target X.Y.Z --from vCurrent --baseline 1.5.5 --allow-missing core --waive-required
```

Compose checks its leg/owned-artefact map against `release/run-benchmarks.cmd` on startup and exits 2 on drift instead of silently dropping a runner leg. It copies complete legs whole from one source, writes `benchmark-manifest.json` (provenance), a composed `run-summary.txt`, and `status.txt` = `PASS_COMPOSED` only when all required/unwaived legs are present. For an explicitly waived incomplete leg (`--allow-missing <leg>`), compose copies every owned artefact that exists in `--from` (preferred per file) or `--baseline`, records `copied_files` (name → source), `present`, and `missing` in the manifest/summary and `waived_copied_files` in the summary/status, and keeps the leg as `WAIVED_MISSING` (never `FRESH`, `CARRIED`, or `result=PASS`). Missing `status.txt` remains incomplete.

Each benchmark has a `## Release Benchmark` section in its README with exact commands,
prerequisites, and table-update instructions. Run them in order:

| # | Benchmark | README | Prerequisites |
|---|-----------|--------|---------------|
| 1 | Core perf harness | `tests/Nivara.PerformanceTests/README.md` | .NET SDK only |
| 2 | NivaraIncident | `samples/NivaraIncident/README.md` | Generated dataset (see Prerequisites) |
| 3 | NivaraInference (CPU) | `samples/NivaraInference/README.md` | Python + PyTorch + model weights |
| 3a | NivaraInference (Silk/OpenCL) | `samples/NivaraInference/README.md` | OpenCL GPU + AC power + model weights |
| 3b | NivaraInference (BLAS) | `samples/NivaraInference/README.md` (OpenBLAS section) | OpenBLAS DLL (`lib/libopenblas.dll`) + model weights |
| 4 | NivaraFineTuning | `samples/NivaraFineTuning/README.md` | Python + PyTorch + model weights |

For each benchmark selected by the policy above: **open the README → follow the `## Release Benchmark` section →
run the commands → update the tables with fresh Prev/Current numbers.** For legs not rerun, carry forward from the explicit baseline via `release/compose-benchmarks.py` and record the waiver (no fabricated or cross-session ratios). A full run is opt-in/recommended for perf-sensitive or cadence releases.

**Inference model-doc sync (required when inference legs are refreshed/carried):** Per-model docs are the detailed source of truth for each model's benchmark reading (numbers, machine/device/driver, artefact paths, carried/waived provenance, comparability notes). `samples/NivaraInference/README.md` is the cross-model summary table only — keep it concise and do not duplicate detailed per-model provenance there. When inference benchmark numbers are refreshed or carried forward, update the corresponding model-doc "Release benchmark (last reading)" tables from the same artefacts/session first, then refresh the summary row(s) in `samples/NivaraInference/README.md`:
- `docs/DISTELBERT.md` (MiniLM, DistilBERT, DistilBERT SST-2)
- `docs/MODERNBERT.md`
- `docs/LAYA.md`
- `docs/VISION.md` (MobileNetV2, ResNet-18)
- `docs/SMOLLM.md`
- `docs/QWEN.md`
- `docs/EMBEDDINGS.md` (EmbeddingGemma2, when in scope)

Use the hidden-marker blocks (`<!--hidden-start:...-->` / `<!--hidden-end:...-->`) where present. Keep provenance (release version, machine/session, artefact paths, carried/waived notes) with the model-doc table; do not compute cross-session ratios. The core-perf JSON regen helper (`release/regen_perf_table.py`) applies only to the 6-column core harness schema; inference tables are manual/marker-based unless a schema-specific helper is added.

For the core perf harness (`tests/Nivara.PerformanceTests`), run with `--json release/vX.Y.Z/nivara-perf.json --runs 3` (Release, idle machine) and **commit** `nivara-perf.json` (and any kept console capture, e.g. `core.txt`) under `release/vX.Y.Z/` as required release evidence (or carry forward with explicit waiver/provenance as above).

**Cross-machine/cross-session rule:** if the Prev reading was on a different machine, a different session, or a materially different measurement setup, set **Prev to `—`** (or mark the value `(carried)`) and note the difference in the table footer. Do not compute ratios/Δ% across machines/sessions. Run `python release/check-benchmark-rules.py` before publishing; carried rows must not contain computed ratios/Δ%.

**BLAS backend (when inference-blas leg is run):** every model that supports `--openblas` (minilm,
distilbert, modernbert, laya) must run the BLAS variant in the same session and record a
BLAS column (ms, same units as the CPU column) plus both `--threads` (row-blocks, default 1) and `--openblas-threads` (OpenBLAS pool, default 1), following the
`## OpenBLAS acceleration` section of `samples/NivaraInference/README.md` (recommended
thread counts per model). Pass both `--threads` and `--openblas-threads` explicitly in runner commands/captures (do not rely on defaults). Deviations from recommended settings must be noted in the artefact and PR. BLAS runs are CPU-only and require `lib/libopenblas.dll`. If the leg cannot run, carry it forward from an accepted baseline with an explicit waiver (reason/owner) or record the blocker; do not publish fabricated numbers.

**Silk backend (when inference-silk leg is run):** every sample that supports a `--silk`
variant (`minilm`, `distilbert`, `distilbert_sst`, `laya`, `modernbert` where
applicable, `embeddinggemma2`, and the Qwen generation paths) must run **both** the CPU and the Silk
variant in the same session and record a Silk column (ops/s or ms/op, same units
as the CPU column) plus its ratio. CPU-only numbers are not release-grade for a rerun once
the Silk backend ships as a first-class path (see issue #984). Silk runs are
AC-power-only and require the OpenCL device/vendor and driver version to be recorded alongside the
machine line **and in the capture output**. If the driver/version cannot be obtained from tooling, record `OpenCL driver: unavailable` explicitly (do not omit). If the leg cannot run, carry it forward from an accepted baseline with an explicit waiver (reason/owner) or record the blocker; do not publish fabricated numbers.

**Prompt/context comparability:** before publishing comparative ratios, confirm the compared runs use the same prompt/profile, token/context shape, decode cap, and protocol. If they differ (e.g. Qwen tool prompt vs plain prompt, or different decode caps), do not publish a ratio; label the capture/table row as non-comparable and state the mismatch. The canonical comparable Qwen CPU/Silk pair is the plain-prompt benchmark (`qwen --plain benchmark` on CPU, `qwen --silk benchmark` on Silk) with prompt tokens/cap/protocol recorded in capture output.

**Capture output for review:** a committed, reusable runner exists at
`release/run-benchmarks.cmd <version>` (see "Canonical runner" below). For a
one-off re-measurement, put every benchmark command in a temporary
`release.cmd` at the repository root that redirects each command's console
output to a working file under `release/vX.Y.Z/`, then run that script and
delete it afterwards (it is commit noise and must never be committed). Hand
back the file paths rather than pasting output into chat. Example lines
inside `release.cmd`:

```
@echo off
cd /d <repo-root>
dotnet run --project tests\Nivara.PerformanceTests -c Release -- --json release\vX.Y.Z\nivara-perf.json --runs 3 > release\vX.Y.Z\core.txt 2>&1
dotnet run --project samples\NivaraInference -c Release -- minilm benchmark > release\vX.Y.Z\minilm.txt 2>&1
```

**Running benchmarks as an agent (exact procedure):** long-running benchmarks
must NOT be run as a blocking foreground agent command — tool timeouts will
kill them. The required procedure is:

1. Ask the human for approval to run the benchmarks. If approval is granted,
   do not skip a runnable benchmark and record "deferred".
2. Create `release.cmd` at the repository root containing every benchmark
   command, each redirected to `release\vX.Y.Z\<name>.txt` (and the
   core harness to `release\vX.Y.Z\nivara-perf.json`).
3. Launch the script in the background with no timeout, e.g. a backgrounded
   shell command with timeout disabled (do not pass a finite timeout).
4. Wait for the completion notification; do not poll or sleep-wait.
5. Parse the resulting files and update the README tables from them.
6. Delete `release.cmd` before committing.

**Run benchmarks sequentially (never in parallel).** Benchmark runs take considerable time and contend for CPU/GPU/memory; parallel invocations skew results and waste the runs. Run one benchmark command/leg at a time, in order, and only start the next after the previous completes. When using the canonical runner, run one runner invocation at a time; when capturing commands manually, do not launch multiple benchmark commands concurrently. If a leg fails, debug/fix and rerun that leg sequentially.

**Runner smoke check (Windows, agent-run, required before benchmarks):** before launching the canonical runner or any recovery run, validate that `release/run-benchmarks.cmd` parses and its argument/help path executes. Run from the repo root on Windows:

```powershell
cmd /c release\run-benchmarks.cmd --help; if ($LASTEXITCODE -ne 2) { throw "run-benchmarks.cmd smoke check failed: expected exit 2 (usage), got $LASTEXITCODE" }
```

Expected result: exit code `2` (usage path). This catches `cmd.exe` parse/syntax errors and argument-path regressions (including CRLF/LF batch-file issues) early. It does **not** run benchmark legs, download models/data, or prove environment dependencies; treat it as a cheap pre-flight gate, then proceed with the canonical runner.

**Canonical runner:** `release/run-benchmarks.cmd <version>` is committed and
contains the full command set (core harness, NivaraIncident, NivaraInference
CPU/Silk/BLAS, PyTorch references, NivaraFineTuning) writing to
`release/v<version>/` (the runner adds the `v` prefix; pass the bare version,
e.g. `1.5.2`). For in-repo staging, pass `Current` to write to `release/vCurrent/`
(mutable, not canonical release evidence); promote to `release/vX.Y.Z/` before
release. Run it from the repo root in the background with no timeout, e.g.
`cmd /c release\run-benchmarks.cmd 1.5.2` launched as a backgrounded command. It
is the preferred entry point for both humans and agents; keep it updated when
benchmark commands change. See `release/README.md` for full usage and the
table-regeneration helper workflow.

**Runner success/failure contract:**

- `run-summary.txt` is written on every run. It records per-leg PASS/FAIL/SKIP/ALLOWED_MISSING, commands, exit codes, artefact checks, machine/timestamp, and selected flags.
- `status.txt` is written **only on full success** (`PASS`) by `run-benchmarks.cmd` for a non-partial full-profile run. The runner deletes stale `status.txt` at run start.
- Partial/recovery runs (`--profile` other than `full`, `--only-missing`, `--legs`, `--skip`, or `--allow-missing`) never write `PASS`. When their selected legs pass they write `overall=PASS_PARTIAL` in `run-summary.txt` and exit 0, but leave `status.txt` absent so a partial recovery cannot be mistaken for complete release evidence.
- `python release/compose-benchmarks.py` writes a composed `run-summary.txt` and a `benchmark-manifest.json`; it writes `status.txt` as `PASS_COMPOSED` only when every required/unwaived leg is present (fresh or carried with provenance), and exits 2 on compose/runner leg-map drift or when a required leg is in `--allow-missing` without `--waive-required`. `PASS_COMPOSED` is acceptable release evidence when the manifest/provenance and waiver record are present; partial waived legs copy present evidence with missing names recorded and stay `WAIVED_MISSING`.
- **Missing `status.txt` or a non-zero runner exit means the run failed or is incomplete/partial.** Do not treat partial captures as complete release evidence.
- The runner is leg-aware, checks exit codes after every command, verifies expected artefacts are present/non-empty, continues remaining independent legs after a failure, and exits non-zero if any selected required leg failed.

**Standard partial-capture recovery:**

1. Inspect `release/vX.Y.Z/run-summary.txt` (and missing `status.txt`) to identify missing/failed legs.
2. Re-run only missing legs on the original benchmark machine/environment:
   - `cmd /c release\run-benchmarks.cmd X.Y.Z --only-missing`
   - or target specific legs: `cmd /c release\run-benchmarks.cmd X.Y.Z --legs inference-cpu,pytorch-refs`
3. For environment-gated legs that cannot run, use `--skip <legs>` or `--allow-missing <legs>` only with an explicit reason recorded in the release PR/notes. Do not silently omit required legs.
4. Recovery reruns regenerate only the selected leg's owned artefact(s); unrelated existing artefacts are not overwritten. Aggregate capture files owned by a leg are regenerated for that leg rerun (no blind append duplication). Recovery runs report `PASS_PARTIAL` in the summary (not `PASS`) and do not write `status.txt`.
5. If any required leg remains unfetched/failed, either carry it forward via `release/compose-benchmarks.py` from an explicit accepted baseline (with manifest + waiver record) or record the gap/reason/owner/planned follow-up in the release PR/notes before treating the release prep as complete. Missing `status.txt` / non-zero exit remains a failed/incomplete/partial run unless replaced by a valid `PASS_COMPOSED` composition.

**Batch-file line endings (CRLF):** `.gitattributes` is the source of truth — `*.cmd` and `*.bat` are forced to `eol=crlf` because `cmd.exe` does not reliably parse LF-only batch files. Do not remove or override that rule. When editing batch files, keep them CRLF and keep any `echo`/`if` text inside parenthesised blocks free of unescaped `)` (escape as `^)`), or the block terminates early. If the smoke check above fails unexpectedly, verify line endings first (`git ls-files --eol -- release/run-benchmarks.cmd`).

The core harness JSON file should be committed as canonical evidence under
`release/vX.Y.Z/nivara-perf.json` (see "Benchmark artefact policy"
below); a `%TEMP%` copy may also be kept as staging during active prep and
cleaned up manually afterwards. The script may `cd` into sample
directories, but it must end back at the repository root.

**Regenerating benchmark tables safely (hidden-tag technique):** wrap each
results table in the README with HTML comments `<!--hidden-start-->` ... `<!--hidden-end-->`,
then regenerate only the rows between those markers from the captured
JSON/console output using the canonical Python script. Keep a `.bak` copy, review the
diff, update the recording/machine line by hand, then remove the markers before committing.

Canonical regenerator: `release/regen_perf_table.py` (see `release/README.md` for the
workflow). It supports the 6-column core-perf schema
(`Scenario | Prev | Current | Δ% | B/op | gen0/op`) and JSON
`results[].{name,opsPerSec,bytesPerOp,gen0PerOp}`. Tables with different schemas need a
schema-specific regenerator; do not copy the canonical script into sample folders.

Example:

```powershell
python release/wrap-table.py --readme tests/Nivara.PerformanceTests/README.md --header "Scenario | Prev"
python release/regen_perf_table.py --json release/vX.Y.Z/nivara-perf.json --readme tests/Nivara.PerformanceTests/README.md
```

To compare two committed perf JSON reports (release-to-release planning summary, not the `--compare` gate), use:

```powershell
python release/perf_diff.py --baseline release/vA/nivara-perf.json --current release/vB/nivara-perf.json
```

Use `--format json` for machine-readable output. The diff report includes top Δops% regressions/improvements, B/op and gen0/op spikes, missing/new rows, and machine/runtime comparability warnings. Do not claim numeric ops/s regressions/improvements across different machines/runtimes.

### Benchmark artefact policy (issue #988)

Permanent evidence lives under `release/<version>/`, one folder per release version:

- `release/vX.Y.Z/nivara-perf.json` — **required** core perf harness output from `tests/Nivara.PerformanceTests` (`dotnet run -c Release --project tests/Nivara.PerformanceTests -- --json ... --runs 3`). Commit it for every release.
- `release/vX.Y.Z/<sample>.txt` (and optional `.csv`) — per-benchmark console captures.
- `release/vX.Y.Z/run-summary.txt` — per-run leg outcomes/exit codes/artefact checks (written on every runner invocation), or a composed summary when produced by `release/compose-benchmarks.py`.
- `release/vX.Y.Z/benchmark-manifest.json` — required when the folder is composed; records per-leg FRESH/CARRIED/WAIVED provenance and source metadata.
- `release/vX.Y.Z/status.txt` — success marker (`PASS` for a full runner success, or `PASS_COMPOSED` for a valid composed evidence set). Missing marker or non-zero runner exit means failed/incomplete.

Rules:
- Never overwrite or repurpose a prior versioned release folder (`release/vX.Y.Z/`); history stays addressable by path.
- `release/vCurrent/` is the mutable in-repo staging area. Overwriting/updating captures there during active work is allowed. It is **not** canonical release evidence.
- Promote staging captures to `release/vX.Y.Z/` before release (copy/promote files, or run `cmd /c release\run-benchmarks.cmd X.Y.Z`). Commit the versioned folder as the canonical, permanent artefact.
- `%TEMP%` files are also acceptable staging during active prep; they may remain in place while the release is in progress and are cleaned up manually afterwards.
- PR attachments are optional review snapshots and may expire; cite the committed
  `release/vX.Y.Z/` path as authoritative.
- Silk GPU parity/release claims: use the canonical per-claim metadata template in `docs/SILK-PARITY-EVIDENCE.md` (“Release-claim evidence bundle template (canonical)”, #1590). #1571 owns the broader Silk release checklist/support statement; reference the template, do not duplicate fields. For human-run/GPU-gated Silk inference parity bundles, use the canonical capture scripts (`release/bert-inference.cmd`, `release/modernbert-inference.cmd`, `release/laya-inference.cmd`; `--help` for usage). Scripts write deterministic `.trx`/`.log` outputs and do not modify the curated `<bundle>.md` manifest; record ignored/failed prerequisites honestly.
- File names are stable within the versioned `release/vX.Y.Z/` folder; the folder provides version context. Keep names unambiguous when copied outside the folder by copying the parent folder or preserving the version in the destination name.
- Machine/recording line format stays as specified in Step 4.
- Partial-capture recovery must follow the canonical runner recovery procedure above; record any remaining gaps in the release PR/notes.

### Step 6 — Commit, PR, merge

Commit the release prep (docs + version bump) on a branch, open a PR, and merge to
`main`:

```powershell
git checkout -b release/<version>
# ... edits from steps 1-5 ...
git add .
git commit -m "chore: prepare vX.Y.Z release (version bump, release notes, changelog)"
git push -u origin release/<version>
gh pr create --repo khurram-uworx/Nivara --base main \
  --title "chore: prepare vX.Y.Z release" --body-file pr-body.md
```

**Always create/link the GitHub issue** to track docs refresh for the release (created in Step 2 from `release/TASK-TEMPLATE-DOCS.md`; use `gh issue create --repo khurram-uworx/Nivara` if not already created). Title it clearly, e.g. `[release vX.Y.Z] Docs refresh (Step 2/Step 6)`, listing the required review set and named owners in the issue body; link it from the PR.

Write the release retrospective/review as `release/vX.Y.Z/RELEASE-REVIEW.md` (not under `docs/`) so it does not churn `DocsCoveragePins` / doc-coverage tests. Commit that file with the release prep when applicable.

The PR description must include:
- A checklist confirming which benchmarks were actually run (with paths to saved JSON
  output where applicable).
- A changelog review note confirming `CHANGELOG.md` was checked against `git log <previous-tag>..HEAD`
  (name the actual previous tag/range), including whether any missed/stale/superseded user-visible
  entries were found and updated.
- Links to the tracking issues created for **benchmark README table refresh** (Step 5, from `release/TASK-TEMPLATE-BENCHMARKS.md`) and **docs refresh** (Step 2/Step 6, from `release/TASK-TEMPLATE-DOCS.md`), with status noted.
- Paths to the committed benchmark evidence under `release/<version>/` (canonical,
  permanent) and, optionally, the PR attachments used for review.
- Any benchmarks that could not be run and the reason (missing deps, etc.).
- The CD test results (all required CI tests passing; include the CI-reported test count).
- A doc-refresh confirmation listing each of README.md, GETTING-STARTED.md,
  ARCHITECTURE.md, docs/AUTODIFF.md, EXAMPLES.md, samples/README.md, AGENTS.md,
  RELEASING.md and the docs/adr/ records as reviewed or explicitly out of scope,
  with named owner per file.

The PR must show a green CI check before merging. Do not merge with `--admin`
until CI passes, and do not merge a docs-only PR without confirming `dotnet build
Nivara.slnx` and the targeted test suite are green locally.

### Step 7 — Verify the build before tagging

The CD workflow builds and runs the full test suite, so a broken build or failing tests
will fail the release. Locally, run `dotnet build Nivara.slnx` (and `dotnet test` when
practical) before pushing the tag.

When you want to preserve local test evidence for the release, write `.txt`/`.trx` outputs
under `release/vX.Y.Z/` instead of the gitignored `TestResults/` directory. The canonical
helper is `release\run-tests.cmd <version>` (filtered suite) or
`release\run-tests.cmd <version> --releasereadiness` (ReleaseReadiness only), which writes
`filtered-suite.txt/.trx` or `releasereadiness.txt/.trx` to `release/v<version>/`. Commit
these artefacts with the release prep only when they are useful as release evidence; otherwise
keep them local and summarize the outcome in the PR/review.

### Step 8 — Tag and push

Before tagging, re-check that `CHANGELOG.md` still reflects `git log <previous-tag>..HEAD` (the
range may have moved if commits landed after the review). If it moved, update the changelog and the
PR/checklist note before creating the tag.

Annotated tags are preferred:

```powershell
git tag -a vX.Y.Z -m "Nivara vX.Y.Z"
git push origin vX.Y.Z
```

Pushing a `v*` tag to `main` triggers the CD workflow, which builds, tests, packs,
verifies package contents, and publishes `Nivara` and `Nivara.Extensions` to NuGet using
OIDC trusted publishing (`NuGet/login@v1` → short-lived API key). Pushes use `--skip-duplicate`
so reruns and auto-pushed symbol packages do not fail the release publish.

### Step 9 — Confirm the publish

Watch the CD run under the repo's Actions tab. The workflow packs with the tag-derived
version (tag name minus the leading `v`) and pushes both the `.nupkg` and `.snupkg` for
each package.

### Step 10 — Create the GitHub Release

The tag does not create a GitHub Release. After Step 9 confirms the NuGet publish, create
one from the existing tag. Do not attach `.nupkg` files; NuGet is the package channel.

Title: `Nivara vX.Y.Z`. Notes: the `CHANGELOG.md` section for that version, then a link to
the full changelog. Not a draft and not a prerelease. Write the notes to a file and pass
`--notes-file` so PowerShell does not rewrite the body.

```powershell
gh release create vX.Y.Z --repo khurram-uworx/Nivara --title "Nivara vX.Y.Z" --notes-file release-notes.md
```

If the tag already exists, `gh release create` attaches the release to that tag. Do not
create a second tag. If Step 9 failed, do not publish the release as if NuGet succeeded.

### Step 11 — Post-release housekeeping (after NuGet publish)

After the tag is pushed and CI confirms the publish, open a small post-release PR on `main`.

#### 11a — Reset the working tree to the next dev line

Reset the version so local packs do not report the just-released version:

```powershell
# On main, after the release tag:
# edit Directory.Build.props
# <VersionPrefix>1.6.0-preview</VersionPrefix>   (or 2.0.0-preview, per the preview line in use)
git commit -m "chore: reset version to next dev line"
```

Document the chosen preview line in this file's release notes so the next release does
not have to rediscover it. The preview line in use after v1.5.9 is `1.6.0-preview`, the same line used after v1.5.8.

#### 11b — Bump package validation baseline and clean suppressions

Once version `X.Y.Z` is published on NuGet, bump `<PackageValidationBaselineVersion>` in both
`src/Nivara/Nivara.csproj` and `src/Nivara.Extensions/Nivara.Extensions.csproj` to `X.Y.Z`.
This must happen **after** the package is available on NuGet, because package validation
downloads the baseline package.

Promote the Public API files for both packages: move the contents of
`PublicAPI.Unshipped.txt` into `PublicAPI.Shipped.txt` (keep a single `#nullable enable` header)
and reset `PublicAPI.Unshipped.txt` to just `#nullable enable`. The unshipped surface is now the
shipped `X.Y.Z` surface.

Then regenerate and clean `CompatibilitySuppressions.xml` for each package:

```powershell
dotnet pack src/Nivara/Nivara.csproj -c Release -o artifacts/packages -p:PackageVersion=<next-dev-version> -p:ApiCompatGenerateSuppressionFile=true
dotnet pack src/Nivara.Extensions/Nivara.Extensions.csproj -c Release -o artifacts/packages -p:PackageVersion=<next-dev-version> -p:ApiCompatGenerateSuppressionFile=true
```

**Why:** `CompatibilitySuppressions.xml` entries with `IsBaselineSuppression=true` suppress
intentional API differences between the current build and the *old* baseline. After the
baseline is bumped to a release that already contains those intentional breaks, those entries
become stale. Regenerating against the new baseline keeps only suppressions that are still
required.

Keep only suppressions that are deliberate and documented (e.g. an intentional API removal/move
with a PR/issue reference). Do not carry stale suppressions forward silently. An empty
`<Suppressions ... />` file is fine when there are no active suppressions.

## Manual publish (fallback)

The workflow also accepts a `workflow_dispatch` with a `version` input if a tag-based run
is not possible. Select **Actions → CD → Run workflow**, enter the version, and run. All
other steps (build, test, pack, push) are identical.

## Conventions

- Release commits follow the pattern `chore: prepare vX.Y.Z release (version bump, release
  notes, changelog)` (see the v1.1.0 release commit for the reference shape).
- The NuGet `PackageReleaseNotes` should be a self-contained one-paragraph summary — it is
  rendered on nuget.org and is independent of `CHANGELOG.md`.
- Publish only from `main`; tags pushed from feature branches will trigger the workflow but
  should be avoided so NuGet history matches released source.
- Benchmark output should be committed alongside the release prep under the
  `release/<version>/` folder (canonical, permanent artefact path) so reviewers can
  verify measurements were actually taken, not carried forward from a different
  machine or codebase version. PR attachments are an optional review snapshot.
- Release retrospectives/reviews are written to `release/vX.Y.Z/RELEASE-REVIEW.md` (not under `docs/`) to avoid doc coverage pin churn.
