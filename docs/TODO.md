# Plan: #1834 Silk CLI mode-gated parity smoke + standardized release-evidence bundles (top paths)

## Problem

Issue #1834 (khurram-uworx/Nivara): Silk/CPU parity code paths exist for major Silk surfaces, but 1.6 parity is not evidence-complete. `docs/SILK-PARITY.md` / `docs/SILK-PARITY-EVIDENCE.md` record residual gaps for claimed top surfaces (SmolLM, Qwen2.5, BERT-family MiniLM/DistilBERT/SST-2, ModernBERT, Laya, EmbeddingGemma2):
- no consolidated device/driver release-evidence bundles for many claimed model surfaces;
- GPU-gated/real-checkpoint tests are ignored when OpenCL/checkpoints unavailable;
- no automated NivaraInference CLI end-to-end mode-gated parity smoke for key paths (manual checklists exist).

Need a repeatable end-to-end CLI mode-gated Silk parity smoke/evidence workflow for top paths (CPU vs Silk where claimed), with standardized artifact metadata.

## Scope (this PR / priority)

Priority per issue:
1. SmolLM/Qwen (generate/tools/benchmark/profile/distill modes as claimed) — NivaraInference.
2. BERT-family + ModernBERT + Laya.
3. EmbeddingGemma2.

In-scope:
- Automated GPU-gated CLI end-to-end smoke test(s) for NivaraInference top paths (spawns actual CLI, mode-gated, asserts exit/signal). Category=Gpu, skips cleanly when OpenCL/checkpoint missing.
- Human-run capture script (`release/silk-cli-parity-smoke.cmd`) that runs the smoke test filter and writes deterministic TRX/log artifacts to `release/vCurrent/` (or specified version dir) with metadata (machine/date/command/commit context in log; device/driver/runtime captured by test output).
- Standardized metadata: test emits structured JSON metadata record per case (model/mode/device/precision/flags/command/exit/signal/checkpoint class synthetic|real|missing/result/skip-reason/device/driver/runtime) and writes `silk-cli-parity-smoke.json` to the test results/output directory when `NIVARA_SILK_SMOKE_OUT` is set (used by capture script to place in `release/vCurrent/`).
- Update `docs/SILK-PARITY.md` and `docs/SILK-PARITY-EVIDENCE.md` (same PR) for touched surfaces: test/gate location, artifact paths, synthetic vs real-checkpoint/end-to-end smoke distinction, residual gaps.
- Update `release/README.md` to document the new harness.

Out-of-scope / explicit limits:
- No release certification claim. Device-specific evidence only.
- Real-checkpoint runs require local checkpoints/OpenCL; automated test skips when missing (expected). Human-run script captures evidence when run on capable machine.
- No benchmark polling/automated perf runs. Smoke checks correctness/exit/signals, not perf claims.
- No changes to model behavior.

## Grounding / constraints (G1)

- Code-memory navigation used: `SupportMatrix` (`samples/NivaraInference/SupportMatrix.cs`) is canonical CPU/Silk/precision/native contract (`ValidatePrecisionSelection`, `ConsumesNarrow`, `ComputeEntries`); `Program.SupportedModes`/`SilkModes` (`samples/NivaraInference/Program.cs`) define mode gates. CLI tests must align with these, not duplicate rules.
- Existing CLI test pattern: `tests/Nivara.Tests/Inference/InferenceCliArgumentTests.cs` spawns `dotnet NivaraInference.dll` in an empty temp working dir (no checkpoints) and asserts exit+stderr. Reuse this pattern for end-to-end smoke.
- Existing real-checkpoint GPU tests pattern: `SilkBertRealCheckpointParityTests` / `SilkModernBertRealCheckpointParityTests` (`[Category("Gpu")]`, `Assert.Ignore` when no OpenCL/checkpoint missing, repo-root relative checkpoint paths). Follow same gating.
- Synthetic-weights support (Program.cs): `--synthetic-weights` valid for `qwen/smollm/laya` with default single-shot, `benchmark`, or `profile` (and `train` allowed by mode guard path for laya? verify in code path) — not for qwen tools/distill, not for smollm generate/ab. This makes synthetic CLI smoke automatable for those modes without checkpoints.
- Silk modes (Program.SilkModes): smollm default/benchmark/generate/profile; qwen default/benchmark/tools/distill/profile; minilm/distilbert/distilbert_sst/modernbert/laya/embeddinggemma2/vision as listed.
- Release evidence pattern: `release/bert-inference.cmd` / `modernbert-inference.cmd` / `laya-inference.cmd` capture TRX+log to `release/vCurrent/`; docs name `release/vCurrent/*-inference.md/.trx/.log`. `release/vCurrent/` is mutable staging (AGENTS/RELEASING).
- AGENTS rules: GPU-gated tests must be `[Category("Gpu")]` and skipped cleanly when unavailable; do not run full test suite unprompted; run targeted tests; pre-PR verify formatting + docs gates when docs change; no commit/PR attribution.

## Proposed changes

1. **`tests/Nivara.Tests/Gpu/SilkCliParitySmokeTests.cs`** (new, `[TestFixture][Category("Gpu")]`)
   - Helpers: resolve NivaraInference DLL (same as InferenceCliArgumentTests), run process with timeout, capture stdout/stderr/exit, empty temp workdir by default; locate repo root/checkpoints; OpenCL probe via `SilkRuntime` and capture device metadata (`DeviceDescription`/name/driver/vendor).
   - Metadata model (small internal record) + JSON writer (`System.Text.Json`) to `NIVARA_SILK_SMOKE_OUT` dir when set; also `TestContext.Progress.WriteLine` summary.
   - Smoke cases (mode-gated, CLI end-to-end):
     - SmolLM (synthetic, no checkpoint): CPU/Silk representative claimed modes supported by synthetic flag (`default/benchmark/profile`; generate not synthetic-eligible by guard). Include `--silk` + default/benchmark/profile; include CPU baseline for same synthetic mode where cheap.
     - Qwen (synthetic): `--silk` benchmark/default/profile as synthetic-supported; tools/distill real-checkpoint only (skip/manifest as human-run).
     - Laya (synthetic): default/benchmark/train with `--synthetic-weights` as supported.
     - BERT-family / ModernBERT / EmbeddingGemma2: real-checkpoint CLI smoke when checkpoint present; else `Assert.Ignore` with explicit reason (still automated-gated evidence when run on capable machine). Modes: minilm/distilbert/distilbert_sst default (+silk/--silk compare? pick top claimed modes), modernbert default/benchmark compare? (train-head long - may be human-run only), embeddinggemma2 default/benchmark.
   - Assertions: exit code 0, no "Unhandled"/fatal, expected key signal present (model loaded / completed / benchmark summary) — smoke-level, not numeric parity oracle.

2. **`release/silk-cli-parity-smoke.cmd`** (new)
   - Mirrors `*-inference.cmd` style: version/Current arg, deterministic `release/vCurrent|vX.Y.Z` outputs, deletes owned outputs before rerun.
   - Runs `dotnet test ... --filter "FullyQualifiedName~SilkCliParitySmokeTests" ...` producing `silk-cli-parity-smoke.trx` and `silk-cli-parity-smoke.log`.
   - Sets `NIVARA_SILK_SMOKE_OUT=%OUT%` so test writes `silk-cli-parity-smoke.json` metadata.
   - Human-run only note (OpenCL GPU; checkpoints optional but needed for real-checkpoint cases).

3. **Docs updates (same PR)**
   - `docs/SILK-PARITY-EVIDENCE.md`: add smoke test/script locations + artifact names (`release/vCurrent/silk-cli-parity-smoke.{trx,log,json}` / versioned) and mode coverage table; mark synthetic vs real-checkpoint/end-to-end CLI smoke; tighten gap text for #1834.
   - `docs/SILK-PARITY.md`: update residual gap/follow-up references for touched surfaces to include #1834 smoke workflow (without changing status to release claim).
   - `release/README.md`: document new capture script.

4. **DocsCoveragePins / gates**
   - No new top-level `docs/*.md` file added (only editing existing docs) => document count unchanged.
   - Citation count may change if we add file:line-ish? No, use symbol-anchored citations only when needed; avoid adding citation-form lines unless necessary. Prefer plain paths.
   - Run docs namespace tests; fix any pin/gate issue in same PR.

## Verification

- Ask before running `dotnet test` / long-running commands (user already gave go-ahead for testing in this task; still be explicit before full/long runs).
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- Targeted: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~InferenceCliArgumentTests|FullyQualifiedName~SilkCliParitySmokeTests"` (GPU test will skip on no-OpenCL machine; argument tests run) — confirm skip behavior is clean.
- Docs gate (since docs change): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`
- Build: `dotnet build Nivara.slnx -c Release` (needed for sample DLL used by smoke).

## Planned commits

1. `docs: plan #1834 silk cli parity smoke workflow`
2. `test: add GPU-gated NivaraInference CLI parity smoke harness`
3. `build: add silk cli parity smoke evidence capture script`
4. `docs: record #1834 smoke workflow and evidence artifacts`
5. (if needed) fixes from review/gates
6. `docs: remove TODO.md — plan executed` (only after G2 clear)

## Blast radius

- New test file only in `tests/Nivara.Tests/Gpu/` (Gpu-category, excluded from CI/CD). No production code changes.
- New `release/silk-cli-parity-smoke.cmd` script.
- Doc edits: `docs/SILK-PARITY.md`, `docs/SILK-PARITY-EVIDENCE.md`, `release/README.md`.
- No public API changes, no package/version changes.

## GitHub issues log

- [ ] (none yet) — create immediately if deferred work/concern found during execution.
