# Plan: Generate NivaraInference precision/mode/device support matrix (issue #1653)

## Problem
The NivaraInference README currently describes precision/mode/device support in prose and scattered notes. Issue #1653 asks for a single authoritative support matrix in `samples/NivaraInference/README.md` (model × mode × device CPU/Silk × precision `f32|bf16|fp16|native` => `OK`/`reject (reason)`), plus special-case notes, kept consistent with `Program.cs` guards/dispatch and `tests/Nivara.Tests/Inference/InferenceCliArgumentTests.cs`.

Hand-maintaining this matrix is error-prone. Proposal: generate the matrix deterministically from code and embed it between markers in the README, updated by a script/command.

## Proposed approach (implemented in this branch)
1. **Centralize support logic** in `samples/NivaraInference` (new `SupportMatrix.cs`):
   - Explicit model ordering and per-model modes aligned with `SupportedModes`/`SilkModes`.
   - Deterministic computation of support per `(model, mode, device: CPU|Silk, precision: f32|bf16|fp16|native) => Supported|Rejected(reason)`.
   - Encode rules from `Program.cs`: `native` only for smollm/qwen/laya (and smollm `ab` rejects native); Qwen fp16 always rejected; Qwen CPU bf16 only benchmark/distill/profile contexts as per current rules (Silk override allows bf16 for Qwen modes per current behavior); SmolLM CPU fp16 rejected for non-`ab` generation paths, `ab` allows fp16, native rejected for `ab`; Silk fp16 allowlist excludes smollm/qwen; vision Silk bf16/fp16 allowed except `compare_diag`; ModernBERT CPU narrow compare rejected, Silk compare allows narrow; Laya compare allows narrow on CPU/Silk per current rules, `train` rejects narrow on both; `compare_diag` F32-only; compare mode exposure as in `SupportedModes`/`SilkModes`.
2. **Add generator command** to NivaraInference:
   - `dotnet run --project samples/NivaraInference -c Release -- matrix --markdown` prints deterministic Markdown to stdout (no timestamps).
3. **README embedding via markers** in `samples/NivaraInference/README.md`:
   - Wrap the generated matrix section with:
     - `<!-- nivara-inference-matrix:begin -->`
     - `<!-- nivara-inference-matrix:end -->`
   - The generated output includes: intro/conventions, special cases, and per-model tables (as designed). Keep the section placement after “### Argument validation” and before “### Python (PyTorch reference)”.
4. **Updater script** (repo root): e.g. `scripts/UpdateNivaraInferenceMatrix.ps1` (or `.cmd`) that runs the generator and replaces the marker region in the README. Fail if markers missing.
5. **Migrate and verify**:
   - Replace the current hand-written matrix/prose in that area with marker-wrapped generated output.
   - Ensure behavior matches `InferenceCliArgumentTests.cs` expectations.
6. **DocsCoveragePins**: review after changes; if any pinned counts changed (doc file count/citations related to docs touched), update pins in the same commit(s) as appropriate per AGENTS.md.

## Blast radius (expected)
- `samples/NivaraInference/Program.cs` (add `matrix` subcommand routing; possibly refactor to use shared support logic)
- New: `samples/NivaraInference/SupportMatrix.cs` (or similar)
- `samples/NivaraInference/README.md` (marker block replacing/containing matrix section)
- New: `scripts/UpdateNivaraInferenceMatrix.ps1` (or chosen script name)
- Tests: `tests/Nivara.Tests/Inference/InferenceCliArgumentTests.cs` unchanged unless behavior changes (should not). Any doc-pin tests only if doc counts/citations change.
- `AGENTS.md` / `docs/*` only if we add guidance about regenerating the matrix (optional).

## Verification steps
- Build: `dotnet build Nivara.slnx -c Release` (or Debug as convenient) — verify sample + solution build.
- Run generator locally and confirm deterministic output.
- Run updater script and confirm README markers updated.
- Targeted tests: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~InferenceCliArgumentTests"` (ask before running if long; but this is targeted).
- Also consider running the docs snippet gate / docs tests if README changes affect them: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` (per AGENTS guidance when docs change). Ask before running.
- Manual sanity: compare generated matrix against key cases in `InferenceCliArgumentTests.cs`.

## Planned commits (iterative)
1. `docs: plan NivaraInference matrix generation in TODO.md`
2. `feat(samples): add deterministic support-matrix generator for NivaraInference`
3. `docs(samples): embed generated NivaraInference matrix in README via markers`
4. `chore(scripts): add updater for NivaraInference matrix README block` (if added)
5. Any fix commits discovered during review/testing

## GitHub issues log
- [ ] (none yet) — will create immediately if deferred work/concerns found during implementation.
