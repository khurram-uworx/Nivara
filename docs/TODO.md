# Plan: EmbeddingGemma2 hybrid CPU/Silk contract + evidence gaps (#1839)

## Problem

Issue #1839 (`khurram-uworx/Nivara#1839`, milestone 1.5.8): EmbeddingGemma2 is a real CPU+Silk surface, but the parity contract/evidence text has residual ambiguity.

Observed (grounded in code + docs):
- Inference matrix row already exists (`docs/SILK-PARITY.md` EmbeddingGemma2 row) and evidence-map rows exist (`docs/SILK-PARITY-EVIDENCE.md`), but the "Known residuals (tracked)" section still says the hybrid boundary "needs explicit permanent-contract vs temporary-gap decision (#1837)".
- Hybrid boundary is already described as intentional in code and docs (#1736): embedding lookup + embed scale + final L2 norm CPU-side; RoPE cos/sin CPU-built once at init and uploaded/cached on device; forward math otherwise on Silk/OpenCL kernels. Rationale (code): ~512 MB f32 vocab embedding table impractical for shared-memory iGPU residency; final norm is 768 downloaded floats and no device reduce-sumsq kernel exists.
- Automated CLI end-to-end smoke exists (`tests/Nivara.Tests/Gpu/SilkCliParitySmokeTests.cs`, #1834) but is checkpoint-gated exit/signal only (not numeric CPU↔Silk parity). Numeric CPU↔Silk parity is covered by GPU-gated tests (`SilkEmbeddingGemma2ParityTests`, `SilkEmbeddingGemma2RealCheckpointParityTests`).
- `release/vCurrent/embeddinggemma2-inference.md` is referenced by SILK-PARITY/SILK-PARITY-EVIDENCE but is missing from `release/vCurrent/` (cleanup removed it; newer convention uses `release/vCurrent/silk-parity-evidences/`). This is a stale evidence-artifact reference.

## Decision (G1 grounding; confirm in PR review)

**Classify the hybrid CPU/Silk boundary as a permanent documented contract** (not a temporary gap), scoped to the current EmbeddingGemma2 pooled-768 F32 surface.

Rationale (code-grounded):
- `SilkEmbeddingGemma2Session.cs` / `SilkEmbeddingGemma2TextRunner.cs` explicitly document the boundary as intentional: embedding table (~262k vocab, ~512 MB f32) is impractical to keep device-resident on shared-memory iGPU targets; final L2 norm is 768 downloaded floats and no device reduce-sumsq kernel exists; RoPE tables are CPU-built once at init for `maxSeqLen` and uploaded/cached (no CPU trig in forward path).
- The device path already covers the compute-heavy forward math (GEMM, RMSNorm, RoPE apply, bidirectional GQA, GELU-tanh, per-head RMSNorm, PLE slice/norm, multiply/scale, masked mean-pool, projection GEMM). Residual CPU work is boundary glue with stated cost/constraint reasons.
- No new follow-up issue required for "make embedding/norm device-resident" unless product target changes (discrete GPU / larger VRAM / add reduce-sumsq kernel). If that target changes, open a new issue then; not a hidden temporary gap now.

Grounding: code-memory MCP used to map symbols/relationships (`SilkEmbeddingGemma2Session`, `SilkEmbeddingGemma2TextRunner`, CLI/test surfaces). No new .NET/Tensor API usage; change is docs/evidence contract clarification only (microsoft-learn grounding not applicable beyond existing repo patterns).

## Proposed changes

1. **`docs/SILK-PARITY.md`**
   - Keep the existing first-class EmbeddingGemma2 inference-matrix row (already present) but tighten contract wording: explicitly label hybrid boundary as *permanent documented contract* with rationale/limits; keep status Supported (best-effort / documented limits).
   - Update CLI/sample inventory row to match (permanent contract wording, smoke is exit/signal not numeric parity).
   - Reconcile `## Known residuals (tracked)` EmbeddingGemma2 bullet: remove "needs explicit permanent-contract vs temporary-gap decision (#1837)"; keep real residuals (no consolidated device/driver release-evidence bundle; local-checkpoint GPU-gated tests/smokes ignored when OpenCL/checkpoint absent; automated CLI smoke is checkpoint-gated exit/signal only, not numeric CPU↔Silk parity; device-specific evidence not a blanket release claim). Point to staged evidence manifest.

2. **`docs/SILK-PARITY-EVIDENCE.md`**
   - Update EmbeddingGemma2 model row and NivaraInference `embeddinggemma2` row: permanent hybrid-contract wording; clarify smoke proves exit/signal/basic expected output (not numeric parity) while numeric parity is proven by GPU-gated parity tests; fix evidence artifact path to staged manifest under `release/vCurrent/silk-parity-evidences/`.
   - Update residual-gap summary row text for CLI/sample end-to-end parity evidence where it names EmbeddingGemma2 (keep accurate).

3. **`release/vCurrent/silk-parity-evidences/embeddinggemma2-inference.md`** (new staged manifest)
   - Reconstruct staged evidence manifest from facts already recorded in docs (model id/revision/SHA256, device/OS/.NET, 2026-12-07 local run, cosine/norm residual summary, perf numbers, Torch reference note). Mark as staging / not a release claim / no new capture in this PR.
   - Include explicit contract boundary, evidence commands/checklists, and required metadata/artifact names.

4. **DocsCoveragePins / gates**
   - No new top-level `docs/*.md` file (manifest is under `release/`, excluded from widened doc-ref/citation scan per AGENTS/DocReferenceExtractor note). Expect no DocsCoveragePins bump. Verify with docs tests.

## Blast radius

- Docs/manifests only: `docs/SILK-PARITY.md`, `docs/SILK-PARITY-EVIDENCE.md`, `release/vCurrent/silk-parity-evidences/embeddinggemma2-inference.md` (new), `docs/TODO.md` (temp).
- No production code changes. No test code changes expected unless a docs gate requires it.
- Risk: stale wording contradictions; mitigated by aligning all EmbeddingGemma2 mentions in both docs and checking references.

## Verification

- `git diff --stat` / review diff for scope.
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` (before commit/push).
- Targeted docs tests: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` (includes snippet gate, coverage pins, ADR/doc reference checks). Ask before running / run only when appropriate (user explicitly asked to test PR plan).
- Confirm no DocsCoveragePins change needed; if count changes, update with arithmetic comment.

## Planned commits

1. `docs: plan #1839 EmbeddingGemma2 hybrid-contract reconciliation`
2. `docs: formalize EmbeddingGemma2 Silk hybrid contract and evidence manifest` (main change)
3. `docs: remove TODO.md — plan executed` (after G2 review clears)

## GitHub issues log

- [ ] #1839 — EmbeddingGemma2 hybrid CPU/Silk contract and remaining evidence gaps (this work)
- Related closed: #1696, #1703, #1736. Referenced context: #1834, #1837.

## Reminder

As each task executes, if you find deferred work or a concern outside this plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record its number in the log — don't rely on memory or wait until the end of the plan.
