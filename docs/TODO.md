# Docs: fix stale EmbeddingGemma/VDM claims and retire VDM plan

## Problem

- `docs/DECISION-MODELS.md` contains a stale EmbeddingGemma "Follow-up" paragraph (#1696-era snapshot): it says real-device parity/perf evidence and "small device kernels" are follow-ups, and it says mean-pool/small glue remain on CPU. #1703 closed and `release/vCurrent/embeddinggemma2-inference.md` records real-checkpoint CPU↔Silk parity/perf on one device. Mean-pool, PLE slice/norm, per-head RMSNorm, multiply, and scale moved to device; only embedding lookup, RoPE table build, and final L2 remain on CPU.
- The same stale CPU-glue / "evidence is follow-up" wording is repeated in `docs/SILK.md`, `docs/SILK-PARITY.md`, `samples/NivaraVdm/README.md`, `samples/NivaraInference/README.md`, and the `SilkEmbeddingGemma2TextRunner` XML comment.
- The HF claim is overstated: no repo gate compares Nivara to HF raw `EmbeddingGemma2Model` forward; the Python compare/benchmark scripts mean-pool `last_hidden_state` and L2-normalize outside `forward`. The local smoke is not a parity gate.
- `samples/NivaraInference/README.md` mixes a 2026-06-12 short/unpadded local note (Torch ~46 ms, Nivara CPU ~6291 ms) with the newer padded-512 artifact protocol; it must be labeled/reconciled, not presented as the same measurement.
- `docs/DECISION-MODELS.md` VDM section is stale vs the sample: it claims auto-detect + hash fallback, shows a command missing required `--embedder`, and names the head as `Module<float>`; actual sample requires explicit `--embedder` and uses `VdmLinearChoiceHead`.
- `docs/plan/VDM.md` is a completed/stale plan. The sample shipped (#1696/#1703 context) and the plan is not referenced by other docs. Two narrowings not already recorded in reader docs must be salvaged into `samples/NivaraVdm/README.md` before deletion (endpoint serves `choice` only; no endpoint-mapping test).

Out of scope (do not fix in this doc pass): `OutcomeRecord` `[VectorStoreVector(dimensions: 384)]` vs 768-dim EmbeddingGemma-2 (code gap), adding endpoint-mapping test, changing EmbeddingGemma math/kernels, rewriting historical `docs/plan/VDM.md` as if never written.

## Grounding (G1)

- Code evidence (read): `src/Nivara.Extensions/Silk/SilkEmbeddingGemma2Session.cs` (real `SilkRuntime`, no CPU fallback), `src/Nivara.Extensions/Silk/SilkEmbeddingGemma2TextRunner.cs` (device GEMM/RMSNorm/RoPE/GQA/GELU-tanh + device PLE extract/norm, per-head RMSNorm path, mul/scale, masked mean-pool; CPU embedding lookup/scale, RoPE cos/sin table build, final L2 norm; `attnScale = 1f` "check" comment), `src/Nivara.Extensions/Silk/SilkLauncher.cs` / `SilkKernels.cs` (MaskedMeanPool/ExtractPleLayer/GeluTanh/mul/scale kernels present), `src/Nivara.Extensions/AI/EmbeddingGemma2CpuTextEncoder.cs` (CPU reference oracle), `samples/Nivara.Samples/EmbeddingGemma2Embedder.cs` + `samples/NivaraVdm/Program.cs` (MEAI generator, Silk by default, explicit `--embedder`, no hash fallback, batch-one embed loop).
- Tests/evidence (read): `tests/Nivara.Tests/Gpu/SilkEmbeddingGemma2ParityTests.cs` (synthetic CPU↔Silk), `tests/Nivara.Tests/Gpu/SilkEmbeddingGemma2RealCheckpointParityTests.cs` (real-checkpoint, GPU-gated, ignores when missing; asserts dim=768, finite, norm ~1, scaled residual <=1e-3, cosine >=0.999; prints SHA256/revision/cosine matrices), `release/vCurrent/embeddinggemma2-inference.md` (#1703, Intel Iris Xe, CPU 3947.9 ms/sent, Silk 1095.2 ms/sent, Torch 1559.2 ms/sent padded-512; cosine matrix identical). #1696 and #1703 closed.
- HF grounding (official): Hugging Face `EmbeddingGemma2` model docs state `EmbeddingGemma2Model` returns projected token representations and examples do mask-aware mean pooling + float32 L2 normalization outside the model. `embeddinggemma2_benchmark.py`/`compare.py` use `AutoModel` + mean-pool + L2 (post-process), not raw end-to-end forward parity. Attention scaling `1.0` in current transformers reference matches local constant (comment is stale). No microsoft-learn MCP grounding needed (no new .NET API usage; doc wording change only).
- Blast radius: doc-only + one XML comment. Files: `docs/DECISION-MODELS.md`, `docs/SILK.md`, `docs/SILK-PARITY.md`, `samples/NivaraVdm/README.md`, `samples/NivaraInference/README.md`, `src/Nivara.Extensions/Silk/SilkEmbeddingGemma2TextRunner.cs` (comment only), delete `docs/plan/VDM.md`. No runtime behavior changes. No public API changes. No new dependencies.

Decision/red flag: none requiring human input. The HF "matches raw forward" claim is not supported by a gate/artifact; plan downgrades it to an ungated local smoke with explicit limits. Perf numbers are reconciled by labeling protocol (padded-512 artifact vs old short/unpadded local note).

## Proposed changes

1. **`docs/DECISION-MODELS.md`**
   - Replace EmbeddingGemma paragraph with shipped-state wording: MEAI `IEmbeddingGenerator<string,Embedding<float>>` for NivaraVdm (`EmbeddingGemma2Embedder`, Silk by default) behind `SilkEmbeddingGemma2Session` (#1696 closed); hybrid OpenCL path (GEMM, RMSNorm, RoPE, bidirectional GQA, GELU-tanh, per-head RMSNorm, PLE slice/norm, multiply/scale, masked mean-pool on device; embedding lookup, RoPE tables, final L2 on CPU); CPU encoder remains parity oracle, session does not fall back; real-checkpoint CPU↔Silk parity/perf recorded in `release/vCurrent/embeddinggemma2-inference.md` (#1703 closed, one device, cosine 1.000000 on 4 SearchDocument sentences); local Torch cosine-matrix smoke exists but is not an HF raw-forward gate; open gaps = promote artifact to versioned release folder, add CLI parity smoke, fuse remaining CPU glue.
   - Fix VDM section: required `--embedder`, no hash fallback, command includes `--embedder ...`, head named `VdmLinearChoiceHead` (not `Module<float>`), note EmbeddingGemma/MiniLM real paths.
2. **`docs/SILK.md`** — update entrypoint table row and EmbeddingGemma runner row to current CPU glue (embedding lookup/RoPE tables/final L2 only); note mean-pool moved on device; keep evidence/gap wording aligned with #1703 artifact.
3. **`docs/SILK-PARITY.md`** — update EmbeddingGemma matrix row and known-gap bullet: evidence exists (artifact + real-checkpoint gate), remove "evidence follow-up" phrasing; remaining gaps = versioned artifact promotion, CPU-glue fusion/perf, no CLI end-to-end smoke.
4. **`samples/NivaraVdm/README.md`** — fix stale CPU-glue/follow-up wording (mean-pool on device now); add two limitation lines salvaged from VDM plan: endpoint serves `choice` only (noul/score/nearest-outcome evidence not in response); no endpoint-mapping test. Keep existing explicit-embedder / fail-loudly / hybrid-path notes.
5. **`samples/NivaraInference/README.md`** — replace overstated "matches HF raw EmbeddingGemma2Model forward..." with "local Torch cosine-matrix smoke (AutoModel mean-pool + L2 post-process); not an HF raw-forward gate"; fix CPU-glue list; label the 2026-06-12 short/unpadded local note as that protocol and point to `release/vCurrent/embeddinggemma2-inference.md` for the padded-512 artifact numbers.
6. **`src/Nivara.Extensions/Silk/SilkEmbeddingGemma2TextRunner.cs`** — XML comment: reflect current device/CPU split (mean-pool on device, final L2 CPU). Remove stale `attnScale` "check" comment (keep `scale = 1f`).
7. **Delete `docs/plan/VDM.md`** after salvage.

## Verification

- `git diff --check` / review diff.
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` (before commit/push).
- Targeted doc gate: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` (covers DocsCoveragePins, citation/reference/snippet gates; `docs/plan/` is scan-excluded so VDM.md deletion should not move pins).
- Confirm `DocsCoveragePins` unchanged unless actual widened-scope markdown reference count changes; if it changes, update pin with arithmetic comment.
- No runtime code changes (comment-only in runner) so no product tests required beyond format/doc gate; build not required for doc-only change but can be run if desired.

## Planned commits

1. `docs: plan EmbeddingGemma/VDM doc cleanup in TODO.md`
2. `docs: correct EmbeddingGemma evidence and VDM sample claims` (doc fixes + runner comment + salvage limitations)
3. `docs: retire completed VDM plan` (delete `docs/plan/VDM.md`; adjust pins only if needed)
4. `docs: remove TODO.md — plan executed` (after G2 review clears)

## GitHub issues log

- [ ] None. The 384-vs-768 `OutcomeRecord` vector attribute mismatch for EmbeddingGemma-2 MEVD storage is a pre-existing/sample code gap outside this doc pass; record as follow-up issue only if confirmed worth tracking during execution.

## Reminder

As each task executes, if you find deferred work or a concern outside this plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record its number in the log — don't rely on memory or wait until the end of the plan.
