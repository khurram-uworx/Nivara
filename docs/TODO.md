# Plan: EmbeddingGemma2 CPU-glue decision + evidence/CLI gate story (#1736)

## Problem

#1736 tracks follow-ups after #1696/#1703 shipped the EmbeddingGemma-2-270m MEAI embedder and a real-checkpoint CPU↔Silk parity gate:

- Silk runner (`SilkEmbeddingGemma2TextRunner`) is a correctness-first hybrid: GEMM/RMSNorm/RoPE/GQA/GELU-tanh/per-head RMSNorm/PLE slice+norm/multiply+scale/masked mean-pool run on device; **embedding lookup + embed scale, RoPE cos/sin table build/cache, and final L2 normalization** remain CPU-side.
- Real-checkpoint evidence is staged only in `release/vCurrent/embeddinggemma2-inference.md` (device-specific, Intel Iris Xe).
- There is no CLI end-to-end parity smoke; dispatch-only CLI test exists.
- Docs still describe these as follow-ups.

## Grounding / constraints (G1 input)

- Code-memory symbol map (SQL over `SymbolRecord`): `SilkEmbeddingGemma2Session` (`src/Nivara.Extensions/Silk/SilkEmbeddingGemma2Session.cs`), `SilkEmbeddingGemma2TextRunner` (`src/Nivara.Extensions/Silk/SilkEmbeddingGemma2TextRunner.cs`, `ForwardPooledDevice`/`GetRope`/`DeviceWeights`), `EmbeddingGemma2CpuTextEncoder` (`src/Nivara.Extensions/AI/EmbeddingGemma2CpuTextEncoder.cs`), tests `SilkEmbeddingGemma2ParityTests` / `SilkEmbeddingGemma2RealCheckpointParityTests`, CLI `RunEmbeddingGemma2` (`samples/NivaraInference/Program.cs:4957`), dispatch test `InferenceCliArgumentTests.EmbeddingGemma2_AcceptedModes_ReachDispatch`.
- SilkLauncher has `Gather`/`Scale`/`Mul`/`RmsNorm`/`RotaryQk`/`ExtractPleLayer`/`MaskedMeanPool` but no L2-norm/reduce-sumsq or RoPE-table-build kernel (code-memory SQL on `SilkLauncher.cs` symbols).
- Embedding table size: `EmbeddingGemma2TextConfig` defaults `VocabSize=262144`, `HiddenSize=512` => token embedding table is ~512 MB f32 (`262144*512*4`); `DeviceWeights.EmbedTokens` is currently a CPU `float[]` used for per-token copy in `ForwardPooledDevice` (lines 73-82).
- Existing evidence artifact: `release/vCurrent/embeddinggemma2-inference.md` (pinned model/revision/hash, device/OS/SDK/commit, commands, raw outputs, limits). AGENTS: `release/vCurrent/` is mutable staging; versioned `release/vX.Y.Z/` is canonical on release cut.
- Benchmarks are human-run only (AGENTS). I must not run benchmark commands.

## Proposed changes

1. **CPU-glue decision + small practical fusion (runner)**
   - **Embedding lookup + embed scale:** keep CPU-side (documented intentional). Rationale: embedding table is ~512 MB (`VocabSize*HiddenSize*4`); uploading/holding a device copy is impractical on shared-memory iGPU targets and the per-call work copies only `seqLen*hidden` floats. Keep the fused CPU lookup+scale loop; no behavior change. (If a future device-buffer path is added, it needs an explicit memory-budget decision.)
   - **RoPE cos/sin build/cache:** move build to deterministic init-time precompute for `maxSeqLen` per distinct `(layer,headDim)` used by the model (all layers) instead of lazy first-forward build. Upload/cache device buffers during `DeviceWeights` construction; `GetRope` becomes a cache lookup (no CPU trig in forward path after init). This is the practical "move" (build moved off forward path). Keep CPU math for the one-time build (no device trig kernel exists / not worth it).
   - **Final L2 norm:** keep CPU-side (documented intentional). Rationale: only 768 output floats are downloaded; no reduce-sumsq kernel exists and the cost is negligible vs the model forward. Keep existing CPU L2 normalize.
   - Update runner/session XML docs to state the decision precisely (what remains CPU-side and why).

2. **Evidence / release artifact**
   - Keep `release/vCurrent/embeddinggemma2-inference.md` as the mutable staging artifact (already has required metadata). Do NOT invent a versioned `release/vX.Y.Z/` folder; promotion happens when the relevant release is cut (per AGENTS/issue wording "when cutting the relevant release"). 
   - Add/adjust a short "promotion" note in the artifact and docs so the gate story is explicit (vCurrent = staging; versioned folder on release cut with same metadata/commands).
   - Perf impact: cannot run the human-run benchmark protocol here (no model/GPU guarantee; AGENTS forbids agent-run benchmarks). Record the decision + rationale; request human-run before/after on same protocol if the RoPE precompute warrants re-measurement (expected neutral/tiny since RoPE was already cached after first call). Do not claim perf improvement.

3. **CLI end-to-end parity smoke / gate story**
   - Keep existing automated gates: `SilkEmbeddingGemma2ParityTests` (synthetic, GPU-gated), `SilkEmbeddingGemma2RealCheckpointParityTests` (real checkpoint, GPU+local-checkpoint gated, ignores cleanly), `InferenceCliArgumentTests.EmbeddingGemma2_AcceptedModes_ReachDispatch` (CLI dispatch surface).
   - Add an explicit CLI end-to-end smoke test that is **GPU + local-checkpoint gated** (skips/ignores when missing) and exercises the real CLI dispatch path in-process (`Program.Main`/entrypoint) for `embeddinggemma2` default and `embeddinggemma2 --silk`? Or, if in-process entrypoint is not cleanly invokable, document manual-only with exact commands and why (real 1.4GB checkpoint + OpenCL device required; automated numerics already covered by real-checkpoint parity test; CLI dispatch covered by argument test). 
   - Prefer the smallest honest gate: strengthen docs/test naming to make the gate story explicit. (Will confirm during implementation.)

4. **Docs updates (all listed)**
   - `docs/DECISION-MODELS.md` — replace "Still open..." with landed state: CPU-glue decision explicit (lookup+scale and L2 norm intentionally CPU-side with rationale; RoPE build moved to init/precompute, cached device buffers); evidence remains staged in vCurrent pending release cut; CLI gate story explicit.
   - `docs/SILK.md` — update EmbeddingGemma2 row/notes to match decision (no "remaining CPU glue" ambiguity).
   - `docs/SILK-PARITY.md` — update row 138/75 gaps to reflect landed decision/gate story.
   - `docs/SILK-PARITY-EVIDENCE.md` — update evidence/gap row (CLI smoke story explicit).
   - `samples/NivaraInference/README.md` — update EmbeddingGemma2 section.
   - `samples/NivaraVdm/README.md` — update Gemma notes.
   - `release/vCurrent/embeddinggemma2-inference.md` — add promotion note (staged; promote to versioned release folder at release cut) and CPU-glue decision note; keep existing measurements/metadata intact.

## Blast radius

- Code: `SilkEmbeddingGemma2TextRunner.cs` (RoPE precompute/init + doc comments) and possibly `SilkEmbeddingGemma2Session.cs` doc comment. No public API signature change expected.
- Tests: maybe small adjustment/addition in GPU parity tests or inference CLI tests (only if needed). Existing parity tests must remain green.
- Docs/release artifact: the 7 files named in issue.
- No storage/kernel/AutoDiff/query behavior changes.

## Verification

- `dotnet build Nivara.slnx -c Release` (after code change).
- Targeted tests (ask before running): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkEmbeddingGemma2ParityTests|FullyQualifiedName~EmbeddingGemma2_AcceptedModes_ReachDispatch|FullyQualifiedName~SilkEmbeddingGemma2RealCheckpointParityTests"` (real-checkpoint test will ignore without checkpoint/GPU; parity+dispatch should run/pass or ignore cleanly).
- Docs snippet gate / docs tests as needed: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`.
- Formatting: `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` before push.
- Benchmarks: NOT run by agent; human-run only if needed.

## Planned commits

1. `docs: plan EmbeddingGemma2 CPU-glue/evidence follow-up (#1736)`
2. `refactor(silk): precompute EmbeddingGemma2 RoPE tables at init` (only if code change is made)
3. `docs: record EmbeddingGemma2 CPU-glue decision and gate story (#1736)`
4. `docs: remove TODO.md — plan executed` (after G2 reviews clear)

(Commit list may adjust if G1/G2 reveals needed changes; keep one logical change per commit.)

## GitHub issues log

- [ ] #1736 — EmbeddingGemma2: promote CPU/Silk evidence and fuse remaining CPU glue (this plan)
