# Plan: Issue #1588 — Silk inference parity evidence for TBD encoder/head rows (BERT-family, ModernBERT, Laya)

## Problem
GitHub issue #1588 (https://github.com/khurram-uworx/Nivara/issues/1588) asks to:
- Enumerate CPU↔Silk parity tests/gates per row (test project/file/class, test names/patterns, NUnit category, CI policy, hardware/driver assumptions) for inference TBD rows: **BERT-family encoder (MiniLM/DistilBERT/DistilBERT+SST-2)**, **ModernBERT**, **Laya (decision head)**.
- Identify missing parity tests for claimed modes/precisions and file issues or add tests as appropriate.
- Define release-evidence capture (commands, artifacts, device metadata, publication target) before any `Supported (release claim)` upgrade.
- Update `docs/SILK-PARITY.md` and `docs/SILK-PARITY-EVIDENCE.md` row status/evidence.

Context from docs: `docs/SILK-PARITY-EVIDENCE.md` and `docs/SILK-PARITY.md` (seeded by #1569). Current release-claim status has no `Supported (release claim)` rows for these; they are TBD/best-effort in places. This work is documentation + evidence mapping (no product code changes expected unless a small doc/policy note is needed). Any test additions are out of scope unless clearly trivial; instead list concrete follow-up issues.

## Blast radius (G1)
- **Files to change (expected):**
  - `docs/SILK-PARITY-EVIDENCE.md` (primary: expand Inference matrix rows for BERT-family, ModernBERT, Laya with enumerated tests/gates, categories, CI policy, hardware assumptions, evidence capture template notes, gaps/follow-ups; also clarify `SilkLayaHeadKernelRegistrationTests` category/policy note consistency if needed).
  - `docs/SILK-PARITY.md` (tighten TBD wording for those three inference rows to point to evidence map + remaining gaps; do not promote to release claim).
- **Downstream/related (read-only reference):** `docs/SILK.md`, `docs/DISTELBERT.md`, `docs/MODERNBERT.md`, `docs/DECISION-MODELS.md`, `docs/plan/SILK-CPU-PARITY.md`, `tests/Nivara.Tests/Gpu/*` (source of truth for test names/categories — no code changes planned).
- **Pins/tests that may be affected:** `DocsCoveragePins` (citation counts/document counts) in `tests/Nivara.Tests/Docs/DocsCoverageTests.cs` can change if we add/remove citations or doc references in the edited markdown. Also the Docs namespace snippet/citation gates run under `Category=ReleaseReadiness`. We must check after edits.
- **Risk:** Low (docs-only). Main risk is accidental citation count drift or introducing doc formatting that breaks snippet/citation gates (none expected here).

## Grounding notes (from checkout)
- Used code-memory MCP (`sql_query`) to locate SilkBert/SilkModernBert/SilkLaya symbols and read key GPU test files:
  - BERT: `tests/Nivara.Tests/Gpu/SilkBertNarrowParityTests.cs` ([TestFixture],[Category("Gpu")]): `MiniLM_Bf16_MatchesF32`, `MiniLM_Fp16_MatchesF32`, `DistilBert_Bf16_MatchesF32`, `DistilBert_Fp16_MatchesF32` (synthetic tiny configs; Silk narrow vs Silk F32 in-runner comparisons for BF16/FP16; DistilBERT cases also assert logits if present). `SilkBertBf16ParityTests.cs` ([Category("Gpu")]): forward/grad parity for true BF16 DistilBERT trainer (Bert naming fixtures) — training-adjacent context. `SilkBertBf16SmokeTests.cs` ([Category("Gpu")]): true BF16 trainer smoke (loss decrease/export).
  - ModernBERT: `tests/Nivara.Tests/Gpu/SilkModernBertNarrowParityTests.cs` ([Category("Gpu")]): `Forward_Bf16_SilkMatchesF32ArgmaxAndBounded`, `Forward_Fp16_SilkMatchesF32ArgmaxAndBounded` (synthetic; Silk BF16/FP16 vs Silk F32 session, argmax + scaled bounded diff). `SilkModernBertHeadTrainerTests.cs` ([Category("Gpu")]): head trainer parity vs CPU GeluExact reference etc. (training/head parity, not encoder inference row core).
  - Laya: `tests/Nivara.Tests/Gpu/SilkLayaNarrowParityTests.cs` ([Category("Gpu")]): BF16/FP16/ActivationBF16 vs F32 session on synthetic encoder+head (argmax + bounded). `tests/Nivara.Tests/Gpu/SilkLayaNativeParityTests.cs` ([Category("Gpu")]): `Forward_F16Storage_SilkMatchesCpuNative()` requires `samples/data/laya/{model.safetensors,encoder/config.json,rl_agent_config.json}`; ignores if missing; compares CPU native (Half storage/F32 compute refs) vs `SilkLayaSession.Open(..., Half tensors...)`, argmax equal + scaled bound `maxScaled <= 1e-3`. `LayaDecisionEngineSilkSmokeTests.cs` referenced in evidence doc (to be classified). `SilkLayaHead*Trainer*Tests` are trainer/head training focused (some have CPU-vs-trainer forward checks) — note as supporting context. `SilkLayaHeadKernelRegistrationTests.cs` is device-free, **no `[Category]`** (CI-eligible by default filters) — guardrail, not numeric parity.
- CI policy (from `docs/SILK-PARITY-EVIDENCE.md`/AGENTS/tests README): default CI excludes `Performance,ReleaseReadiness,Gpu`; GPU tests run locally with `--filter "Category=Gpu"`, must skip/ignore cleanly if no OpenCL/device/checkpoint data. Release evidence must capture commands, commit SHA, date, OS, .NET SDK, GPU device, OpenCL driver/runtime, pass/fail/skips.

## Proposed changes (concrete)
1. **Update `docs/SILK-PARITY-EVIDENCE.md` — Inference matrix table rows** for:
   - BERT-family encoder (MiniLM/DistilBERT/DistilBERT+SST-2): expand test file/class/patterns to list the exact tests above, label Category Gpu, CI excluded, ignore-if-no-OpenCL, call out synthetic fixtures and “Silk-narrow vs Silk-F32” (not CPU-reference encoder parity in those classes) and no real-checkpoint MiniLM/DistilBERT/SST-2 inference parity gate recorded; note BF16 trainer parity/smoke files as training-adjacent context (clearly labeled). Add “Release evidence capture (minimum)” notes (example command, TRX/log, metadata). Keep follow-up #1588 and add any additional concrete follow-up notes as needed.
   - ModernBERT: list `SilkModernBertNarrowParityTests` methods and classify as Silk-narrow vs Silk-F32 synthetic (not CPU-reference). Separate `SilkModernBertHeadTrainerTests` as head training parity. Add release evidence capture notes.
   - Laya (decision head): list `SilkLayaNarrowParityTests` methods, `SilkLayaNativeParityTests.Forward_F16Storage_SilkMatchesCpuNative` (checkpoint-gated paths, bounds, ignore behavior), classify `SilkLayaHeadKernelRegistrationTests` as device-free guardrail (no Category, CI-eligible by filter) and note ambiguity/policy; mention `LayaDecisionEngineSilkSmokeTests` if present (classify) and trainer tests as supporting/training context where relevant. Add checkpointed evidence procedure notes.
2. **Update `docs/SILK-PARITY.md` — Inference table rows** for those three: change wording from bare “TBD” to “TBD (no release-claim evidence bundle; see docs/SILK-PARITY-EVIDENCE.md row details and gaps)”. Do **not** change status to Supported.
3. **(If needed) Adjust `DocsCoveragePins`** in `tests/Nivara.Tests/Docs/DocsCoverageTests.cs` only if edits change pinned counts (citations/docs in scope). Verify by running Docs tests.
4. **No product/source code changes** planned in `src/` or `tests/Nivara.Tests/Gpu/` except possibly none; if any tiny doc-only correction is required, keep it minimal and justified.

## Verification steps (ask human before running long tests)
- After doc edits: run whitespace format check: `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- Run Docs namespace tests (snippet/citation/ADR/index/pins as applicable): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` (confirm count expectations; update pins only if required)
- Optional sanity: grep/read the updated sections for consistency.

## Planned commits (logical units)
1. `docs: plan issue 1588 Silk parity evidence in TODO.md` (this file)
2. `docs: expand SILK-PARITY-EVIDENCE inference rows for BERT/ModernBERT/Laya (#1588)`
3. `docs: clarify SILK-PARITY TBD wording for inference rows (#1588)`
4. (only if needed) `test(docs): update DocsCoveragePins for SILK parity doc edits (#1588)`
5. After review gate passes: `docs: remove TODO.md — plan executed (#1588)` (G2)

## GitHub issues log
- [ ] (to be filled during execution if new follow-ups are discovered) — prefer creating issues via `gh issue create --repo khurram-uworx/Nivara` at discovery time and recording numbers here.

## Notes
- This plan intentionally does not add new GPU tests; the issue asks to “identify missing parity tests…” and “file issues or add tests as appropriate.” The concrete action here is to enumerate gaps clearly and propose follow-up issue topics (and the human can decide whether to file them now). 
- Any push/PR is only after human confirmation (iterative-work rule).