# #1569 — Silk parity test/gate completeness and CI/GPU/release-evidence plan

Branch: `khurram/1569`
Issue: https://github.com/khurram-uworx/Nivara/issues/1569
Depends on: #1556 (closed), #1568 (closed). Coordination hub: `docs/plan/SILK-CPU-PARITY.md`.

## Problem

Issue #1569 requires an explicit, auditable map from Silk parity matrix rows to tests, gates, and release evidence, plus a release-evidence plan and unambiguous CI/category guidance. Today:

- `docs/SILK-PARITY.md` has evidence/gate columns but no normalized test & evidence map. `rg "test.*evidence map|evidence map"` in docs returns no matches.
- Several inference rows are `TBD` for evidence/gates (BERT-family, ModernBERT, Laya, SmolLM, Qwen2.5, GPU text classifiers). Training/CLI rows cite some tests but not a full map with project/file/pattern/category/CI policy/hardware assumptions/release evidence.
- CI/category policy is documented generally (`tests/README.md`, `.github/workflows/ci.yml`) but not tied to Silk parity matrix rows or release-claim evidence capture.
- No consolidated Silk release-evidence capture plan (human-run benchmarks, artifact paths, device/driver metadata, publication targets).
- Some device-free tests live in `tests/Nivara.Tests/Gpu/` without `[Category("Gpu")]` (`SilkApiConsistencyTests`, `SilkKernelsCatalogTests`, `SilkLayaHeadKernelRegistrationTests`), creating category/folder ambiguity.

## Goal / acceptance criteria (from #1569)

- A "test & evidence map" exists (in the parity doc or a linked doc) covering all release-claim rows or explicitly noting gaps.
- Follow-up issues exist for every material missing test/evidence item that blocks a release claim.
- CI/category guidance is unambiguous for contributors/agents.

## Proposed changes

### 1) Add test & evidence map (linked doc, source-of-truth linked from SILK-PARITY)

Create `docs/SILK-PARITY-EVIDENCE.md` (new) and link it from `docs/SILK-PARITY.md` and `docs/plan/SILK-CPU-PARITY.md` refs section. Rationale: keeps `SILK-PARITY.md` readable while making the map a first-class contract document; SILK-PARITY remains the parity-status contract and links to evidence map.

Map contents:
- **Scope statement**: covers all SILK-PARITY inference/training matrix rows and CLI/sample inventory surfaces; "Supported (release claim)" rows require complete evidence; "targeted for release claim" / best-effort / TBD rows must explicitly list gaps. No row marked release claim without evidence pointers.
- **Column schema** (normalized): Matrix row/surface | Status | Test project | Test file/class | Test name/pattern | Category | CI/CD/Release Readiness policy | Hardware/driver assumptions | Evidence artifact / doc | Gaps / follow-up issue.
- **Inference matrix mapping**: one subsection/table covering rows 37-46 (BERT-family, ModernBERT, Laya, SmolLM, Qwen, TinyShakespeare, MobileNetV2, ResNet18, GPU text classifiers, causal LM LoRA decode/inference).
- **Training matrix mapping**: rows 52-57.
- **CLI/sample coverage mapping**: summarize by sample surface; point to existing SILK-PARITY inventory rows and enumerate tests/gates where present, gaps where absent.
- **Non-GPU/unit/contract gates**: include `tests/Nivara.Tests/Silk/SilkLoraAdapterLoaderTests.cs`, `tests/Nivara.Tests/Transformer/BatchedTransformerSilkWeightsTests.cs`, `tests/Nivara.Tests/Gpu/SilkApiConsistencyTests.cs` etc. with explicit category/policy.
- **Console/perf probes**: list `tests/Nivara.PerformanceTests` Silk/Qwen/Laya probes as human-run evidence probes (not CI gates), with artifact conventions.

### 2) CI/category guidance (unambiguous)

Add a "CI / category / execution guidance" section in `docs/SILK-PARITY-EVIDENCE.md` and a short cross-link note in `docs/SILK-PARITY.md` / `tests/README.md` only if needed (prefer not to duplicate; link instead). Guidance must state:
- Default CI filter: `Category!=Performance&Category!=ReleaseReadiness&Category!=Gpu` (ci.yml).
- CD: excludes Performance/Gpu; ReleaseReadiness runs in CD.
- Release Readiness workflow: only `Category=ReleaseReadiness`.
- GPU tests: `[Category("Gpu")]`, `Assert.Ignore`/skip when no OpenCL/device/data; never run in CI/CD; run locally on suitable hardware. Real-checkpoint smokes may be `[Explicit, Category("Gpu")]`.
- Performance NUnit tests: `[Category("Performance")]`, excluded from CI/CD; any test >2s or wall-clock/allocation assertion must be categorized.
- Console benchmarks/probes (`Nivara.PerformanceTests`, sample benchmarks): human-run unless explicitly approved; capture output to files/TRX/json as documented; never polled by agent.
- Folder/category consistency rule: tests under `tests/Nivara.Tests/Gpu/` should carry `[Category("Gpu")]` unless explicitly documented as device-free CI-safe exceptions (and then placed/labelled accordingly). Flag current exceptions.

### 3) Release evidence plan

Add "Silk release evidence plan" section in `docs/SILK-PARITY-EVIDENCE.md`:
- **What counts as release evidence**: NUnit GPU parity tests passing on stated hardware/driver; console perf probes/benchmarks captured as artifacts; docs updated with claims bounded by evidence.
- **Human-run rule**: follow AGENTS.md - benchmarks human-run unless explicitly approved; do not poll.
- **Artifact locations**: staging in `release/vCurrent/`; promote to `release/vX.Y.Z/` before release (immutable). Use `cmd /c release\run-benchmarks.cmd Current` for staging where applicable.
- **Required metadata**: date, commit SHA, branch/tag, OS, .NET SDK, GPU device name/driver/OpenCL version, command line, warmup/iters, output files, pass/fail summary.
- **Publication targets / cross-links**: `docs/ACCELERATION.md`, `docs/QWEN.md`, `docs/DISTELBERT.md`, `docs/SILK.md`, `docs/LORA.md` as applicable; SILK-PARITY row evidence links.
- **Minimum evidence per release-claim row**: at least one automated gate (NUnit/category documented) OR explicitly justified human-run evidence; device assumptions recorded.

### 4) Category/folder consistency fixes (small, if unambiguous)

Inspect `SilkApiConsistencyTests`, `SilkKernelsCatalogTests`, `SilkLayaHeadKernelRegistrationTests` - they appear device-free. If confirmed device-free and safe in default CI, either move them out of `Gpu/` to `tests/Nivara.Tests/Silk/` or add `[Category("Gpu")]` is wrong; better keep them CI-safe but move to a non-Gpu location (e.g. `tests/Nivara.Tests/Silk/` or keep and add comment) — **decision needed during G1/G2 if non-trivial**. Default plan: document as device-free CI-safe tests currently under Gpu folder and create follow-up issue if move/recategorization is noisy; avoid churn in this PR unless trivial. (Will confirm by reading tests before changing.)

### 5) Gap follow-up issues

Create GitHub issues for every material missing test/evidence item that blocks a release claim, per #1569 acceptance criteria. Candidate gaps (validate during execution):
- BERT-family encoder inference parity/evidence enumeration (row 37, TBD).
- ModernBERT inference parity/evidence enumeration (row 38).
- Laya inference parity/evidence enumeration (row 39).
- SmolLM inference parity/evidence enumeration (row 40).
- Qwen2.5 inference parity/evidence enumeration incl. tools/benchmark/profile/distill modes (row 41).
- GPU text classifiers parity boundary/tests/evidence (row 45, TBD; training-adjacent overlap #1568 note).
- Vision session/runner parity evidence enumeration beyond Torch fixtures (rows 43-44).
- CLI/sample mode-level parity gates for NivaraInference/NivaraFineTuning/NivaraChat (inventory rows citing #1569).
- Consolidated Silk release-evidence capture checklist/artifact recording for release claims (may be part of #1571 or separate).
- Device-free tests in Gpu folder category/folder cleanup (if not fixed here).

Do not create duplicates; check existing open issues first. Record created/existing issue numbers in log.

## Blast radius

- `docs/SILK-PARITY.md` - add link to evidence map; small cross-links/notes. No status-label semantic change.
- `docs/SILK-PARITY-EVIDENCE.md` - new doc (primary deliverable).
- `docs/plan/SILK-CPU-PARITY.md` - optional reference/link update only if helpful.
- `tests/README.md` - optional short cross-link only if needed; avoid duplication.
- `docs/ACCELERATION.md`, `docs/QWEN.md`, `docs/DISTELBERT.md` - optional cross-links only if clearly useful; avoid churn.
- No production code changes planned. Possible tiny test metadata move only if unambiguous (TBD).
- `docs/TODO.md` - removed before concluding per workflow.

Downstream: doc gates/DocsCoveragePins may be affected by new doc/citations. `AGENTS.md` says adding `docs/*.md` affects `DocsCoveragePins.ExpectedDocumentCount`; adding citations affects citation pins. I must verify and update pins in the same PR if counts move.

## Verification steps

- [ ] `git status` clean before commits; stage selectively.
- [ ] `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` after doc edits (ask before long commands as needed; format is quick).
- [ ] Doc gates when docs change (ask before running tests): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`.
- [ ] If citation/doc counts change, update `DocsCoveragePins` arithmetic/comments in same commit.
- [ ] Review branch as a whole + against TODO before deleting TODO (G2).
- [ ] Confirm no `git push` before explicit human confirmation; user gave explicit confirmation for final push/PR flow in request.

## Planned commits

1. `docs: plan #1569 Silk parity test and evidence map`
2. `docs: add Silk parity test and evidence map` (new `docs/SILK-PARITY-EVIDENCE.md`, links from SILK-PARITY / plan refs)
3. `docs: record #1569 gap follow-up issues` (update map/TODO issue log with created issue refs; any small doc fixes)
4. `docs: remove TODO.md — plan executed` (only after G2 clears)

(If a small category/folder fix is made, separate commit with test verification.)

## GitHub issues log

> Reminder: as each task executes, if you find deferred work or a concern, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record its number in the log — don't rely on memory or wait until the end of the plan, as compaction during execution can lose important items.

- [x] #1588 — Silk inference parity evidence for TBD encoder/head rows (BERT-family, ModernBERT, Laya) (created during #1569 execution)
- [x] #1589 — Silk inference parity evidence for TBD causal LM and vision rows (SmolLM, Qwen, MobileNetV2, ResNet18) (created during #1569 execution)
- [x] #1590 — Silk GPU text classifier parity boundary and evidence (created during #1569 execution)
- [x] #1591 — Silk CLI/sample parity gates, Gpu-folder policy cleanup, and release evidence template (created during #1569 execution; cross-links #1571 for release checklist)

## Grounding / G1 notes (to complete before implementation)

- Use microsoft-learn MCP only where relevant (not much .NET API uncertainty here; this is repo process/docs). 
- Use code-memory MCP/sql for test/symbol inventory (done initial inventory).
- Verify doc gate/citation rules in `AGENTS.md` and ADR-005 before adding fenced C# (avoid fenced C# in new doc unless needed).
- Confirm no existing "evidence map" doc exists.
- Identify any decision/red flag requiring human input before implementation.
