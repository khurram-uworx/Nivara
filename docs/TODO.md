# Plan: Resolve CS1591 in Nivara and Nivara.Extensions (#1164)

## Problem

Issue #1164 (closed, but CS1591 burn-down still pending) enabled `GenerateDocumentationFile` and ships XML docs in packages. CS1591 and other XML-doc warning codes were temporarily suppressed in `Directory.Build.props` with comment "burn down warnings under #1164". CS1591 remains suppressed globally, so new public API can miss XML docs without build signal.

User direction: resolve all CS1591 in `src/Nivara` and `src/Nivara.Extensions` once and for all, and open GitHub issues for the remaining non-CS1591 XML-doc warning codes.

## Status

- State: implementation complete, pending G2 review / tests / PR
- Branch: `khurram/1164`
- Tracking issues: #1531 (CS1570/CS1584/CS1658), #1532 (CS1573/CS1572/CS1734/CS1735/CS1580), #1533 (CS1574/CS0419/CS1571/CS1587)

## Baseline (2026-11-29, Release, `-p:TreatWarningsAsErrors=false -p:NoWarn="NU1701" --no-incremental`)

### Nivara (180 CS1591)

| Count | File |
|---:|---|
| 44 | `src/Nivara/AutoDiff/Nn/IOnnxExportContext.cs` |
| 32 | `src/Nivara/Query/IQueryInterfaces.cs` |
| 28 | `src/Nivara/AutoDiff/Nn/Linear.cs` |
| 20 | `src/Nivara/AutoDiff/Nn/TextClassifierModel.cs` |
| 16 | `src/Nivara/AutoDiff/Nn/Embedding.cs` |
| 12 | `src/Nivara/AutoDiff/Nn/LoRALinear.cs` |
| 8 | `src/Nivara/AutoDiff/Operations/ForwardGradOperations.cs` |
| 6 | `src/Nivara/NivaraRowReader.cs` |
| 4 | `src/Nivara/AutoDiff/Operations/ReverseGradOperations.cs` |
| 2 | `src/Nivara/AutoDiff/Nn/Dropout.cs` |
| 2 | `src/Nivara/AutoDiff/Nn/TransformerBlock.cs` |
| 2 | `src/Nivara/NivaraColumnReader.cs` |
| 2 | `src/Nivara/NivaraFrame.cs` |
| 2 | `src/Nivara/NivaraFrameExtensions.cs` |

### Nivara.Extensions (~1386 CS1591 in Extensions-only files; 1566 total including Nivara dependency)

Top files: `Silk/SilkSmolLMGpuRunner.cs` (144), `Silk/SilkQwenGpuRunner.cs` (140), `Silk/SilkLlamaLoRATrainer.cs` (136), `AI/BertModel.cs` (128), `AI/ModernBertModel.cs` (88), `Silk/SilkModernBertHeadWeights.cs` (62), `AI/GpuSeam.cs` (48), `Silk/LoraSftAdapterBundle.cs` (42), `Silk/SilkRuntime.cs` (38), `Silk/SilkModernBertGpuRunner.cs` (38), and 30+ more files.

### Other suppressed doc-warning codes (not in CS1591 scope, issues to be opened)

Nivara: CS1573 78, CS0419 50, CS1571 50, CS1574 28, CS1572 24, CS1580 4, CS1734 4, CS1735 4.  
Extensions: CS1573 128, CS0419 62, CS1574 54, CS1571 50, CS1570 32, CS1572 24, CS1734 8, CS1735 8, CS1580 4, CS1584 2, CS1658 2.  
`CS1587` is suppressed in props but not observed in probe.

## Proposed changes

1. **Document all missing public APIs (CS1591) in `src/Nivara`**.
   - Add concise, accurate XML docs (`summary`, `param`, `typeparam`, `returns`, `exception`, `remarks` as appropriate).
   - Do not change behavior, signatures, or visibility unless clearly justified and confirmed.
   - Follow AGENTS.md: public = supported surface; do not broaden visibility.

2. **Document all missing public APIs (CS1591) in `src/Nivara.Extensions`**.
   - Same quality bar and constraints.
   - Batch by area: Silk runners/trainers/sessions, AI models/loaders/aliases/seam, ONNX/Streamix/misc.

3. **Remove CS1591 suppression for shipping src projects**.
   - Remove `CS1591` from global `NoWarn` in `Directory.Build.props` (or scope suppression away from packable src projects) once both src projects are clean.
   - Update the XML-doc warning comment to reflect current state and tracking.
   - Keep non-CS1591 doc codes suppressed pending follow-up issues (unless cleaned opportunistically and safely).

4. **Open GitHub issues for remaining non-CS1591 doc warning codes**.
   - Grouped issues (unless finer split is needed):
     - XML doc tag/completeness warnings: CS1573, CS1572, CS1734, CS1735, CS1580.
     - XML cref/reference warnings: CS1574, CS0419, CS1571, CS1587.
     - Malformed XML doc warnings: CS1570, CS1584, CS1658.
   - Record issue numbers in GitHub issues log.

5. **Regressions/guards**.
   - Existing `PackageXmlDocTests` and CI/CD package content checks remain.
   - CS1591 clean build becomes the enforcement guard after suppression removal.

## Blast radius

- **Source files**: many public API files in `src/Nivara` and `src/Nivara.Extensions` (XML comments only; no intended runtime behavior changes).
- **Build config**: `Directory.Build.props` NoWarn/ comment update.
- **Tests**: no new behavior tests expected; existing tests should remain green. `PackageXmlDocTests` unaffected.
- **Docs/gates**: no `docs/*.md` doc content change planned; `DocsCoveragePins` unlikely to change unless a gated doc/citation file is touched. Verify before PR.
- **Packages**: XML docs already ship; this improves completeness/quality and enables CS1591 enforcement.
- **Risk**: accidental signature/visibility/behavior edits while adding docs; malformed XML introduced; generated-code warnings mistaken for source. Mitigate with small commits, build checks, and careful review.

## Verification steps

- Before each commit: `git diff --stat` / inspect staged diff; `dotnet build` targeted affected project(s) as appropriate.
- Ask before running `dotnet test` or any long-running verification command.
- CS1591 probe: `dotnet build src/Nivara/Nivara.csproj -c Release -p:TreatWarningsAsErrors=false -p:NoWarn="NU1701" --no-incremental` (and Extensions) filtered to CS1591; count must trend to 0.
- Final: `dotnet build Nivara.slnx -c Release` passes with CS1591 removed from NoWarn for src; `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`.
- Targeted tests for touched areas if needed; full suite only with explicit confirmation, with `Category!=Performance&Category!=ReleaseReadiness&Category!=Gpu`.
- PR: verify branch diff, revise `DocsCoveragePins` if required, push/create PR, run/test PR test plan, fix issues, update PR description and add concluding comment.

## Planned commits

- [x] `docs: plan CS1591 burn-down for #1164`
- [x] `docs: add missing XML comments in Nivara query and export interfaces` (actual commit; covered query/frame/reader/IOnnxExportContext batch)
- [x] `docs: resolve Nivara CS1591 warnings` (AutoDiff NN, ops, remaining Nivara CS1591)
- [x] `build: suppress CS1591 in tests and samples`
- [x] `docs: resolve Nivara.Extensions CS1591 warnings` (bulk doc pass, then whitespace-format amended)
- [x] `build: enforce CS1591 for src projects`
- [x] `docs: fix malformed XML comment in TransformerBlock`
- [ ] G2 review, DocsCoveragePins check if required, remove `docs/TODO.md` after both G2 gates clear

## GitHub issues log

- [x] #1532 — XML doc burn-down: param/paramref/cref parameter warnings (CS1573/CS1572/CS1734/CS1735/CS1580)
- [x] #1533 — XML doc burn-down: cref/param reference warnings (CS1574/CS0419/CS1571/CS1587)
- [x] #1531 — XML doc burn-down: malformed XML comment warnings (CS1570/CS1584/CS1658)

As each task executes, if I find deferred work or a concern outside this plan, I will create a GitHub issue immediately via `gh issue create --repo khurram-uworx/Nivara` and record its number here. Don't rely on memory or wait until the end of the plan, as compaction during execution can lose important items.
