namespace Nivara.Tests.Docs;

/// <summary>
/// The six pinned documentation coverage counts, consolidated so a single test can assert
/// all of them in one <c>Assert.Multiple</c>. See <see cref="DocsCoverageTests"/>.
/// </summary>
internal static class DocsCoveragePins
{
    /// <summary>
    /// Count of citations found repository-wide. Pinned deliberately: see the coverage test.
    /// +4 for #1553: SILK.md LoRA-aware decode capability matrix cites SilkLoraDecodeOps
    /// DecodeOproj/MlpBlock/RmsNormGemvWithLora/GemmWithLora.
    /// +2 for #1568: training parity decision docs add symbol citations in docs/TODO.md plan
    /// (temporary; re-adjusted when TODO.md is removed at G2).
    /// +1 for #1595: SILK-PARITY-EVIDENCE.md ModernBERT inference row cites
    /// samples/NivaraInference/ModernBert.cs::CompareGpu as a diagnostic compare path.
    /// +1 for #1694: EMBEDDINGS.md VectorData integration cites
    /// src/Nivara.Extensions/AI/NivaraVectorDataExtensions.cs::UpsertEmbeddingFrameAsync().
    /// +2 for #1838: SILK-PARITY.md grouped-hash-reduce contract decision cites
    /// samples/Nivara.Samples/Incident/Analysis.cs::AnalyzeGroupedAggregation (CPU equivalent anchor + evidence).
    /// </summary>
    internal const int ExpectedCitationCount = 132;

    /// <summary>
    /// Count of documents carrying at least one citation. Pinned deliberately.
    /// +1 for #1568: temporary docs/TODO.md plan carries symbol citations (re-adjusted on removal).
    /// +1 for #1595: docs/SILK-PARITY-EVIDENCE.md now carries a symbol citation (ModernBERT
    /// diagnostic compare path).
    /// </summary>
    internal const int ExpectedCitedDocumentCount = 22;

    /// <summary>
    /// Documents in scope: the <c>*.md</c> files at the repository root plus the reader-facing
    /// documents under <c>docs/</c>.
    /// </summary>
    internal const int ExpectedDocumentCount = 65;

    /// <summary>
    /// Source citations discovered across the narrowed markdown scope, in both forms: the
    /// symbol-anchored and the line-number form. Pinned deliberately.
    /// +4 for #1553: SILK.md LoRA-aware decode capability matrix code citations.
    /// +2 for #1568: temporary docs/TODO.md plan code citations (re-adjusted on removal).
    /// +1 for #1595: SILK-PARITY-EVIDENCE.md ModernBERT inference row code citation for
    /// samples/NivaraInference/ModernBert.cs::CompareGpu.
    /// +1 for #1694: EMBEDDINGS.md VectorData integration code citation for
    /// src/Nivara.Extensions/AI/NivaraVectorDataExtensions.cs::UpsertEmbeddingFrameAsync().
    /// +2 for #1838: SILK-PARITY.md grouped-hash-reduce contract decision code citations for
    /// samples/Nivara.Samples/Incident/Analysis.cs::AnalyzeGroupedAggregation (CPU equivalent anchor + evidence).
    /// </summary>
    internal const int ExpectedCodeCitationCount = 63;

    /// <summary>
    /// <c>docs/…md</c> references discovered across the widened scope. Pinned deliberately.
    /// Includes tolerated historical mentions, which are still discovered and counted here.
    /// Baseline adjusted after removing retired <c>docs/RELEASE1.5.*-REVIEW.md</c> files.
    /// -3 for #1508: <c>release/</c> excluded from the widened scan as process/artefact tooling;
    /// intentional coverage reduction removes <c>release/README.md</c> references from this count.
    /// +2 for #1510: two backticked <c>CHANGELOG.md</c> document references added to
    /// <c>RELEASING.md</c> (Step 6 PR checklist, Step 8 pre-tag guard) requiring changelog review
    /// against git history before tagging.
    /// +4 for stale-main refs discovered during #1176: backticked <c>RELEASING.md</c> references
    /// added to <c>AGENTS.md</c> (+1), <c>samples/NivaraFineTuning/README.md</c> (+1),
    /// <c>samples/NivaraIncident/README.md</c> (+1), and <c>samples/NivaraInference/README.md</c>
    /// (+1) after the 521 pin was set.
    /// +1 for #1165: ADR-011 public API gate and planning surface referenced in AGENTS.md ADR index.
    /// +6 for #1349/#1350 (landed on main after pin was set): doc refs added in docs/QWEN.md (+2),
    /// docs/SMOLLM.md (+2), and samples/NivaraInference/Program.cs (+2).
    /// +4 for pre-existing drift observed on main during #1574 (not caused by #1574): widened-scope
    /// markdown reference count is 536 on main; pin updated to match current repository state.
    /// +66 for #1556: docs/SILK-PARITY.md parity matrix adds markdown doc references (cross-links,
    /// table references, and reference section entries).
    /// +36 for #1563: CLI/sample CPU vs Silk coverage inventory in docs/SILK-PARITY.md adds markdown
    /// doc references (docs/SILK.md, DISTELBERT.md, MODERNBERT.md, DECISION-MODELS.md, SMOLLM.md,
    /// QWEN.md, VISION.md, LORA.md, sample README/code paths cited as evidence pointers).
    /// +1 for #1567: Silk API consistency parity-matrix rows add one widened-scope markdown
    /// document reference in docs/SILK-PARITY.md.
    /// +15 for #1568: training parity decision docs and temporary TODO.md plan add widened-scope
    /// markdown references (SILK-PARITY/SILK/DISTELBERT/DECISION-MODELS/MODERNBERT cross-links and
    /// plan references; TODO.md portion re-adjusted on removal).
    /// +1 for #1581: SILK-PARITY.md and MODERNBERT.md training-evidence updates add one widened-scope
    /// markdown reference.
    /// +5 for #1566: LORA.md release certification / claim boundary section, SILK-PARITY LoRA row
    /// updates, and QWEN/SMOLLM/NivaraChat README adapter-boundary cross-links add widened-scope
    /// markdown references.
    /// +50 for #1569: docs/SILK-PARITY-EVIDENCE.md test/gate/release-evidence map, cross-links from
    /// docs/SILK-PARITY.md, and plan reference update add widened-scope markdown references.
    /// +9 for #1591: Silk GPU text classifier parity boundary/evidence docs add widened-scope
    /// markdown references (SILK.md cross-links to SILK-PARITY/SILK-PARITY-EVIDENCE; classifier rows
    /// cite SILK-PARITY/SILK/SILK.md/AUTODIFF doc references in evidence/boundary text).
    /// +22 for #1588: SILK-PARITY inference row clarifications and SILK-PARITY-EVIDENCE inference-row
    /// expansions add widened-scope markdown references (cross-links between SILK-PARITY and
    /// SILK-PARITY-EVIDENCE and related doc pointers).
    /// +18 for #1589: SmolLM/Qwen/Vision evidence-map expansion in SILK-PARITY-EVIDENCE and
    /// consistency updates in SILK-PARITY add widened-scope markdown references (SMOLLM/QWEN/VISION/
    /// SILK/LORA/SILK-PARITY-EVIDENCE cross-links, test/probe/sample path refs as backticked doc refs,
    /// and release-evidence template references).
    /// +3 for #1590: canonical release-evidence template cross-references between
    /// SILK-PARITY-EVIDENCE, SILK-PARITY-09 coordination plan (later retired), and RELEASING.md add
    /// widened-scope markdown references.
    /// +1 for #1598: BERT-family real-checkpoint CPU↔Silk parity evidence/mode checklist updates in
    /// docs/SILK-PARITY-EVIDENCE.md and docs/SILK-PARITY.md add widened-scope markdown references.
    /// +8 for #1597: Laya smoke-test classification, checkpoint provenance/redaction/capture checklist,
    /// NivaraInference Laya mode mapping, and release artifact layout cross-links add widened-scope
    /// markdown references across docs/SILK-PARITY-EVIDENCE.md, docs/SILK-PARITY.md, and
    /// docs/DECISION-MODELS.md.
    /// +28 for #1570: Silk API guide (originally docs/SILK-API-GUIDE.md, later folded into docs/SILK.md) plus cross-links from docs/SILK.md,
    /// docs/ACCELERATION.md, and samples/NivaraFineTuning/README.md add widened-scope markdown references.
    /// -5 for #1608: SILK-PARITY.md inference rows (BERT-family, ModernBERT, Laya, SmolLM, Qwen)
    /// status labels changed from "TBD (... see docs/SILK-PARITY-EVIDENCE.md)" to "Supported
    /// (best-effort / documented limits)", removing 5 duplicate in-row references; the same rows
    /// still cite docs/SILK-PARITY-EVIDENCE.md in evidence/gates columns.
    /// +17 for Silk parity plan retirement: moved release-notes support statement template from the
    /// retired SILK-CPU-PARITY coordination plan into docs/SILK-PARITY-EVIDENCE.md (template cross-links)
    /// and removed stale plan-file references; net widened-scope markdown references increased.
    /// -21 for Silk doc consolidation: folded SILK-API-GUIDE into docs/SILK.md, moved probe/spike
    /// content to tests/Nivara.GpuProbe/SILK.md, removed docs/SILK-API-GUIDE.md, and updated cross-links;
    /// net widened-scope markdown references decreased.
    /// -3 for #1614: v1.5.5 inference benchmark refresh rewrote samples/NivaraInference/README.md
    /// BLAS/end-to-end/performance footnote; intentional coverage reduction removed 3 doc refs
    /// (1x docs/BLAS.md, 2x docs/SMOLLM.md) from the replaced carried v1.5.4 footnote text.
    /// BLAS remains cited at section top; SMOLLM footprint note remains in text without the doc link.
    /// -1 for #1622: widened-scope markdown reference count observed at 786 on both main and this
    /// branch (no markdown reference removals in branch diff); adjusted pin to match actual count.
    /// +7 for #1557: ADR-012 adds widened-scope markdown references - docs/adr/012 links to
    /// docs/plan/NATIVE-TRAINING.md (2 refs: header + references section), ADR-001 (1), ADR-002 (1),
    /// ADR-011 (1); docs/plan/NATIVE-TRAINING.md links to ADR-012 (1); AGENTS.md ADR index links to
    /// ADR-012 (1).
    /// +26 for #1565: native training docs add widened-scope markdown references (AUTODIFF links to
    /// BFLOAT16/HALF-F16/ADR-012 and native-training section anchors; BFLOAT16/HALF-F16 link to AUTODIFF
    /// and ADR-012; LORA/FineTuning/SMOLLM/QWEN/DISTELBERT cross-link native-training guidance and docs).
    /// -3 for native-training plan retirement: ADR-012 accepted and docs/plan/NATIVE-TRAINING.md deleted
    /// as a completed traceability artifact; removed 3 dangling markdown references to the plan from
    /// ADR-012. Net widened-scope markdown references decreased.
    /// -43 for GpuProbe doc move: docs/ILGPU.md moved to tests/Nivara.GpuProbe/ILGPU.md next to the
    /// other probe case-study docs, so its in-document markdown references left the widened scan scope;
    /// intentional coverage reduction.
    /// +1 for BLAS doc restructure: renamed docs/BLAS-MKL.md to docs/BLAS.md (MKL overview kept short; probe detail moved to
    /// tests/Nivara.SimdProbe/BLAS.md) and updated cross-links; net widened-scope markdown reference count increased by 1.
    /// +2 for #1698 follow-up fix: widened-scope markdown reference count observed at 776 on clean
    /// main (d9f30c28, Decision Models / VDM) and on this branch; DECISION-MODELS.md (added in
    /// d9f30c28) introduced new markdown references not yet reflected in the pin. Adjusted to match
    /// actual count.
    /// +6 for #1696: EmbeddingGemma-2 VDM/docs updates add widened-scope markdown references
    /// (DECISION-MODELS/SILK-PARITY/SILK/VDM README/TODO cross-links for the correctness-first gap and follow-up).
    /// -1 for #1696 Silk bring-up doc consolidation: rewrote stale CPU-math-gap wording in SILK/SILK-PARITY/
    /// DECISION-MODELS/VDM+Inference READMEs/TODO to reflect hybrid OpenCL state; net markdown-reference
    /// count decreased by 1 (no doc link removed intentionally).
    /// Re-measured after merge with main (origin/main, includes #1700/#1698b): actual 779.
    /// -3 for #1695: removed 3 stale markdown references to docs/TODO.md (DECISION-MODELS.md,
    /// SILK-PARITY.md, samples/NivaraVdm/README.md); the iterative-work plan file is deleted on
    /// completion and must not be a permanent doc reference. Net widened-scope markdown references
    /// decreased (779 - 3 = 776).
    /// +4 for #1712: Gemma embedding docs parity sweep added widened-scope markdown references:
    /// samples/NivaraInference/README.md model-details row links docs/EMBEDDINGS.md (+1), and
    /// docs/SILK-PARITY.md embeddinggemma2 CLI row cites samples/NivaraInference/README.md,
    /// docs/SILK.md, and docs/SILK-PARITY-EVIDENCE.md (+3).
    /// +1 for #1675 post-#1749/#1757 LoRA run-of-record refresh: README/LORA-TUNING add
    /// measured 2026-12-09 run-of-record cross-links and committed adapter artifact path.
    /// +1 for #1778: NivaraChat README points to docs/LORA.md consumption boundary/recipe section.
    /// +2 for #1764: the NivaraChat README "Worklog LoRA showcase" section adds backticked
    /// `docs/LORA.md` and `docs/QWEN.md` references (+2). The relative sample links
    /// (`../data/worklog/README.md`, `../NivaraFineTuning/LORA-TUNING.md`) and the LORA-TUNING
    /// backtick of `samples/NivaraChat/README.md` carry slashes, which the widened extractor's
    /// document-name alternative does not count.
    /// +2 for VDM MEAI decision client (khurram/vdm): GETTING-STARTED.md VDM section adds widened-scope
    /// markdown references (TOC anchor/reference accounting + DECISION-MODELS.md cross-link).
    /// +4 for VDM approachability doc pass on main (GETTING-STARTED MEAI/MEVD on-ramp + DECISION-MODELS
    /// composition bridge) and concurrent local doc edits in the working tree; widened-scope markdown
    /// reference count re-measured at 790.
    /// +4 for #1835: SILK-PARITY.md references the SilkParityContractGateTests contract gate and
    /// documents the FineTuning ft-generate/precision contract (gate location, code-side
    /// SupportMatrix/Program.cs references, and ft-generate inventory row).
    /// +1 for #1837: Silk parity evidence/boundary hardening adds widened-scope markdown references
    /// (SILK-PARITY/SILK-PARITY-EVIDENCE vision end-to-end gate rows + classifier boundary rows
    /// cross-link SILK-PARITY-EVIDENCE/VISION.md and staged evidence manifests under
    /// release/vCurrent/silk-parity-evidences/; net +1 after restoring two accidentally dropped
    /// VISION.md mentions in the ResNet18/MobileNetV2 evidence rows).
    /// +5 for #1934: SpaceOps doc split adds widened-scope markdown references (DECISION-MODELS.md
    /// links to SPACEOPS.md in section + See also; docs/SPACEOPS.md links to DECISION-MODELS.md in
    /// body + See also and to samples/NivaraVdm/README.md in See also).
    /// -9 for pre-existing doc-gate false positives fixed on this branch: RagSpaceOpsToolsTests.cs
    /// used fake docs/*.md paths in test data; replaced with corpus/*.md so the widened scan no
    /// longer treats them as missing document references.
    /// +11 for #1854: "Sample knob parity contract" section in docs/SILK-PARITY.md adds widened-scope
    /// markdown references (contract matrix/backticked knob names and per-sample source/readme
    /// references; includes SILK-PARITY.md contract-test pointer).
    /// +1 for #1856: quantization knob normalization docs updates (Inference/Chat/FineTuning READMEs, docs/QWEN.md, docs/SMOLLM.md, docs/SILK.md).
    /// +2 for #1857: NivaraChat support-matrix gate adds two widened-scope docs/SILK-PARITY.md references
    /// in tests/Nivara.Tests/Inference/SilkParityContractGateTests.cs (NivaraChat matrix/knob contract assertions).
    /// </summary>
    /// +4 for #1859: GPU text classifier parity oracle/contract docs add widened-scope markdown
    /// references (SILK-PARITY/SILK-PARITY-EVIDENCE/README/manifest cross-links for parity command
    /// and release-evidence capture path).
    /// +5 for #1860: vision numeric-parity docs and the CI-safe source-token gate add
    /// widened-scope markdown references (VISION.md/SILK-PARITY.md/SILK-PARITY-EVIDENCE.md/
    /// NivaraInference README cross-links plus the doc paths pinned in SilkParityContractGateTests).
    /// +1 for #1866: the classifier parity-contract table points to docs/SILK-PARITY.md.
    /// docs/TODO.md is excluded from the scan, so the in-flight plan adds nothing here.
    internal const int ExpectedDocumentReferenceCount = 815;
}
