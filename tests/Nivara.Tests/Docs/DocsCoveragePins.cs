namespace Nivara.Tests.Docs;

/// <summary>
/// The six pinned documentation coverage counts, consolidated so a single test can assert
/// all of them in one <c>Assert.Multiple</c>. See <see cref="DocsCoverageTests"/>.
/// </summary>
internal static class DocsCoveragePins
{
    /// <summary>
    /// Count of citations found repository-wide. Pinned deliberately: see the coverage test.
    /// 107 + 3 (SILK-PARITY.md Incident analytics row: restored AnalyzeGroupedAggregation symbol anchor and added AnalyzeDegradationOrderingSilk/AnalyzeSaturationOrderingSilk/AnalyzeGroupedAggregationMultiStatSilk evidence anchors, #1864).
    /// 110 + 2 (docs/research/BATCHING.md symbol anchors LlamaForCausalLM.cs::Forward(int[]) and AttentionKernels.cs::BatchedAttention, added in 1d194eb8 without a pin update).
    /// </summary>
    internal const int ExpectedCitationCount = 112;

    /// <summary>
    /// Count of documents carrying at least one citation. Pinned deliberately.
    /// 17 + 1 (docs/research/BATCHING.md carries the two symbol anchors above).
    /// </summary>
    internal const int ExpectedCitedDocumentCount = 18;

    /// <summary>
    /// Documents in scope: the <c>*.md</c> files at the repository root plus the reader-facing
    /// documents under <c>docs/</c>.
    /// 63 - 5 (docs/STREAMING-PROPOSAL.md removed; pin reconciled to current scanned scope).
    /// 58 + 1 (docs/research/CLBLAST.md added by PR 2019; pin reconciled to scanned scope).
    /// 59 + 2 (docs/research/BATCHING.md and docs/research/TENSORS.md added in 1d194eb8 without a pin update).
    /// 61 + 1 (docs/adr/013-device-buffer-blas-seam.md, #2020).
    /// 62 - 1 (docs/research/TENSORS.md retired; standing rules moved to .agents/skills/tensor-primitives-review).
    /// 61 - 1 (docs/research/CLBLAST.md retired; the probe record moved to tests/Nivara.GpuProbe/CLBLAST.md, which is outside this scan).
    /// 60 + 1 (docs/research/CACHING.md: Microsoft.Extensions.Caching research note for a request-scoped embedding memo).
    /// 61 + 1 (docs/adr/014-silk-attention-headdim-cap-and-fused-ctx-budget.md, #2143).
    /// </summary>
    internal const int ExpectedDocumentCount = 62;

    /// <summary>
    /// Source citations discovered across the narrowed markdown scope, in both forms: the
    /// symbol-anchored and the line-number form. Pinned deliberately.
    /// 56 + 3 (SILK-PARITY.md Incident analytics row: restored AnalyzeGroupedAggregation symbol anchor and added AnalyzeDegradationOrderingSilk/AnalyzeSaturationOrderingSilk/AnalyzeGroupedAggregationMultiStatSilk evidence anchors, #1864).
    /// </summary>
    internal const int ExpectedCodeCitationCount = 59;

    /// <summary>
    /// <c>docs/*.md</c> references discovered across the widened scope. Pinned deliberately.
    /// 804 + 2 (SPACEOPS.md &lt;-&gt; SILK.md cross-references for SilkSpaceOps GPU path, #1903).
    /// 806 + 9 (SILK-PARITY.md + SILK-PARITY-EVIDENCE.md NivaraGpt/MicroGpt Silk-parity rows/evidence refs, #1865).
    /// 815 + 1 (MicroGpt README points to NivaraGpt README for Silk GPT path, #1995).
    /// 816 + 1 (DECISION-MODELS.md points to SPACEOPS.md for SpaceOpsDecisionClient, #2000).
    /// 817 + 9 (SILK-PARITY.md + SILK-PARITY-EVIDENCE.md training parity contract/manifest doc refs, #1863).
    /// 826 + 1 (docs/research/CLBLAST.md added by PR 2019; pin reconciled to scanned scope).
    /// 827 + 2 (AGENTS.md ADR-013 index path and the docs/BLAS.md reference inside ADR-013, #2020).
    /// 829 + 1 (RELEASING.md Step 10 backticks CHANGELOG.md, d0b6d925).
    /// 830 + 1 (samples/NivaraIncident/README.md links docs/BLAS.md once; the SimdProbe path is not a docs reference).
    /// 831 + 1 (docs/ACCELERATION.md next-steps line links BLAS.md). docs/BLAS.md's old research/CLBLAST.md link was a relative path the scanner does not count. The GpuProbe README swapped the counted docs/research/CLBLAST.md backtick for a counted sibling CLBLAST.md link.
    /// 832 + 2 (samples/NivaraIncident/README.md backticks docs/STREAMING.md in the two rewritten gap rows) + 2 (same file backticks docs/BLAS.md in the CLBlast section and the knob table).
    /// 836 + 164 (tests/, samples/, and src/ markdown paths are references, including those written behind ../. Extractor count, not an estimate).
    /// 1000 + 88 (adr/, plan/, and release/ markdown paths used as a link or backtick. vX.Y.Z is not a reference. Extractor count).
    /// 1088 + 8 (VDM head rows, #1913: SILK-PARITY-EVIDENCE inference row backticks SILK-PARITY.md, SILK.md, DECISION-MODELS.md, and samples/NivaraVdm/README.md; SILK-PARITY inference row backticks SILK.md, DECISION-MODELS.md, and that README; the sample inventory row backticks the README once more).
    /// 1096 + 1 (AGENTS.md ADR-014 index backticks docs/adr/014-silk-attention-headdim-cap-and-fused-ctx-budget.md, #2143).
    /// </summary>
    internal const int ExpectedDocumentReferenceCount = 1097;
}

