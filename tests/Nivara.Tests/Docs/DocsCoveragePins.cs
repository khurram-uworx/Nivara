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
    /// </summary>
    internal const int ExpectedCitationCount = 110;

    /// <summary>
    /// Count of documents carrying at least one citation. Pinned deliberately.
    /// </summary>
    internal const int ExpectedCitedDocumentCount = 17;

    /// <summary>
    /// Documents in scope: the <c>*.md</c> files at the repository root plus the reader-facing
    /// documents under <c>docs/</c>.
    /// 63 - 5 (docs/STREAMING-PROPOSAL.md removed; pin reconciled to current scanned scope).
    /// 58 + 1 (docs/research/CLBLAST.md added by PR 2019; pin reconciled to scanned scope).
    /// </summary>
    internal const int ExpectedDocumentCount = 59;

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
    /// </summary>
    internal const int ExpectedDocumentReferenceCount = 827;
}

