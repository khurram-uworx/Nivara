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
    /// </summary>
    internal const int ExpectedCitationCount = 126;

    /// <summary>
    /// Count of documents carrying at least one citation. Pinned deliberately.
    /// </summary>
    internal const int ExpectedCitedDocumentCount = 20;

    /// <summary>
    /// Documents in scope: the <c>*.md</c> files at the repository root plus the reader-facing
    /// documents under <c>docs/</c>.
    /// +1 for #1165: ADR-011 public API gate and planning surface.
    /// +1 for #1556: docs/SILK-PARITY.md single-source-of-truth CPU/Silk parity matrix.
    /// </summary>
    internal const int ExpectedDocumentCount = 62;

    /// <summary>
    /// Source citations discovered across the narrowed markdown scope, in both forms: the
    /// symbol-anchored and the line-number form. Pinned deliberately.
    /// +4 for #1553: SILK.md LoRA-aware decode capability matrix code citations.
    /// </summary>
    internal const int ExpectedCodeCitationCount = 57;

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
    /// </summary>
    internal const int ExpectedDocumentReferenceCount = 639;
}
