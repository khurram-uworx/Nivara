using NUnit.Framework;

namespace Nivara.Tests.Docs;

/// <summary>
/// The snippet inventory. It counts fences. It does not compile them.
/// <see cref="DocumentationSnippetTests.EveryGatedBlock_CompilesWithoutErrors"/> stays
/// <c>ReleaseReadiness</c> because it is the 13-second compile. This fixture must not carry
/// that category: CI excludes it, and a new ungated fence has to fail the PR job.
/// </summary>
[TestFixture]
public class DocumentationSnippetInventoryTests
{
    [Test]
    public void Coverage_IsFullyAccountedForAcrossTheWholeRepository()
    {
        var all = DocSnippetExtractor.MarkdownFiles()
            .Select(DocSnippetExtractor.Extract)
            .SelectMany(b => b)
            .ToArray();

        var gated = DocSnippetExtractor.GatedDocuments.SelectMany(DocSnippetExtractor.Extract).ToArray();
        var ungatedCount = all.Count(b => !DocSnippetExtractor.GatedDocuments.Contains(b.DocumentPath));
        var excludedCount = gated.Count(b => b.IsExcluded);

        Assert.Multiple(() =>
        {
            Assert.That(gated.Length - excludedCount, Is.EqualTo(116),
                "expected 73 GETTING-STARTED.md + 22 EXAMPLES.md + 9 docs/STREAMING.md "
                + "+ 3 docs/AGENT-CODE-EXAMPLES.md + 6 docs/EMBEDDINGS.md + 1 docs/METRICS.md + 3 docs/SPACEOPS.md blocks "
                + "(+1 #1694: VectorData upsert/search example in docs/EMBEDDINGS.md; "
                + "+1 VDM MEAI IDecisionClient section in GETTING-STARTED.md, excluded/illustrative; "
                + "+2 #1934: SpaceOps frame-native example moved from ungated DECISION-MODELS + agent-tool registration/invocation example, both gated/compiled; "
                + "+1 #1931: corpus-bound SpaceOps MEAI tools example in docs/SPACEOPS.md, gated/compiled)");
            Assert.That(excludedCount, Is.EqualTo(3));
            Assert.That(ungatedCount, Is.EqualTo(149),
                "+1 for docs/SAFETENSORS.md: SafeTensorsWriter usage example (#1726), ungated; "
                + "+4 for docs/research/MEAI-DECISION.md: MEAI decision learning hub (+3 over the original 1 sketch block; ungated); "
                + "+1 for docs/DECISION-MODELS.md: VDM MEAI/MEVD composition illustrative block (excluded, ungated); "
                + "-1 for #1934: SpaceOps frame-native usage example moved from ungated docs/DECISION-MODELS.md to gated docs/SPACEOPS.md (now compiled); "
                + "-1 for stale ROADMAP-SUGGESTION.md removal (ILGPU-era snapshot deleted; superseded by docs/ACCELERATION.md Next steps); "
                + "-4 for docs/STREAMING-PROPOSAL.md removal (stale Phase 1 proposal deleted; remaining work moved to docs/plan/STREAMING2.md); "
                + "+1 for docs/BLAS.md: UseClBlast resident GEMM example (#2056), ungated; "
                + "docs/BLAS.md prefer-CLBlast branch replaced the scoped-registration fence (net zero, still ungated and unverified); "
                + "+1 for docs/BLAS.md: CLBlast, then OpenBLAS, then CPU call-order example (#2076), ungated; "
                + "-1 for docs/BLAS.md: #2056 resident GEMM fence folded into the #2076 call-order Gemm example (duplicate call, not extra coverage); "
                + "+1 for docs/DECISION-MODELS.md: RequestEmbeddingCache builder example (#2103), ungated");
            Assert.That(all.Length, Is.EqualTo(268),
                "the repository-wide snippet count moved; update this number deliberately. The gate "
                + "compiles 116 of these blocks (119 gated minus the 3 excluded), leaving 149 ungated "
                + "and therefore unverified; a drop here is reduced coverage, not a neutral event");
        });
    }

    [Test]
    public void CiFilter_IncludesTheInventoryAndExcludesTheCompile()
    {
        Assert.Multiple(() =>
        {
            Assert.That(Categories(typeof(DocumentationSnippetInventoryTests)), Does.Not.Contain("ReleaseReadiness"));
            Assert.That(Categories(typeof(DocReferenceTests)), Does.Not.Contain("ReleaseReadiness"));
            Assert.That(Categories(typeof(DocsCoverageTests)), Does.Not.Contain("ReleaseReadiness"));
            Assert.That(MethodCategories(typeof(DocReferenceTests), nameof(DocReferenceTests.EveryReferenceInTheProductTrees_Resolves)),
                Does.Not.Contain("ReleaseReadiness"));
            Assert.That(Categories(typeof(DocumentationSnippetTests)), Does.Contain("ReleaseReadiness"),
                "the compile gate stays out of the PR job");
        });
    }

    static string[] Categories(Type type) =>
        type.GetCustomAttributes(typeof(CategoryAttribute), inherit: false)
            .Cast<CategoryAttribute>()
            .Select(attribute => attribute.Name)
            .ToArray();

    static string[] MethodCategories(Type type, string method) =>
        type.GetMethod(method)!
            .GetCustomAttributes(typeof(CategoryAttribute), inherit: false)
            .Cast<CategoryAttribute>()
            .Select(attribute => attribute.Name)
            .ToArray();
}
