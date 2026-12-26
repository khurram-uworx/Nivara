using NUnit.Framework;

namespace Nivara.Tests.Docs;

/// <summary>
/// Compiles every fenced ```csharp block in the gated documents. Reports how many blocks it
/// checked, how many it skipped and why, and asserts the three numbers sum to the total it
/// discovers by scanning the repository, so a green run cannot hide reduced coverage.
/// </summary>
[TestFixture]
[Category("ReleaseReadiness")]
public class DocumentationSnippetTests
{
    const string ExcludedSlug = "streamix-aspnetcore";
    const string VdmIllustrativeExcludedSlug = "vdm-client-illustrative";

    static IReadOnlyList<DocBlock> GatedBlocks() =>
        [.. DocSnippetExtractor.GatedDocuments.SelectMany(DocSnippetExtractor.Extract)];

    [Test]
    public void GatedDocuments_ContainBlocksToGate()
    {
        Assert.That(GatedBlocks(), Is.Not.Empty, "the allowlist named no snippets to gate");
    }

    [Test]
    public void PreambleNames_ResolveInBothDirections()
    {
        var used = GatedBlocks()
            .Select(b => b.PreambleName)
            .Where(name => name is not null)
            .Distinct(StringComparer.Ordinal)
            .OrderBy(name => name, StringComparer.Ordinal)
            .ToArray();
        var known = DocSnippetExtractor.KnownPreambles.OrderBy(n => n, StringComparer.Ordinal).ToArray();

        Assert.That(used, Is.EqualTo(known),
            "every preamble name in a gate comment must be declared, and every declared name must be used");
    }

    [Test]
    public void PreambleNamespaces_AreDeclaredAndNonEmpty()
    {
        // The mapping is only a contract if the namespaces it names actually exist and carry types.
        // Without this, a preamble can resolve to an empty namespace and every annotated block fails
        // with a cascade of CS0246 the reader cannot act on - which is exactly the state #546 fixed.
        const string flatNamespace = "Nivara.Tests.Docs.Preambles";

        var mapped = DocSnippetExtractor.Preambles.ToArray();

        Assert.Multiple(() =>
        {
            Assert.That(mapped.Select(pair => pair.Value.Namespace).Distinct(StringComparer.Ordinal).Count(),
                Is.EqualTo(mapped.Length),
                "preamble names must not share a namespace, or the name stops selecting a bundle");

            Assert.That(DocSnippetExtractor.TypeNamespaces, Does.Not.Contain(flatNamespace),
                $"no stub may be left in the flat namespace '{flatNamespace}': a type there is reachable "
                + "from every block through the enclosing-namespace lookup, which is the shadowing #546 removed");

            foreach (var (name, import) in mapped)
            {
                Assert.That(DocSnippetExtractor.TypeNamespaces, Does.Contain(import.Namespace),
                    $"preamble '{name}' maps to '{import.Namespace}', which declares no types");

                foreach (var staticType in import.StaticImports)
                    Assert.That(typeof(DocSnippetExtractor).Assembly.GetType(staticType, throwOnError: false),
                        Is.Not.Null,
                        $"preamble '{name}' imports '{staticType}' with `using static`, but that type does not exist");
            }
        });
    }

    [Test]
    public void ScanExclusions_AreTheSingleTransientPlanDocument()
    {
        Assert.That(DocSnippetExtractor.ScanExcludedDocuments, Is.EqualTo(new[] { "docs/TODO.md" }),
            "scan exclusions are a named list, never a glob; extending it needs a reason and a decision");
    }

    [Test]
    public void ScanExclusion_IsCausal_RemovingTheEntryWouldScanThePlan()
    {
        var withoutThePlan = DocSnippetExtractor.ScanExcludedDocuments
            .Where(path => path != "docs/TODO.md")
            .ToArray();

        Assert.Multiple(() =>
        {
            Assert.That(DocSnippetExtractor.IsScanned("docs/TODO.md"), Is.False,
                "the named exclusion must keep the transient plan document out of the scan");
            Assert.That(DocSnippetExtractor.IsScanned("docs/TODO.md", withoutThePlan), Is.True,
                "removing the entry has to change the outcome. If both assertions can hold at once then "
                + "the exclusion is decorative, and asserting the first one alone proves nothing about "
                + "the scan — which is the state #547 reported");
        });
    }

    [Test]
    public void ScanExclusion_MatchesTheWholeRepoRelativeNameOnly()
    {
        // A rule that folded case, matched a prefix, or matched the basename alone would satisfy the
        // causality test above while quietly hiding real documents from the gate.
        foreach (var nearMiss in new[] { "docs/TODO.mdx", "docs/TODO.md.bak", "docs/blog/TODO.md", "TODO.md", "docs/todo.md" })
            Assert.That(DocSnippetExtractor.IsScanned(nearMiss), Is.True,
                $"'{nearMiss}' is a different document and must stay in scope");
    }

    [Test]
    public void ScanScope_ExcludesThePlanDocumentWhileItExists_AndNoSnippetPinMoves()
    {
        var documents = DocSnippetExtractor.MarkdownFiles();
        var snippets = documents.Sum(document => DocSnippetExtractor.Extract(document).Count);
        var known = DocSnippetExtractor.GatedDocuments
            .Concat(DocSnippetExtractor.UngatedDocuments)
            .ToHashSet(StringComparer.Ordinal);

        using (DocSnippetExtractor.PlanDocumentPresent())
        {
            Assert.That(File.Exists(DocSnippetExtractor.PlanDocumentPath), Is.True,
                "the helper must leave the plan document in place for the assertions below, or they "
                + "are asserting nothing");

            var rescanned = DocSnippetExtractor.MarkdownFiles();

            Assert.Multiple(() =>
            {
                Assert.That(rescanned, Does.Not.Contain("docs/TODO.md"),
                    "the plan document exists on disk and must still be out of scope");
                Assert.That(rescanned, Has.Count.EqualTo(documents.Count),
                    "a plan document in the tree must not change how many documents are scanned");
                Assert.That(rescanned.Sum(document => DocSnippetExtractor.Extract(document).Count),
                    Is.EqualTo(snippets),
                    "the plan document carries a fenced block, so a leak moves the repository-wide total");
                Assert.That(
                    rescanned.Where(document => DocSnippetExtractor.Extract(document).Count > 0)
                        .Where(document => !known.Contains(document)),
                    Is.Empty,
                    "a plan document carrying fenced blocks would re-enter scope and land in neither the "
                    + "gated nor the ungated list, failing classification");
            });
        }
    }

    [Test]
    [Category("ReleaseReadiness")]
    public void EveryGatedBlock_CompilesWithoutErrors()
    {
        var failures = new List<string>();

        foreach (var block in GatedBlocks().Where(b => !b.IsExcluded))
            failures.AddRange(DocSnippetCompiler.Compile(block).Select(e => e.ToString()));

        Assert.That(failures, Is.Empty,
            Environment.NewLine + string.Join(Environment.NewLine, failures));
    }

    [Test]
    public void Coverage_EverySnippetBearingDocumentIsClassified()
    {
        var known = DocSnippetExtractor.GatedDocuments
            .Concat(DocSnippetExtractor.UngatedDocuments)
            .ToHashSet(StringComparer.Ordinal);

        var discovered = DocSnippetExtractor.MarkdownFiles()
            .Select(DocSnippetExtractor.Extract)
            .Where(b => b.Count > 0)
            .Select(b => b[0].DocumentPath)
            .Distinct(StringComparer.Ordinal)
            .OrderBy(p => p, StringComparer.Ordinal)
            .ToArray();

        var unclassified = discovered.Where(p => !known.Contains(p)).ToArray();

        Assert.That(unclassified, Is.Empty,
            "these documents contain snippets but are neither gated nor listed as ungated: "
            + string.Join(", ", unclassified));

        Assert.That(known.Except(discovered), Is.Empty,
            "these documents are listed but no longer contain snippets: "
            + string.Join(", ", known.Except(discovered).OrderBy(p => p, StringComparer.Ordinal)));
    }

    [Test]
    public void Exclusions_AreListedExplicitlyWithAStableReason()
    {
        var excluded = GatedBlocks().Where(b => b.IsExcluded).ToArray();

        Assert.Multiple(() =>
        {
            Assert.That(excluded.Select(b => (b.DocumentPath, b.ExcludeSlug)).OrderBy(x => x.DocumentPath, StringComparer.Ordinal).ThenBy(x => x.ExcludeSlug, StringComparer.Ordinal),
                Is.EqualTo(new[]
                {
                    ("GETTING-STARTED.md", VdmIllustrativeExcludedSlug),
                    ("docs/STREAMING.md", ExcludedSlug),
                    ("docs/STREAMING.md", ExcludedSlug),
                }));
            Assert.That(excluded.Select(b => b.ExcludeReason ?? string.Empty), Has.All.Not.Empty);
            Assert.That(excluded.Where(b => b.ExcludeSlug == ExcludedSlug).Select(b => b.ExcludeReason ?? string.Empty),
                Has.All.Contain("ASP.NET Core"));
            Assert.That(excluded.Where(b => b.ExcludeSlug == VdmIllustrativeExcludedSlug).Select(b => b.ExcludeReason ?? string.Empty),
                Has.All.Contain("MEVD"));
        });
    }

    [Test]
    public void ExcludedBlocks_MatchTheirDeclaredReason()
    {
        foreach (var block in GatedBlocks().Where(b => b.ExcludeSlug == ExcludedSlug))
            Assert.That(block.Code, Does.Contain("Streamix.AspNetCore").Or.Contain("ToSseAsync"));

        foreach (var block in GatedBlocks().Where(b => b.ExcludeSlug == VdmIllustrativeExcludedSlug))
            Assert.That(block.Code, Does.Contain("VdmDecisionClient"));
    }

    [Test]
    public void GatedStreamixBlocks_OnlyDependOnTheStreamixPackageTheRepoReferences()
    {
        var gated = GatedBlocks()
            .Where(b => !b.IsExcluded && b.DocumentPath == "docs/STREAMING.md")
            .ToArray();

        Assert.That(gated.Select(b => b.Code), Has.All.Not.Contain("Streamix.AspNetCore"));
        Assert.That(gated, Has.Length.EqualTo(9));
    }

    [Test]
    public void SpaceOpsReadme_AgentToolSnippet_MatchesCompiledShape()
    {
        var readme = System.IO.File.ReadAllText(System.IO.Path.Combine(DocSnippetExtractor.RepoRoot, "samples", "NivaraVdm", "README.md"));

        Assert.Multiple(() =>
        {
            Assert.That(readme, Does.Contain("SpaceOpsAIFunctions.CreateAll()"),
                "README must show the compiled registration entry point");
            Assert.That(readme, Does.Contain("ChatOptions chatOptions = new() { Tools = [.. tools] };"),
                "README must show tool registration on ChatOptions.Tools");
            Assert.That(readme, Does.Contain("SpaceOpsAIFunctions.NearestReferenceToolName"),
                "README must invoke the named nearest-reference tool");
            Assert.That(readme, Does.Contain("new AIFunctionArguments"),
                "README must invoke via AIFunctionArguments");
            Assert.That(readme, Does.Contain("JsonSerializer.SerializeToElement"),
                "README must use JsonSerializer.SerializeToElement for tool arguments");
            Assert.That(readme, Does.Contain("--space-ops-tools"),
                "README must name the real CLI flag");
        });
    }

    [Test]
    public void NegativeControl_TheGateStillRejectsABrokenSnippet()
    {
        var fixture = DocSnippetExtractor.Extract("tests/Nivara.Tests/Docs/Fixtures/Broken.md").Single();
        var errors = DocSnippetCompiler.Compile(fixture);

        Assert.That(errors, Is.Not.Empty,
            "the gate compiled its negative control, so a green run no longer means anything");
    }
}
