using Nivara.Tests.Docs;
using NUnit.Framework;

namespace Nivara.Tests.Packaging;

[TestFixture]
public sealed class PackageXmlDocTests
{
    [Test]
    public void BuildOutput_ContainsXmlDocumentation_ForPackableProjects()
    {
        var repoRoot = DocSnippetExtractor.RepoRoot;
        var configurations = new[] { "Debug", "Release" };

        AssertXmlExists(repoRoot, configurations, Path.Combine("src", "Nivara", "bin"), "net11.0", "Nivara.xml");
        AssertXmlExists(repoRoot, configurations, Path.Combine("src", "Nivara.Extensions", "bin"), "net11.0", "Nivara.Extensions.xml");
    }

    static void AssertXmlExists(string repoRoot, string[] configurations, string binRelativePath, string tfm, string fileName)
    {
        var candidates = configurations
            .Select(configuration => Path.Combine(repoRoot, binRelativePath, configuration, tfm, fileName))
            .ToList();

        var existing = candidates.Where(File.Exists).ToList();
        Assert.That(existing, Is.Not.Empty,
            $"Expected XML documentation '{fileName}' in at least one build output. Checked: {string.Join(", ", candidates)}");
    }
}
