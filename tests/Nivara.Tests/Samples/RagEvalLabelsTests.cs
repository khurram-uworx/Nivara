using NivaraChat.Helpers;
using NUnit.Framework;

namespace Nivara.Tests.Samples;

[TestFixture]
public class RagEvalLabelsTests
{
    static CorpusIdentity TestCorpus() => new(
        ContentHash: "abc123",
        FileCount: 10,
        ChunkCount: 20,
        ChunkerVersion: "chunk-v1",
        ChunkSize: 500,
        DocsDir: "docs",
        Backend: "cpu",
        Dimension: 384);

    [Test]
    public void Provenance_RoundTrip_PreservesRequiredFields()
    {
        var provenance = RagEvalProvenance.Create("model-a", "digest-a", RagEvalJudge.PromptVersion, 0.2, 42, 3, TestCorpus());
        var header = provenance.ToHeaderLine();

        var ok = RagEvalProvenance.TryParseHeader(header, out var parsed);

        Assert.Multiple(() =>
        {
            Assert.That(ok, Is.True);
            Assert.That(parsed, Is.Not.Null);
            Assert.That(parsed!.SchemaVersion, Is.EqualTo(RagEvalProvenance.CurrentSchemaVersion));
            Assert.That(parsed.Model, Is.EqualTo("model-a"));
            Assert.That(parsed.ModelDigest, Is.EqualTo("digest-a"));
            Assert.That(parsed.PromptVersion, Is.EqualTo(RagEvalJudge.PromptVersion));
            Assert.That(parsed.Temperature, Is.EqualTo(0.2).Within(1e-9));
            Assert.That(parsed.Seed, Is.EqualTo(42));
            Assert.That(parsed.Runs, Is.EqualTo(3));
            Assert.That(parsed.CorpusFingerprint, Is.EqualTo(provenance.CorpusFingerprint));
            Assert.That(parsed.ChunkerVersion, Is.EqualTo("chunk-v1"));
            Assert.That(parsed.ChunkSize, Is.EqualTo(500));
        });
    }

    [Test]
    public void Provenance_Mismatch_Throws()
    {
        var expected = RagEvalProvenance.Create("model-a", "digest-a", RagEvalJudge.PromptVersion, 0.2, 42, 1, TestCorpus());
        var actual = RagEvalProvenance.Create("model-b", "digest-a", RagEvalJudge.PromptVersion, 0.2, 42, 1, TestCorpus());

        var ex = Assert.Throws<InvalidOperationException>(() => actual.EnsureCompatible(expected));
        Assert.That(ex!.Message, Does.Contain("Model expected"));
    }

    [Test]
    public void Provenance_MissingRequiredField_Throws()
    {
        var provenance = RagEvalProvenance.Create("model-a", "digest-a", RagEvalJudge.PromptVersion, 0.2, 42, 1, TestCorpus())
            with
        { Model = "" };

        Assert.Throws<InvalidOperationException>(() => provenance.ValidateRequired());
    }

    [Test]
    public void LoadSave_RoundTripsLabelsAndProvenance()
    {
        var dir = Path.Combine(Path.GetTempPath(), "nivara-raglabels-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        var path = Path.Combine(dir, "labels.tsv");
        try
        {
            var provenance = RagEvalProvenance.Create("model-a", "unavailable", RagEvalJudge.PromptVersion, 0.0, 7, 1, TestCorpus());
            var labels = new Dictionary<string, Dictionary<string, LabelResult>>(StringComparer.Ordinal)
            {
                ["q1"] = new(StringComparer.Ordinal) { ["c1"] = new LabelResult(2, 1, 0.0) }
            };

            RagEvalLabels.Save(path, labels, provenance);
            var loaded = RagEvalLabels.Load(path);

            Assert.Multiple(() =>
            {
                Assert.That(loaded.Provenance, Is.Not.Null);
                Assert.That(loaded.Provenance!.Model, Is.EqualTo("model-a"));
                Assert.That(loaded.Labels["q1"]["c1"].Grade, Is.EqualTo(2));
            });
        }
        finally
        {
            Directory.Delete(dir, true);
        }
    }

    [Test]
    public void Load_WithoutProvenance_ReturnsNullProvenance()
    {
        var dir = Path.Combine(Path.GetTempPath(), "nivara-raglabels-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        var path = Path.Combine(dir, "labels.tsv");
        try
        {
            File.WriteAllText(path, "q1\tc1\t2\t1\t0.0000\n");
            var loaded = RagEvalLabels.Load(path);
            Assert.That(loaded.Provenance, Is.Null);
            Assert.That(loaded.Labels["q1"]["c1"].Grade, Is.EqualTo(2));
        }
        finally
        {
            Directory.Delete(dir, true);
        }
    }

    [Test]
    public void Fixture_RelevanceTsv_LoadsWithProvenanceAndStableShape()
    {
        var repoRoot = FindRepoRoot();
        var path = Path.Combine(repoRoot, "samples", "data", "nivarachat", "eval", "fixture-relevance.tsv");
        Assert.That(File.Exists(path), Is.True, $"Missing fixture: {path}");

        var cache = RagEvalLabels.Load(path);

        Assert.Multiple(() =>
        {
            Assert.That(cache.Provenance, Is.Not.Null);
            Assert.That(cache.Provenance!.SchemaVersion, Is.EqualTo(RagEvalProvenance.CurrentSchemaVersion));
            Assert.That(cache.Provenance.PromptVersion, Is.EqualTo(RagEvalJudge.PromptVersion));
            Assert.That(cache.Labels.Count, Is.EqualTo(3));
            Assert.That(cache.Labels["what is column storage?"]["doc-a.md#0"].Grade, Is.EqualTo(2));
        });

        cache.Provenance!.ValidateRequired();

        // Golden metric shape: deterministic ranking over fixture labels.
        var retrieved = new[] { "doc-a.md#0", "doc-a.md#1", "doc-b.md#0" };
        var relevant = new HashSet<string>(cache.Labels["what is column storage?"].Where(kv => kv.Value.Grade > 0).Select(kv => kv.Key), StringComparer.Ordinal);
        var grades = cache.Labels["what is column storage?"].ToDictionary(kv => kv.Key, kv => kv.Value.Grade, StringComparer.Ordinal);
        Assert.Multiple(() =>
        {
            Assert.That(RagEvalMetrics.PrecisionAtK(retrieved, relevant, 3), Is.EqualTo(2d / 3d).Within(1e-9));
            Assert.That(RagEvalMetrics.RecallAtK(retrieved, relevant, 3), Is.EqualTo(1.0).Within(1e-9));
            Assert.That(RagEvalMetrics.Mrr(retrieved, relevant), Is.EqualTo(1.0).Within(1e-9));
            Assert.That(RagEvalMetrics.NdcgAtK(retrieved, grades, 3), Is.GreaterThan(0.9));
        });
    }

    static string FindRepoRoot()
    {
        var dir = new DirectoryInfo(TestContext.CurrentContext.TestDirectory);
        while (dir is not null)
        {
            if (File.Exists(Path.Combine(dir.FullName, "Nivara.slnx")))
                return dir.FullName;
            dir = dir.Parent;
        }
        throw new DirectoryNotFoundException("Could not locate repo root.");
    }
}
