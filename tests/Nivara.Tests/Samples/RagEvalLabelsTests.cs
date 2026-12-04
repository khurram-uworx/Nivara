using Nivara.Samples.Chat.Helpers;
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

    [Test]
    public void Fixture_OfflineGoldenAcceptance_EvaluatesWithStableMetrics()
    {
        var repoRoot = FindRepoRoot();
        var evalDir = Path.Combine(repoRoot, "samples", "data", "nivarachat", "eval");
        var labelsPath = Path.Combine(evalDir, "fixture-relevance.tsv");
        var queriesPath = Path.Combine(evalDir, "fixture-queries.tsv");
        var foldsPath = Path.Combine(evalDir, "fixture-folds.tsv");

        Assert.Multiple(() =>
        {
            Assert.That(File.Exists(labelsPath), Is.True, $"Missing fixture: {labelsPath}");
            Assert.That(File.Exists(queriesPath), Is.True, $"Missing fixture: {queriesPath}");
            Assert.That(File.Exists(foldsPath), Is.True, $"Missing fixture: {foldsPath}");
        });

        // Labels/provenance (deterministic judge-compatible schema).
        var cache = RagEvalLabels.Load(labelsPath);
        Assert.That(cache.Provenance, Is.Not.Null);
        cache.Provenance!.ValidateRequired();
        Assert.Multiple(() =>
        {
            Assert.That(cache.Provenance.SchemaVersion, Is.EqualTo(RagEvalProvenance.CurrentSchemaVersion));
            Assert.That(cache.Provenance.PromptVersion, Is.EqualTo(RagEvalJudge.PromptVersion));
            Assert.That(cache.Provenance.Model, Is.EqualTo("fixture-model"));
            Assert.That(cache.Provenance.Runs, Is.EqualTo(1));
            Assert.That(cache.Provenance.Seed, Is.EqualTo(42));
            Assert.That(cache.Provenance.CorpusFingerprint, Is.EqualTo("fixture-corpus-fingerprint"));
        });

        // Queries (deterministic fixture query set).
        var queries = EvalGroundTruth.Load(queriesPath);
        Assert.That(queries.Select(q => q.Query).ToArray(), Is.EqualTo(new[]
        {
            "what is column storage?",
            "how does null mask work?",
            "what is query frame?",
        }));
        Assert.That(queries.All(q => string.Equals(q.Stratum, "auto", StringComparison.Ordinal)), Is.True);

        // Fold/split assignment (persisted deterministic fixture assignment).
        var foldRows = File.ReadAllLines(foldsPath)
            .Where(l => !string.IsNullOrWhiteSpace(l))
            .Select(l => l.TrimEnd('\r'))
            .ToList();
        Assert.That(foldRows[0], Is.EqualTo("query\tsplit\tfold"));
        Assert.That(foldRows.Skip(1).ToArray(), Is.EqualTo(new[]
        {
            "what is column storage?\ttrain\t0",
            "how does null mask work?\ttest\t1",
            "what is query frame?\tvalidation\t2",
        }));

        // Offline golden acceptance: equivalent eval helper path over the fixture.
        // Uses the same deterministic metric helper as RagEvalMode (ComputeConfigMetrics) with
        // no embedding/index/Ollama dependency.
        var perQuery = new List<(string Query, string Split, Dictionary<string, ConfigMetrics> Metrics)>();
        foreach (var query in queries)
        {
            var labelMap = cache.Labels[query.Query];
            var grades = labelMap.ToDictionary(kv => kv.Key, kv => kv.Value.Grade, StringComparer.Ordinal);
            var best = labelMap
                .OrderByDescending(kv => kv.Value.Grade)
                .ThenBy(kv => kv.Key, StringComparer.Ordinal)
                .Select(kv => kv.Key)
                .ToList();
            var worst = ((IEnumerable<string>)best).Reverse().ToList();
            var withUnlabeled = best.Take(1).Concat(new[] { "missing.md#999" }).Concat(best.Skip(1)).ToList();

            var retrievedByConfig = new Dictionary<string, IReadOnlyList<string>>(StringComparer.Ordinal)
            {
                ["best"] = best,
                ["worst"] = worst,
                ["best+unlabeled"] = withUnlabeled,
            };

            var metrics = RagEvalMetrics.ComputeConfigMetrics(retrievedByConfig, grades, labelMap, topK: best.Count);
            var split = foldRows.Skip(1)
                .Select(line => line.Split('\t'))
                .Where(parts => parts.Length >= 3 && string.Equals(parts[0], query.Query, StringComparison.Ordinal))
                .Select(parts => parts[1])
                .Single();
            perQuery.Add((query.Query, split, metrics));
        }

        Assert.That(perQuery.Count, Is.EqualTo(3));

        var q1 = perQuery.Single(r => r.Query == "what is column storage?").Metrics;
        Assert.Multiple(() =>
        {
            Assert.That(q1["best"].Precision, Is.EqualTo(1.0).Within(1e-12));
            Assert.That(q1["best"].Recall, Is.EqualTo(1.0).Within(1e-12));
            Assert.That(q1["best"].Mrr, Is.EqualTo(1.0).Within(1e-12));
            Assert.That(q1["best"].Ndcg, Is.EqualTo(1.0).Within(1e-12));
            Assert.That(q1["best"].UnlabeledHits, Is.EqualTo(0));

            Assert.That(q1["worst"].Precision, Is.EqualTo(1.0).Within(1e-12));
            Assert.That(q1["worst"].Recall, Is.EqualTo(1.0).Within(1e-12));
            Assert.That(q1["worst"].Mrr, Is.EqualTo(1.0).Within(1e-12));
            Assert.That(q1["worst"].Ndcg, Is.EqualTo(0.7967075809905068).Within(1e-12));
            Assert.That(q1["worst"].UnlabeledHits, Is.EqualTo(0));

            Assert.That(q1["best+unlabeled"].UnlabeledHits, Is.EqualTo(1));
            Assert.That(q1["best+unlabeled"].Precision, Is.EqualTo(0.5).Within(1e-12));
            Assert.That(q1["best+unlabeled"].Recall, Is.EqualTo(0.5).Within(1e-12));
            Assert.That(q1["best+unlabeled"].Mrr, Is.EqualTo(1.0).Within(1e-12));
            Assert.That(q1["best+unlabeled"].Ndcg, Is.EqualTo(0.82623465712856003).Within(1e-12));
        });

        var q2 = perQuery.Single(r => r.Query == "how does null mask work?").Metrics;
        Assert.Multiple(() =>
        {
            Assert.That(q2["best"].Precision, Is.EqualTo(0.5).Within(1e-12));
            Assert.That(q2["best"].Recall, Is.EqualTo(1.0).Within(1e-12));
            Assert.That(q2["best"].Mrr, Is.EqualTo(1.0).Within(1e-12));
            Assert.That(q2["best"].Ndcg, Is.EqualTo(1.0).Within(1e-12));

            Assert.That(q2["worst"].Precision, Is.EqualTo(0.5).Within(1e-12));
            Assert.That(q2["worst"].Recall, Is.EqualTo(1.0).Within(1e-12));
            Assert.That(q2["worst"].Mrr, Is.EqualTo(0.5).Within(1e-12));
            Assert.That(q2["worst"].Ndcg, Is.EqualTo(0.6309297535714575).Within(1e-12));
        });

        var q3 = perQuery.Single(r => r.Query == "what is query frame?").Metrics;
        Assert.Multiple(() =>
        {
            Assert.That(q3["best"].Precision, Is.EqualTo(1.0).Within(1e-12));
            Assert.That(q3["best"].Recall, Is.EqualTo(1.0).Within(1e-12));
            Assert.That(q3["best"].Mrr, Is.EqualTo(1.0).Within(1e-12));
            Assert.That(q3["best"].Ndcg, Is.EqualTo(1.0).Within(1e-12));
            Assert.That(q3["worst"].Ndcg, Is.EqualTo(1.0).Within(1e-12));
        });

        // Aggregate shape over fixture (deterministic, no external dependency).
        var avgBestNdcg = perQuery.Average(r => r.Metrics["best"].Ndcg);
        var avgWorstNdcg = perQuery.Average(r => r.Metrics["worst"].Ndcg);
        Assert.Multiple(() =>
        {
            Assert.That(avgBestNdcg, Is.EqualTo(1.0).Within(1e-12));
            Assert.That(avgWorstNdcg, Is.EqualTo(0.8092124448539881).Within(1e-12));
            Assert.That(avgBestNdcg, Is.GreaterThan(avgWorstNdcg));
            Assert.That(perQuery.Single(r => r.Split == "train").Query, Is.EqualTo("what is column storage?"));
            Assert.That(perQuery.Single(r => r.Split == "test").Query, Is.EqualTo("how does null mask work?"));
            Assert.That(perQuery.Single(r => r.Split == "validation").Query, Is.EqualTo("what is query frame?"));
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
