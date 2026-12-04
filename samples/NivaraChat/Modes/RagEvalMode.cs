using NivaraChat.Shared;
using Nivara.Samples.Chat.Modes;
using Microsoft.Extensions.AI;
using Nivara.Samples.Chat.Helpers;
using Nivara.Samples.Chat.Shared;
using System.Diagnostics;
using System.Text.Json;

namespace NivaraChat.Modes;

public static class RagEvalMode
{
    public static async Task Run(ModeContext ctx)
    {
        Console.WriteLine("=== NivaraChat - RAG Evaluation (#943) ===\n");

        var repoRoot = ModeHelpers.GetRepoRoot();
        var queriesCandidates = new[]
        {
            Path.Combine(AppContext.BaseDirectory, "queries.tsv"),
            Path.Combine(repoRoot, "samples", "data", "nivarachat", "queries.tsv"),
            Path.Combine(repoRoot, "samples", "NivaraChat", "queries.tsv")
        };
        var queriesPath = ctx.Queries ?? queriesCandidates.FirstOrDefault(File.Exists) ?? queriesCandidates[0];
        var labelsPath = Path.Combine(repoRoot, "samples", "data", "nivarachat", "eval", "relevance.tsv");
        var reportPath = ctx.ReportPath is null ? null : ResolveReportPath(ctx.ReportPath, repoRoot);

        var buildSw = Stopwatch.StartNew();
        using var index = await MultiViewIndex.BuildAsync(ctx);
        buildSw.Stop();
        if (index is null)
            return;

        LearnedWeightsExport? learnedWeights = null;
        FusionModel? learnedGlobal = null;
        GatedFusionModel? learnedGated = null;
        if (!string.IsNullOrWhiteSpace(ctx.WeightsFile))
        {
            var weightsPath = ResolveWeightsPath(ctx.WeightsFile, repoRoot);
            learnedWeights = LearnedWeightsExport.Load(weightsPath);
            learnedGlobal = learnedWeights.CreateGlobalRanker();
            learnedGated = learnedWeights.CreateGatedRanker();
            Console.WriteLine($"Loaded learned weights from {weightsPath} (schema {learnedWeights.SchemaVersion}, kind {learnedWeights.ModelKind})");
        }

        var foldsPath = Path.Combine(repoRoot, "samples", "data", "nivarachat", "eval", "folds.tsv");

        if (string.Equals(ctx.Regenerate, "queries", StringComparison.OrdinalIgnoreCase))
        {
            var derived = EvalGroundTruth.DeriveFromChunks(index.Chunks).ToList();
            if (File.Exists(queriesPath) && !ctx.Force)
            {
                Console.WriteLine($"Refusing to overwrite existing {queriesPath} without --force.");
                return;
            }
            EvalGroundTruth.Save(queriesPath, derived);
            Console.WriteLine($"Wrote {derived.Count} queries to {queriesPath}");
            Console.WriteLine($"Corpus content hash: {index.CorpusIdentity.ContentHash}");
            return;
        }

        if (string.Equals(ctx.Regenerate, "judge", StringComparison.OrdinalIgnoreCase) ||
            string.Equals(ctx.Regenerate, "all", StringComparison.OrdinalIgnoreCase))
        {
            if (!ctx.UseOllama)
            {
                Console.WriteLine("--regenerate judge requires --ollama (--model <model> / --api-key <env>).");
                return;
            }
            if (File.Exists(labelsPath) && !ctx.Force)
            {
                Console.WriteLine($"Refusing to overwrite existing {labelsPath} without --force.");
                return;
            }
        }

        var queriesFileExisted = File.Exists(queriesPath);
        if (!queriesFileExisted)
            Console.WriteLine($"queries.tsv not found at {queriesPath}; deriving from corpus chunks (use --regenerate queries to write it explicitly).");

        List<EvalQuery> queries;
        try
        {
            queries = EvalGroundTruth.Load(queriesPath).ToList();
        }
        catch
        {
            queries = new List<EvalQuery>();
        }

        if (queries.Count == 0)
        {
            queries = EvalGroundTruth.DeriveFromChunks(index.Chunks).ToList();
            try { EvalGroundTruth.Save(queriesPath, queries); } catch { }
        }

        if (ctx.MaxQueries > 0 && queries.Count > ctx.MaxQueries)
        {
            queries = queries.Take(ctx.MaxQueries).ToList();
            Console.WriteLine($"Capped to {queries.Count} queries (--max-queries {ctx.MaxQueries}).");
        }

        if (!string.IsNullOrWhiteSpace(ctx.Fold))
        {
            if (string.Equals(ctx.Fold, "all", StringComparison.OrdinalIgnoreCase))
            {
                Console.WriteLine($"Fold filter: all ({queries.Count} queries).");
            }
            else if (int.TryParse(ctx.Fold, out var foldNumber))
            {
                var folds = File.Exists(foldsPath)
                    ? QueryFolds.Load(foldsPath)
                    : QueryFolds.Create(queries.Select(q => q.Query), seed: ctx.Seed);

                if (!File.Exists(foldsPath))
                    Console.WriteLine($"  Fold file not found at {foldsPath}; using deterministic in-memory assignment (seed {folds.Seed}, k={folds.FoldCount}). Commit folds.tsv for run-of-record use.");

                var selected = new HashSet<string>(folds.QueriesInFold(foldNumber), StringComparer.Ordinal);
                var before = queries.Count;
                queries = queries.Where(q => selected.Contains(q.Query)).ToList();
                Console.WriteLine($"Fold filter: {foldNumber} ({queries.Count}/{before} queries; folds={folds.FoldCount}, seed={folds.Seed}).");
            }
            else
            {
                throw new ArgumentException($"Invalid --fold value '{ctx.Fold}'. Use a fold number or 'all'.");
            }
        }

        Console.WriteLine($"Loaded {queries.Count} queries from {queriesPath}");

        IChatClient? client = null;
        if (ctx.UseOllama)
        {
            Console.WriteLine($"Connecting to Ollama at {ctx.OllamaUrl} (model: {ctx.ModelName})...");
            client = LlmClientFactory.Create(ctx);
            if (client is null)
            {
                Console.WriteLine("Failed to connect to Ollama.");
                return;
            }
            Console.WriteLine("Ollama connected.\n");
        }
        else if (!ctx.Offline)
        {
            Console.WriteLine("This mode needs --ollama (or --offline with cached labels).");
            return;
        }

        var runs = Math.Max(1, ctx.Runs);
        var topK = ctx.TopK > 0 ? ctx.TopK : 10;
        var expectedProvenance = RagEvalProvenance.Create(
            ctx.ModelName,
            modelDigest: "unavailable",
            RagEvalJudge.PromptVersion,
            ctx.Temperature,
            ctx.Seed,
            runs,
            index.CorpusIdentity);

        var cache = RagEvalLabels.Load(labelsPath);
        if (cache.Labels.Count > 0)
        {
            if (cache.Provenance is null)
            {
                throw new InvalidOperationException(
                    $"Label file '{labelsPath}' is missing rag-eval provenance header. " +
                    "Refusing to load/merge unlabeled-provenance cache. Regenerate labels into a new file with a compatible rag-eval run.");
            }

            cache.Provenance.ValidateRequired();
            if (ctx.Offline)
                cache.Provenance.EnsureCompatible(expectedProvenance);
            else
            {
                // Online mode: never merge into incompatible provenance; require match for the same cache file.
                cache.Provenance.EnsureCompatible(expectedProvenance);
            }
        }
        else if (ctx.Offline)
        {
            throw new InvalidOperationException(
                $"Offline eval requires cached labels in '{labelsPath}', but the file is empty or missing.");
        }

        var labels = cache.Labels;

        var configs = new List<(string Name, FusionWeights? Weights)>
        {
            ("fused", FusionWeights.Default),
            ("content-only", new FusionWeights(1f, 0f, 0f, 0f)),
            ("no-content", new FusionWeights(0f, 0.2f, 0.2f, 0.1f)),
            ("no-title", new FusionWeights(0.5f, 0f, 0.2f, 0.1f)),
            ("no-section", new FusionWeights(0.5f, 0.2f, 0f, 0.1f)),
            ("no-code", new FusionWeights(0.5f, 0.2f, 0.2f, 0f)),
        };
        if (learnedGlobal is not null) configs.Add(("learned-global", null));
        if (learnedGated is not null) configs.Add(("learned-gated", null));

        var results = new List<QueryResult>();
        var judgeCalls = 0;
        var judgeBatches = 0;
        var judgeRetries = 0;
        var judgeParseFailures = 0;
        var judgeTransportFailures = 0;

        for (var qi = 0; qi < queries.Count; qi++)
        {
            var q = queries[qi];
            Console.Write($"\r  Grading query {qi + 1}/{queries.Count}: {q.Query.Substring(0, Math.Min(40, q.Query.Length))}...");
            Console.Out.Flush();

            // Retrieve per config.
            var retrievedByConfig = new Dictionary<string, IReadOnlyList<MultiViewHit>>(StringComparer.Ordinal);
            long latencySum = 0;
            var latencyCount = 0;

            ViewScores[]? allScores = null;
            float[]? queryVector = null;
            foreach (var (name, weights) in configs)
            {
                if (weights is not null)
                {
                    var (hits, ms) = index.Retrieve(q.Query, weights, topK);
                    retrievedByConfig[name] = hits;
                    latencySum += ms;
                    latencyCount++;
                }
                else
                {
                    var sw = Stopwatch.StartNew();
                    queryVector ??= index.EmbedQuery(q.Query);
                    allScores ??= MultiViewScoring.ScoreAll(index.Matrices, index.Chunks.Count, queryVector);
                    var ranker = name == "learned-gated" ? (IFusionRanker?)learnedGated : learnedGlobal;
                    if (ranker is null)
                    {
                        retrievedByConfig[name] = Array.Empty<MultiViewHit>();
                        continue;
                    }

                    var fused = ScoreAllChunks(ranker, q.Query, queryVector, index.Chunks, allScores);
                    var top = Enumerable.Range(0, fused.Length)
                        .OrderByDescending(i => fused[i])
                        .ThenBy(i => i)
                        .Take(topK)
                        .Select(i => new MultiViewHit(i, index.Chunks[i], allScores[i], fused[i], null, null, null, null, null, null, null))
                        .ToList();
                    sw.Stop();
                    retrievedByConfig[name] = top;
                    latencySum += sw.ElapsedMilliseconds;
                    latencyCount++;
                }
            }

            // Candidate chunks to grade.
            var candidateIds = new HashSet<string>(StringComparer.Ordinal);
            foreach (var hits in retrievedByConfig.Values)
                foreach (var h in hits)
                    candidateIds.Add(h.Chunk.ChunkId);

            if (ctx.GradeAll)
            {
                foreach (var c in index.Chunks)
                    candidateIds.Add(c.ChunkId);
            }
            else
            {
                var nonRetrieved = index.Chunks.Select(c => c.ChunkId).Where(id => !candidateIds.Contains(id)).ToList();
                var rng = new Random(42);
                foreach (var id in nonRetrieved.OrderBy(_ => rng.Next()).Take(20))
                    candidateIds.Add(id);
            }

            // Grade missing candidates.
            if (!labels.TryGetValue(q.Query, out var labelMap))
            {
                labelMap = new Dictionary<string, LabelResult>(StringComparer.Ordinal);
                labels[q.Query] = labelMap;
            }

            var toGrade = candidateIds
                .Where(id => !labelMap.ContainsKey(id))
                .OrderBy(id => id, StringComparer.Ordinal)
                .ToList();
            if (toGrade.Count > 0)
            {
                if (ctx.Offline)
                {
                    Console.WriteLine($"  Offline: missing labels for '{q.Query}' ({toGrade.Count}); refusing to continue without judge.");
                    throw new InvalidOperationException(
                        $"Offline eval requires cached labels for query '{q.Query}', but {toGrade.Count} candidate(s) are missing. " +
                        "Run without --offline to grade missing labels, or use a complete label cache.");
                }
                else
                {
                    var passages = toGrade
                        .Select(id => (id, index.Chunks.FirstOrDefault(c => c.ChunkId == id)?.Content ?? string.Empty))
                        .Where(p => !string.IsNullOrWhiteSpace(p.Item2))
                        .ToList();

                    if (passages.Count > 0 && client is not null)
                    {
                        var graded = await RagEvalJudge.GradeChunksAsync(client!, q.Query, passages, runs, ctx.Temperature, seed: ctx.Seed);
                        foreach (var kv in graded.Grades)
                            labelMap[kv.Key] = kv.Value;
                        judgeCalls += graded.Stats.Calls;
                        judgeBatches += graded.Stats.Batches;
                        judgeRetries += graded.Stats.Retries;
                        judgeParseFailures += graded.Stats.ParseFailures;
                        judgeTransportFailures += graded.Stats.TransportFailures;
                        var saveProvenance = RagEvalProvenance.Create(
                            ctx.ModelName,
                            modelDigest: "unavailable",
                            RagEvalJudge.PromptVersion,
                            ctx.Temperature,
                            ctx.Seed,
                            runs,
                            index.CorpusIdentity);
                        RagEvalLabels.Save(labelsPath, labels, saveProvenance);
                    }
                }
            }

            // Build grades dictionary for metrics (grade>0 relevant).
            var grades = candidateIds.ToDictionary(
                id => id,
                id => labelMap.TryGetValue(id, out var r) ? r.Grade : 0,
                StringComparer.Ordinal);

            var retrievedIdsByConfig = retrievedByConfig.ToDictionary(
                kv => kv.Key,
                kv => (IReadOnlyList<string>)kv.Value.Select(h => h.Chunk.ChunkId).ToList(),
                StringComparer.Ordinal);
            var perConfig = RagEvalMetrics.ComputeConfigMetrics(retrievedIdsByConfig, grades, labelMap, topK);

            results.Add(new QueryResult(q.Query, q.Stratum, retrievedByConfig, perConfig, grades, (double)latencySum / Math.Max(1, latencyCount)));

            if (results.Count % 50 == 0 || results.Count == queries.Count)
                Console.WriteLine($"  Evaluated {results.Count}/{queries.Count} queries...");
        }

        // Aggregate by stratum class. Auto strata are regression checks, not improvement claims.
        var stratumRows = queries.Select((q, i) => (Stratum: EvalGroundTruth.NormalizeStratum(q.Stratum, q.Notes), Result: results[i])).ToList();
        var headlineRows = stratumRows.Where(x => EvalGroundTruth.IsHeadlineStratum(x.Stratum)).ToList();
        var regressionRows = stratumRows.Where(x => EvalGroundTruth.IsRegressionCheckStratum(x.Stratum)).ToList();

        void PrintConfigMetrics(IEnumerable<QueryResult> rows, string indent)
        {
            var rowList = rows.ToList();
            Console.WriteLine($"{indent}Config          P@k    R@k    MRR    nDCG@k  Unlab");
            Console.WriteLine($"{indent}------------    -----  -----  -----  -------  -----");
            foreach (var (name, _) in configs)
            {
                var p = RagEvalMetrics.Mean(rowList.Select(r => r.Metrics[name].Precision).ToList());
                var r = RagEvalMetrics.Mean(rowList.Select(r => r.Metrics[name].Recall).ToList());
                var m = RagEvalMetrics.Mean(rowList.Select(r => r.Metrics[name].Mrr).ToList());
                var n = RagEvalMetrics.Mean(rowList.Select(r => r.Metrics[name].Ndcg).ToList());
                var u = rowList.Sum(r => r.Metrics[name].UnlabeledHits);
                Console.WriteLine($"{indent}{name,-14}  {p:0.000}  {r:0.000}  {m:0.000}  {n:0.000}  {u,5}");
            }
        }

        Console.WriteLine();
        if (headlineRows.Count > 0)
        {
            Console.WriteLine($"  Headline metrics (claim-eligible strata: curated/generated; n={headlineRows.Count}):");
            PrintConfigMetrics(headlineRows.Select(x => x.Result), "  ");
        }
        else
        {
            Console.WriteLine("  Headline metrics: none (no curated/generated strata present; no improvement claim).");
        }

        if (regressionRows.Count > 0)
        {
            Console.WriteLine();
            Console.WriteLine($"  Regression-check metrics (auto strata; not improvement claims; n={regressionRows.Count}):");
            PrintConfigMetrics(regressionRows.Select(x => x.Result), "  ");
        }

        var strata = stratumRows
            .GroupBy(x => x.Stratum, StringComparer.Ordinal)
            .OrderBy(g => g.Key, StringComparer.Ordinal)
            .ToList();
        if (strata.Count > 1 || (strata.Count == 1 && !string.Equals(strata[0].Key, "curated", StringComparison.Ordinal)))
        {
            Console.WriteLine();
            Console.WriteLine("  Per-stratum detail (auto strata are regression checks, not improvement claims):");
            foreach (var group in strata)
            {
                var label = EvalGroundTruth.IsHeadlineStratum(group.Key) ? "headline" : "regression-check";
                Console.WriteLine($"    [{group.Key}] n={group.Count()} ({label})");
                foreach (var (name, _) in configs)
                {
                    var p = RagEvalMetrics.Mean(group.Select(x => x.Result.Metrics[name].Precision).ToList());
                    var r = RagEvalMetrics.Mean(group.Select(x => x.Result.Metrics[name].Recall).ToList());
                    var m = RagEvalMetrics.Mean(group.Select(x => x.Result.Metrics[name].Mrr).ToList());
                    var n = RagEvalMetrics.Mean(group.Select(x => x.Result.Metrics[name].Ndcg).ToList());
                    var u = group.Sum(x => x.Result.Metrics[name].UnlabeledHits);
                    Console.WriteLine($"      {name,-14}  P@k={p:0.000} R@k={r:0.000} MRR={m:0.000} nDCG@k={n:0.000} Unlab={u}");
                }
            }
        }

        // Win/loss/tie fused vs content-only. Prefer headline strata for claims.
        var comparisonRows = headlineRows.Count > 0 ? headlineRows : stratumRows;
        var comparisonLabel = headlineRows.Count > 0
            ? "headline strata (curated/generated)"
            : "regression-check strata only (no improvement claim)";
        var fusedScores = comparisonRows.Select(r => r.Result.Metrics["fused"].Ndcg).ToList();
        var contentScores = comparisonRows.Select(r => r.Result.Metrics["content-only"].Ndcg).ToList();
        var (wins, losses, ties) = RagEvalMetrics.WinLossTie(fusedScores, contentScores);
        Console.WriteLine();
        Console.WriteLine($"  fused vs content-only [{comparisonLabel}]: wins={wins}, losses={losses}, ties={ties}");
        Console.WriteLine($"  sign-test p={RagEvalMetrics.SignTestPValue(wins, losses):0.0000}, Cohen's d={RagEvalMetrics.CohensD(fusedScores, contentScores):0.000}");

        // Diagnostics (fused top-k across queries).
        var allHits = results.SelectMany(r => r.Retrieved["fused"]).ToList();
        var bestCounts = allHits.GroupBy(h => h.BestSpace?.ToString() ?? "none").ToDictionary(g => g.Key, g => g.Count());
        Console.WriteLine();
        Console.WriteLine("  BestSpace distribution:");
        foreach (var (space, count) in bestCounts)
            Console.WriteLine($"    {space}: {count}");

        var agree = allHits.Count(h => h.MaxDivergence is { } d && d <= MultiViewExplorer.AgreeBound);
        var mild = allHits.Count(h => h.MaxDivergence is { } d && d > MultiViewExplorer.AgreeBound && d <= MultiViewExplorer.MildBound);
        var strong = allHits.Count(h => h.MaxDivergence is { } d && d > MultiViewExplorer.MildBound);
        Console.WriteLine($"  Agreement: agree={agree}, mild={mild}, strong={strong}");

        // Cost reporting.
        var cacheDir = Path.Combine(repoRoot, "samples", "data", "nivarachat", "rag_multiview_cache");
        var indexSize = Directory.Exists(cacheDir)
            ? Directory.GetFiles(cacheDir, "*", SearchOption.AllDirectories).Sum(f => new FileInfo(f).Length)
            : 0L;
        var uniqueTexts = new HashSet<string>(StringComparer.Ordinal);
        foreach (var chunk in index.Chunks)
        {
            uniqueTexts.Add(chunk.Content);
            uniqueTexts.Add(chunk.Title);
            uniqueTexts.Add(chunk.Section);
            if (chunk.Code is not null)
                uniqueTexts.Add(chunk.Code);
        }
        var avgLatency = results.Count == 0 ? 0d : results.Average(r => r.LatencyMs);
        Console.WriteLine();
        Console.WriteLine("  Cost:");
        Console.WriteLine($"    build time:    {buildSw.ElapsedMilliseconds} ms");
        Console.WriteLine($"    unique texts:  {uniqueTexts.Count}");
        Console.WriteLine($"    chunks:        {index.Chunks.Count}");
        Console.WriteLine($"    index size:    {indexSize} bytes");
        Console.WriteLine($"    avg query ms:  {avgLatency:0.0}");
        Console.WriteLine($"    judge calls:   {judgeCalls} (batches {judgeBatches}, retries {judgeRetries}, parse failures {judgeParseFailures}, transport failures {judgeTransportFailures})");

        // Verbose per-query movement.
        if (ctx.Verbose)
        {
            Console.WriteLine();
            Console.WriteLine("  Per-query movement (fused vs content-only top-1):");
            foreach (var r in results)
            {
                var fusedTop = r.Retrieved["fused"].FirstOrDefault()?.Chunk.ChunkId ?? "-";
                var contentTop = r.Retrieved["content-only"].FirstOrDefault()?.Chunk.ChunkId ?? "-";
                Console.WriteLine($"    {Truncate(r.Query, 60)}: fused={fusedTop} content={contentTop}");
            }
        }

        if (reportPath is not null)
        {
            WriteReport(reportPath, results, configs);
            Console.WriteLine($"  Report written to {reportPath}");
        }

        Console.WriteLine();
        Console.WriteLine("Evaluation complete.");
    }

    static string Truncate(string text, int max) =>
        text.Length <= max ? text : text[..(max - 3)] + "...";

    static string ResolveWeightsPath(string path, string repoRoot)
    {
        if (Path.IsPathRooted(path))
            return path;

        var candidates = new[]
        {
            path,
            Path.Combine(repoRoot, path),
            Path.Combine(repoRoot, "samples", "data", "nivarachat", "learn", path),
            Path.Combine(repoRoot, "samples", "NivaraChat", path),
        };
        return candidates.FirstOrDefault(File.Exists) ?? Path.Combine(repoRoot, path);
    }

    static float[] ScoreAllChunks(IFusionRanker ranker, string query, float[] queryVector, IReadOnlyList<MultiViewChunk> chunks, IReadOnlyList<ViewScores> allScores)
    {
        if (ranker.FeatureCount == 0)
        {
            var weights = ranker.Weights;
            var fused = new float[allScores.Count];
            for (var i = 0; i < allScores.Count; i++)
            {
                var s = allScores[i];
                float sum = 0f, denom = 0f;
                Accumulate(weights, s.Content, 0, ref sum, ref denom);
                Accumulate(weights, s.Title, 1, ref sum, ref denom);
                Accumulate(weights, s.Section, 2, ref sum, ref denom);
                Accumulate(weights, s.Code, 3, ref sum, ref denom);
                fused[i] = denom > 0f ? sum / denom : float.NegativeInfinity;
            }
            return fused;
        }

        var candidates = new List<RankedCandidate>(chunks.Count);
        var scoresBlock = new float[chunks.Count * TrainingSetBuilder.ViewCount];
        var presentBlock = new bool[chunks.Count * TrainingSetBuilder.ViewCount];
        for (var row = 0; row < chunks.Count; row++)
        {
            candidates.Add(new RankedCandidate(row, chunks[row].ChunkId, 0));
            var vs = allScores[row];
            SetView(scoresBlock, presentBlock, row, 0, vs.Content);
            SetView(scoresBlock, presentBlock, row, 1, vs.Title);
            SetView(scoresBlock, presentBlock, row, 2, vs.Section);
            SetView(scoresBlock, presentBlock, row, 3, vs.Code);
        }

        var tq = new TrainingQuery(query, queryVector, candidates, scoresBlock, presentBlock, Enumerable.Repeat(1f / Math.Max(1, chunks.Count), chunks.Count).ToArray(), 0, "eval");
        var tensor = ranker.ForwardMasked(tq);
        var values = new float[tensor.Length];
        for (var i = 0; i < values.Length; i++)
            values[i] = tensor.Data[i];
        return values;

        static void Accumulate(float[] w, float? score, int view, ref float sum, ref float denom)
        {
            if (score is null) return;
            sum += w[view] * score.Value;
            denom += w[view];
        }

        static void SetView(float[] scores, bool[] present, int row, int view, float? score)
        {
            var idx = row * TrainingSetBuilder.ViewCount + view;
            present[idx] = score is not null;
            scores[idx] = score ?? 0f;
        }
    }


    static void WriteReport(string path, IReadOnlyList<QueryResult> results, List<(string Name, FusionWeights? Weights)> configs)
    {
        var directory = Path.GetDirectoryName(path);
        if (!string.IsNullOrEmpty(directory))
            Directory.CreateDirectory(directory);

        var perStratum = results
            .GroupBy(r => EvalGroundTruth.NormalizeStratum(r.Stratum, string.Empty), StringComparer.Ordinal)
            .OrderBy(g => g.Key, StringComparer.Ordinal)
            .Select(g => new
            {
                Stratum = g.Key,
                IsHeadline = EvalGroundTruth.IsHeadlineStratum(g.Key),
                Count = g.Count(),
                Metrics = configs.ToDictionary(c => c.Name, c => new
                {
                    Precision = RagEvalMetrics.Mean(g.Select(r => r.Metrics[c.Name].Precision).ToList()),
                    Recall = RagEvalMetrics.Mean(g.Select(r => r.Metrics[c.Name].Recall).ToList()),
                    Mrr = RagEvalMetrics.Mean(g.Select(r => r.Metrics[c.Name].Mrr).ToList()),
                    Ndcg = RagEvalMetrics.Mean(g.Select(r => r.Metrics[c.Name].Ndcg).ToList()),
                    UnlabeledHits = g.Sum(r => r.Metrics[c.Name].UnlabeledHits),
                }),
            })
            .ToList();

        var payload = new
        {
            Note = "Auto strata are regression checks, not improvement claims. Headline strata are curated/generated.",
            Results = results.Select(r => new
            {
                r.Query,
                Stratum = EvalGroundTruth.NormalizeStratum(r.Stratum, string.Empty),
                IsHeadlineStratum = EvalGroundTruth.IsHeadlineStratum(EvalGroundTruth.NormalizeStratum(r.Stratum, string.Empty)),
                Metrics = r.Metrics.ToDictionary(k => k.Key, v => new
                {
                    v.Value.Precision,
                    v.Value.Recall,
                    v.Value.Mrr,
                    v.Value.Ndcg,
                    v.Value.UnlabeledHits,
                }),
                FusedTop = r.Retrieved["fused"].FirstOrDefault()?.Chunk.ChunkId,
                ContentTop = r.Retrieved["content-only"].FirstOrDefault()?.Chunk.ChunkId,
            }),
            PerStratum = perStratum,
        };

        var json = JsonSerializer.Serialize(payload, new JsonSerializerOptions { WriteIndented = true });
        File.WriteAllText(path, json);
    }

    static string ResolveReportPath(string path, string repoRoot)
    {
        if (Path.IsPathRooted(path))
            return path;

        var directory = Path.Combine(repoRoot, "samples", "data", "nivarachat");
        return Path.Combine(directory, path);
    }
}

sealed record QueryResult(
    string Query,
    string Stratum,
    IReadOnlyDictionary<string, IReadOnlyList<MultiViewHit>> Retrieved,
    IReadOnlyDictionary<string, ConfigMetrics> Metrics,
    IReadOnlyDictionary<string, int> Grades,
    double LatencyMs);
