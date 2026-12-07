using System.Diagnostics;
using TypeSafeAI;

namespace NivaraInference;

/// <summary>
/// TypeSafeAI news assessment against a decision-model engine. Ollaya and Ollama 0.35+ expose the
/// same TypeSafe <c>/v1/systemone</c> API, so the same client runs on either — only the base URL and
/// the model name change. Each engine has a default model (Ollaya <c>laya:en</c>, Ollama
/// <c>tev1:0.8b</c>); <c>--model</c> names another decision model on that engine, and <c>--url</c>
/// points it elsewhere (a different port, or a remote TypeSafe endpoint).
/// <para>
/// Engines are a table, not a set of CLI flags: the CLI takes one as a positional
/// (<c>typesafe &lt;engine&gt; [mode]</c>), so adding a third engine is one row here.
/// </para>
/// <para>
/// <c>typesafe benchmark</c> times the same request the demo sends, so both paths share their
/// question set and news items; only the loop differs.
/// </para>
/// </summary>
public static class TypeSafe
{
    /// <summary>Where to send the request, and what to call it by default.</summary>
    private sealed record Engine(string Name, string Url, string Model, bool InProcess = false);

    private static readonly Dictionary<string, Engine> Engines = new(StringComparer.OrdinalIgnoreCase)
    {
        ["ollaya"] = new("ollaya", "http://localhost:11435", "laya:en"),
        ["ollama"] = new("ollama", "http://localhost:11434", "tev1:0.8b"),
        ["nivara"] = new("nivara", "", "convaiinnovations/laya", true),
    };

    private const int DefaultWarmupPasses = 1;
    private const int DefaultTimedPasses = 3;

    /// <summary>Engine used when the CLI is given none.</summary>
    public const string DefaultEngine = "ollaya";

    /// <summary>Whether the CLI's first <c>typesafe</c> positional names an engine or a mode.</summary>
    public static bool IsEngine(string name) => Engines.ContainsKey(name);

    private static readonly string[] NewsItems =
    {
        "Laya:en v2.1 released — TypeSafe AI ships updated System One decision model with 15% faster inference and improved calibration on edge cases. Available now via Ollaya local server.",
        "New research paper explores whether System One decision models can replace traditional LLM-based classification pipelines in high-throughput production environments, using Jev as a case study.",
        "Benchmark results: Jev-1.13.0 achieves 94.2% accuracy on the NewsIntent benchmark, outperforming GPT-4o-mini by 3.1 points while running 40x faster on CPU hardware.",
        "Opinion piece: 'The rise of decision models like Laya signals a shift from text generation to structured judgment — but we need better tooling for confidence calibration in production.'",
        "TypeSafe AI announces Jev-1.14.0-beta with support for multi-question batch evaluation, enabling developers to assess 100+ news items in a single API call with parallel execution.",
        "Community discussion: comparing Ollaya (local decision model server) vs. cloud-based TypeSafe API for latency-sensitive applications. Key trade-off: data sovereignty vs. model freshness.",
    };

    /// <summary>The question set, plus the typed handles the demo reads its answers through.</summary>
    private sealed record NewsQuestions(
        QuestionSet Set,
        ChoiceHandle<NewsCategory> Category,
        NoulHandle IsRelease,
        NoulHandle HasBenchmarks,
        ScoreHandle Significance,
        ScoreHandle Relevance,
        NoulHandle Actionable);

    public static async Task<int> Run(string engine, string? urlOverride, string? modelOverride, string precision = "native")
    {
        var (target, url, model) = Resolve(engine, urlOverride, modelOverride);

        Console.WriteLine("=== NivaraInference — TypeSafeAI News Assessment ===\n");
        if (target.InProcess)
            Console.WriteLine($"Loading {model} in-process (precision {precision})...\n");
        else
            Console.WriteLine($"Connecting to {DisplayName(target)} at {url} (model: {model})...\n");

        var client = CreateClient(target, url, model, precision);
        if (client is NivaraTypeSafeClient ts)
        {
            Console.WriteLine($"Device: {ts.DeviceDescription}, precision: {ts.PrecisionLabel}, load: {ts.LoadMilliseconds} ms");
            Console.WriteLine("Note: the first request includes kernel compilation.\n");
        }
        var questions = BuildQuestions();
        var q = questions.Set;

        Console.WriteLine($"Assessing {NewsItems.Length} AI/ML news items...\n");
        Console.WriteLine(new string('─', 80));

        int failures = 0;
        for (int i = 0; i < NewsItems.Length; i++)
        {
            var item = NewsItems[i];
            Console.WriteLine($"\n[{i + 1}] {item}\n");

            try
            {
                var result = await client.SystemOneAsync(item, q);

                var cat = result.Get(questions.Category);
                var release = result.Get(questions.IsRelease);
                var benchmarks = result.Get(questions.HasBenchmarks);
                var sig = result.Get(questions.Significance);
                var rel = result.Get(questions.Relevance);
                var act = result.Get(questions.Actionable);

                Console.WriteLine($"  Category:      {cat.Choice} (confidence: {cat.Confidence:P0})");
                Console.WriteLine($"  Is Release:    {release.Probability:P0}");
                Console.WriteLine($"  Has Benchmarks:{benchmarks.Probability:P0}");
                Console.WriteLine($"  Significance:  {sig.Score:F1} / 3.0 (confidence: {sig.Confidence:P0})");
                Console.WriteLine($"  Relevance:     {rel.Score:F1} / 2.0 (confidence: {rel.Confidence:P0})");
                Console.WriteLine($"  Actionable:    {act.Probability:P0}");
            }
            catch (Exception ex)
            {
                failures++;
                Console.WriteLine($"  [ERROR] {ex.GetType().Name}: {ex.Message}");
            }

            Console.WriteLine(new string('─', 80));
        }

        if (failures == NewsItems.Length)
        {
            Console.Error.WriteLine($"\nAll {failures} assessments failed. Is the {DisplayName(target)} engine running at {url}?");
            return 1;
        }

        Console.WriteLine("\nDone.");
        return 0;
    }

    /// <summary>
    /// <c>typesafe benchmark</c>. The same protocol as <c>laya benchmark</c> — a warmup pass then a
    /// number of timed passes, median reported — but the unit of work is different: a
    /// sample here is a whole <c>/v1/systemone</c> round trip (client serialization + transport +
    /// server inference), whereas <c>laya benchmark</c> times an in-process forward pass. The two
    /// sets of numbers are therefore not comparable, and the output says so rather than letting a
    /// reader line the tables up. The sample count is configurable via <c>--warmup</c>/<c>--iters</c>
    /// (issue #676); defaults keep the 1-warmup-3-timed protocol.
    /// </summary>
    public static async Task<int> Benchmark(string engine, string? urlOverride, string? modelOverride, int warmup = DefaultWarmupPasses, int iters = DefaultTimedPasses, string precision = "native")
    {
        var (target, url, model) = Resolve(engine, urlOverride, modelOverride);

        Console.WriteLine("=== NivaraInference — TypeSafeAI Decision-Model Benchmark ===\n");
        if (target.InProcess)
            Console.WriteLine($"Loading {model} in-process (precision {precision})...\n");
        else
            Console.WriteLine($"Connecting to {DisplayName(target)} at {url} (model: {model})...\n");

        var client = CreateClient(target, url, model, precision);
        if (client is NivaraTypeSafeClient ts)
        {
            Console.WriteLine($"Device: {ts.DeviceDescription}, precision: {ts.PrecisionLabel}, load: {ts.LoadMilliseconds} ms");
            Console.WriteLine("Note: the first request includes kernel compilation.\n");
        }

        // Built the same way the demo builds it, so the timed request is the demo's request.
        var q = BuildQuestions().Set;

        Console.WriteLine($"{warmup} warmup + {iters} timed passes per news item, median reported.");
        Console.WriteLine("Each sample is one full /v1/systemone round trip: client + transport + engine");
        Console.WriteLine("inference. 'laya benchmark' times in-process forward passes, so its numbers are");
        Console.WriteLine("not comparable with these.");
        Console.WriteLine();
        Console.WriteLine($"  {"item",-6} {"median",10} {"min",10} {"max",10}");

        var medians = new List<double>(NewsItems.Length);
        int failedItems = 0;
        int partialItems = 0;

        long phaseStateText = 0, phaseStateTokenize = 0, phaseQuestionMapping = 0, phasePromptBuild = 0;
        long phaseForward = 0, phaseEncode = 0, phaseHead = 0, phaseDecode = 0;
        long phaseAnswerMapping = 0, phaseAllocations = 0, phaseTotal = 0;
        int phaseCount = 0;

        for (int i = 0; i < NewsItems.Length; i++)
        {
            var item = NewsItems[i];
            var samples = new double[iters];
            int recorded = 0;
            string? error = null;

            try
            {
                for (int pass = 0; pass < warmup; pass++)
                    await client.SystemOneAsync(item, q);
            }
            catch (Exception ex)
            {
                error = $"{ex.GetType().Name}: {ex.Message}";
            }

            while (error is null && recorded < iters)
            {
                var sw = Stopwatch.StartNew();
                try
                {
                    await client.SystemOneAsync(item, q);
                }
                catch (Exception ex)
                {
                    error = $"{ex.GetType().Name}: {ex.Message}";
                    break;
                }
                sw.Stop();
                samples[recorded++] = sw.ElapsedMilliseconds;

                if (client is NivaraTypeSafeClient tsClient && tsClient.LastPhaseTimings is { } pt)
                {
                    phaseStateText += pt.StateTextMs;
                    phaseStateTokenize += pt.StateTokenizeMs;
                    phaseQuestionMapping += pt.QuestionMappingMs;
                    phasePromptBuild += pt.PromptBuildMs;
                    phaseForward += pt.ForwardMs;
                    phaseEncode += pt.EncodeMs;
                    phaseHead += pt.HeadMs;
                    phaseDecode += pt.DecodeMs;
                    phaseAnswerMapping += pt.AnswerMappingMs;
                    phaseAllocations += pt.AllocationsMs;
                    phaseTotal += pt.TotalMs;
                    phaseCount++;
                }
            }

            if (recorded == 0)
            {
                failedItems++;
                Console.WriteLine($"  {i + 1,4}          [ERROR] {error}");
                continue;
            }

            // A timed pass that threw after some samples were recorded does not discard them, but
            // the row is marked: a median over fewer passes is reported, never silently averaged
            // into the summary as though the full protocol had run.
            if (error is not null)
                partialItems++;

            Array.Sort(samples, 0, recorded);
            double median = Median(samples, recorded);
            medians.Add(median);
            Console.WriteLine($"  {i + 1,4} {median,7:0.#} ms {samples[0],7} ms {samples[recorded - 1],7} ms" +
                (error is null ? "" : $"  [PARTIAL {recorded}/{iters} timed passes: {error}]"));
        }

        if (medians.Count == 0)
        {
            Console.Error.WriteLine(
                $"\nAll {NewsItems.Length} assessments failed. Is the {DisplayName(target)} engine running at {url}?");
            return 1;
        }

        double[] ordered = [.. medians];
        Array.Sort(ordered);
        double overall = Median(ordered, ordered.Length);
        double totalMs = medians.Sum();
        string throughput = totalMs > 0
            ? $"{1000.0 * medians.Count / totalMs:F1} items/s sequential at those medians"
            : "every median rounds to 0 ms, so no items/s figure";

        var notes = new List<string>(2);
        if (failedItems > 0)
            notes.Add($"{failedItems} failed, excluded");
        if (partialItems > 0)
            notes.Add($"{partialItems} partial");

        Console.WriteLine();
        Console.WriteLine($"Overall: median {overall:0.#} ms per assessment across {medians.Count} items" +
            $"{(notes.Count > 0 ? $" ({string.Join(", ", notes)})" : "")}, {throughput}.");

        if (phaseCount > 0)
        {
            Console.WriteLine();
            Console.WriteLine("Phase breakdown (avg ms per assessment):");
            Console.WriteLine($"  state text:        {phaseStateText / (double)phaseCount,7:F1}");
            Console.WriteLine($"  state tokenize:    {phaseStateTokenize / (double)phaseCount,7:F1}");
            Console.WriteLine($"  question mapping:  {phaseQuestionMapping / (double)phaseCount,7:F1}");
            Console.WriteLine($"  prompt build:      {phasePromptBuild / (double)phaseCount,7:F1}");
            Console.WriteLine($"  forward (total):   {phaseForward / (double)phaseCount,7:F1}");
            Console.WriteLine($"    encode:          {phaseEncode / (double)phaseCount,7:F1}");
            Console.WriteLine($"    head:            {phaseHead / (double)phaseCount,7:F1}");
            Console.WriteLine($"  decode:            {phaseDecode / (double)phaseCount,7:F1}");
            Console.WriteLine($"  answer mapping:    {phaseAnswerMapping / (double)phaseCount,7:F1}");
            Console.WriteLine($"  allocations:       {phaseAllocations / (double)phaseCount,7:F1}");
            Console.WriteLine($"  total:             {phaseTotal / (double)phaseCount,7:F1}");
        }

        Console.WriteLine(notes.Count == 0
            ? "\nDone."
            : $"\n{failedItems} of {NewsItems.Length} items failed, {partialItems} partial; see the rows above.");
        return 0;
    }

    /// <summary>
    /// The statistical median of <paramref name="count"/> sorted samples: the middle element for an
    /// odd count, the mean of the two middle elements for an even one. Indexing a single middle
    /// element instead reports the upper middle for even counts, which on this benchmark's
    /// bimodal per-item spread was 2325 ms where the median of the same rows is 2188.5 ms.
    /// </summary>
    static double Median(double[] sorted, int count)
        => count % 2 == 1 ? sorted[count / 2] : (sorted[count / 2 - 1] + sorted[count / 2]) / 2.0;

    /// <summary>
    /// The engine named on the command line, with the overrides applied. An unknown engine cannot
    /// reach here: the CLI only reads a positional as an engine when <see cref="IsEngine"/> is true,
    /// so anything else is treated as a mode and rejected by the mode allow-list.
    /// </summary>
    private static (Engine Target, string Url, string Model) Resolve(
        string engine, string? urlOverride, string? modelOverride)
    {
        var target = Engines[engine];
        string url = target.InProcess ? string.Empty : (urlOverride ?? target.Url);
        return (target, url, modelOverride ?? target.Model);
    }

    private static string DisplayName(Engine engine) =>
        char.ToUpperInvariant(engine.Name[0]) + engine.Name[1..];

    private static ITypeSafeClient CreateClient(Engine engine, string url, string model, string precision)
    {
        if (engine.InProcess)
            return new NivaraTypeSafeClient(Path.Combine("samples", "data", "laya"), precision);

        return new TypeSafeClient(new TypeSafeClientOptions
        {
            ApiKey = $"{engine.Name}-local",
            BaseUrl = new Uri(url),
            DefaultModel = model,
            Timeout = TimeSpan.FromSeconds(30),
            MaxRetries = 1,
        });
    }

    /// <summary>
    /// <c>typesafe nivara verify</c>: compares the in-process client against an HTTP engine
    /// (default Ollaya, overridable with <c>--url</c>) on every news item and question.
    /// </summary>
    public static async Task<int> Verify(string engine, string? urlOverride, string? modelOverride, string precision = "native")
    {
        if (engine != "nivara")
            return 1;

        string httpUrl = urlOverride ?? "http://localhost:11435";
        string httpModel = modelOverride is null ? "laya:en" : modelOverride;

        using var inProcess = new NivaraTypeSafeClient(Path.Combine("samples", "data", "laya"), precision);
        using var httpClient = new TypeSafeClient(new TypeSafeClientOptions
        {
            ApiKey = "ollaya-local",
            BaseUrl = new Uri(httpUrl),
            DefaultModel = httpModel,
            Timeout = TimeSpan.FromSeconds(60),
            MaxRetries = 1,
        });

        var questions = BuildQuestions();
        var q = questions.Set;

        Console.WriteLine("=== NivaraInference - TypeSafe verify (in-process vs HTTP) ===\n");
        Console.WriteLine($"In-process device: {inProcess.DeviceName}, precision: {inProcess.PrecisionLabel}");
        Console.WriteLine($"HTTP side: {httpUrl} ({httpModel})\n");

        int failures = 0;
        for (int i = 0; i < NewsItems.Length; i++)
        {
            string item = NewsItems[i];
            Console.WriteLine($"[{i + 1}] {item}");

            QuestionSetResult a, b;
            try { a = await inProcess.SystemOneAsync(item, q); }
            catch (Exception ex) { Console.WriteLine($"  in-process error: {ex.GetType().Name}: {ex.Message}"); failures++; continue; }
            try { b = await httpClient.SystemOneAsync(item, q); }
            catch (Exception ex) { Console.WriteLine($"  http error: {ex.GetType().Name}: {ex.Message}"); failures++; continue; }

            foreach (string id in q.Keys)
            {
                Answer left = a.Response.Answers[id];
                Answer right = b.Response.Answers[id];
                bool agree = DecisionsAgree(left, right);
                if (!agree) failures++;
                Console.WriteLine($"  {id}: {(agree ? "AGREE" : "DISAGREE")}  in={Summarize(left)}  http={Summarize(right)}");
                Console.WriteLine($"    deltas: {DescribeDeltas(left, right)}");
            }
        }

        Console.WriteLine(failures == 0
            ? "\nAll typed decisions agree."
            : $"\n{failures} disagreement(s).");
        return failures == 0 ? 0 : 1;
    }

    private static bool DecisionsAgree(Answer left, Answer right)
    {
        if (left is ChoiceAnswer lc && right is ChoiceAnswer rc)
            return string.Equals(lc.Choice, rc.Choice, StringComparison.Ordinal);
        if (left is ScoreAnswer ls && right is ScoreAnswer rs)
            return (int)Math.Round(ls.Score) == (int)Math.Round(rs.Score);
        if (left is NoulAnswer ln && right is NoulAnswer rn)
            return (ln.Probability >= 0.5) == (rn.Probability >= 0.5);
        return false;
    }

    private const double VerifyDeltaTolerance = 1e-3;

    private static double AnswerConfidence(Answer answer) => answer switch
    {
        ChoiceAnswer c => c.Confidence,
        ScoreAnswer s => s.Confidence,
        NoulAnswer n when n.AdditionalData is not null
            && n.AdditionalData.TryGetValue("answer_confidence", out var element)
            && element.TryGetDouble(out double value) => value,
        NoulAnswer n when n.AdditionalData is not null
            && n.AdditionalData.TryGetValue("confidence", out var confidenceElement)
            && confidenceElement.TryGetDouble(out double confidenceValue) => confidenceValue,
        _ => double.NaN,
    };

    private static string FormatDelta(double delta)
        => double.IsNaN(delta) ? "n/a" : (delta >= 0 ? "+" : "") + delta.ToString("F4");

    private static string WorstTag(double worst)
        => double.IsNaN(worst) ? "n/a"
            : (worst <= VerifyDeltaTolerance ? $"max|Δ|={worst:F4} (within {VerifyDeltaTolerance:g})" : $"max|Δ|={worst:F4} (OUT OF TOLERANCE {VerifyDeltaTolerance:g})");

    private static string DescribeDeltas(Answer left, Answer right) => (left, right) switch
    {
        (ChoiceAnswer lc, ChoiceAnswer rc) => DescribeChoiceDeltas(lc, rc),
        (ScoreAnswer ls, ScoreAnswer rs) => DescribeScoreDeltas(ls, rs),
        (NoulAnswer ln, NoulAnswer rn) => DescribeNoulDeltas(ln, rn),
        _ => $"type mismatch: {left.GetType().Name} vs {right.GetType().Name}",
    };

    private static string DescribeChoiceDeltas(ChoiceAnswer left, ChoiceAnswer right)
    {
        double worst = 0;
        var parts = new List<string>();
        foreach (string key in left.Probabilities.Keys.Union(right.Probabilities.Keys).OrderBy(k => k, StringComparer.Ordinal))
        {
            double lp = left.Probabilities.TryGetValue(key, out double lValue) ? lValue : double.NaN;
            double rp = right.Probabilities.TryGetValue(key, out double rValue) ? rValue : double.NaN;
            double delta = double.IsNaN(lp) || double.IsNaN(rp) ? double.NaN : lp - rp;
            if (!double.IsNaN(delta) && Math.Abs(delta) > worst) worst = Math.Abs(delta);
            parts.Add($"{key}:{FormatDelta(delta)}");
        }
        double confidenceDelta = left.Confidence - right.Confidence;
        if (Math.Abs(confidenceDelta) > worst) worst = Math.Abs(confidenceDelta);
        return $"choice-prob [{string.Join(", ", parts)}]; AnswerConfidence Δ={FormatDelta(confidenceDelta)}; {WorstTag(worst)}";
    }

    private static string DescribeScoreDeltas(ScoreAnswer left, ScoreAnswer right)
    {
        double worst = Math.Abs(left.Score - right.Score);
        var probParts = new List<string>();
        foreach (int key in left.Probabilities.Keys.Union(right.Probabilities.Keys).OrderBy(k => k))
        {
            double lp = left.Probabilities.TryGetValue(key, out double lValue) ? lValue : double.NaN;
            double rp = right.Probabilities.TryGetValue(key, out double rValue) ? rValue : double.NaN;
            double delta = double.IsNaN(lp) || double.IsNaN(rp) ? double.NaN : lp - rp;
            if (!double.IsNaN(delta) && Math.Abs(delta) > worst) worst = Math.Abs(delta);
            probParts.Add($"{key}:{FormatDelta(delta)}");
        }
        double confidenceDelta = left.Confidence - right.Confidence;
        if (Math.Abs(confidenceDelta) > worst) worst = Math.Abs(confidenceDelta);
        return $"score Δ={FormatDelta(left.Score - right.Score)}; level-prob [{string.Join(", ", probParts)}]; AnswerConfidence Δ={FormatDelta(confidenceDelta)}; {WorstTag(worst)}";
    }

    private static string DescribeNoulDeltas(NoulAnswer left, NoulAnswer right)
    {
        double probabilityDelta = left.Probability - right.Probability;
        double worst = Math.Abs(probabilityDelta);
        double lc = AnswerConfidence(left);
        double rc = AnswerConfidence(right);
        double confidenceDelta = double.IsNaN(lc) || double.IsNaN(rc) ? double.NaN : lc - rc;
        if (!double.IsNaN(confidenceDelta) && Math.Abs(confidenceDelta) > worst) worst = Math.Abs(confidenceDelta);
        string confidenceText = double.IsNaN(confidenceDelta) ? "n/a" : $"AnswerConfidence Δ={FormatDelta(confidenceDelta)}";
        return $"probability Δ={FormatDelta(probabilityDelta)}; {confidenceText}; {WorstTag(worst)}";
    }

    private static string Summarize(Answer answer) => answer switch
    {
        ChoiceAnswer c => $"{c.Choice} ({c.Confidence:P0})",
        ScoreAnswer s => $"{s.Score:F2} ({s.Confidence:P0})",
        NoulAnswer n => $"{n.Probability:P0}",
        _ => answer.GetType().Name,
    };

    private static NewsQuestions BuildQuestions()
    {
        var q = new QuestionSet();
        var category = q.Choice<NewsCategory>("What topic does this news item cover?");
        var isRelease = q.Noul("Does this describe a model release or announcement?",
            yes: "Explicitly announces a new model or version",
            no: "Does not announce a release");
        var hasBenchmarks = q.Noul("Does this mention benchmark results or performance numbers?");
        var significance = q.Score("How significant is this development for the AI/ML field?",
            "minor", "moderate", "major", "breakthrough");
        var relevance = q.Score("How relevant is this to production AI/ML engineering?",
            "low", "medium", "high");
        var actionable = q.Noul("Does this contain actionable technical details engineers can use?");
        return new NewsQuestions(q, category, isRelease, hasBenchmarks, significance, relevance, actionable);
    }
}

public enum NewsCategory
{
    [Label("model-release", Description = "New model or version announcement")]
    ModelRelease,
    [Label("research", Description = "Academic or industry research")]
    ResearchPaper,
    [Label("benchmark", Description = "Performance benchmarks and comparisons")]
    Benchmark,
    [Label("opinion", Description = "Opinion pieces and commentary")]
    Opinion,
    [Label("community", Description = "Community discussions and tooling")]
    Other,
}
