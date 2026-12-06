using CommunityToolkit.VectorData.InMemory;
using Microsoft.Extensions.AI;
using Microsoft.Extensions.VectorData;
using Nivara.Samples;
using Nivara.Samples.Vdm;
using System.Diagnostics;

Console.WriteLine("=== NivaraVdm — Venn-style Vector Decision Model (MEAI + MEVD + AutoDiff + TypeSafe) ===\n");

int runs = 1;
int warmup = 0;
for (int i = 0; i < args.Length; i++)
{
    if (args[i] == "--runs" && i + 1 < args.Length && int.TryParse(args[i + 1], out int r) && r > 0) { runs = r; i++; }
    else if (args[i] == "--warmup" && i + 1 < args.Length && int.TryParse(args[i + 1], out int w) && w >= 0) { warmup = w; i++; }
}

var options = new[] { "account", "billing", "shipping" };
var seeds = new (string key, string option, double outcome, string text)[]
{
    ("acct-1", "account", 0.8, "I cannot sign in to my account password reset"),
    ("acct-2", "account", 0.8, "locked out of account two factor auth"),
    ("acct-3", "account", 0.7, "username not recognized login issue"),
    ("bill-1", "billing", 1.0, "charged twice on my invoice payment"),
    ("bill-2", "billing", 1.0, "refund for duplicate card charge"),
    ("bill-3", "billing", 0.9, "billing address wrong on receipt"),
    ("ship-1", "shipping", 0.8, "package not delivered tracking stuck"),
    ("ship-2", "shipping", 0.8, "wrong item shipped to my address"),
    ("ship-3", "shipping", 0.7, "delivery delayed missing box"),
};
string query = "I was billed twice and need a refund";
string modelDir = Path.Combine(FindRepoRoot(), "samples", "data", "minilm");

var embedders = new List<(string Name, IEmbeddingGenerator<string, Embedding<float>> Generator, int Dimensions)>();

if (Directory.Exists(modelDir) && File.Exists(Path.Combine(modelDir, "model.safetensors")))
{
    Console.WriteLine($"MiniLM weights found: {modelDir}");
    try
    {
        var cpu = MiniLMEmbedder.CreateGenerator(modelDir, useSilk: false);
        embedders.Add(("MiniLM (CPU/native, Nivara)", cpu, 384));
        Console.WriteLine("  Loaded MiniLM CPU/native embedder.");
    }
    catch (Exception ex)
    {
        Console.WriteLine($"  MiniLM CPU/native unavailable: {ex.Message}");
    }

    try
    {
        var silk = MiniLMEmbedder.CreateGenerator(modelDir, useSilk: true);
        embedders.Add(("MiniLM (Silk/OpenCL, Nivara)", silk, 384));
        Console.WriteLine("  Loaded MiniLM Silk/OpenCL embedder.");
    }
    catch (Exception ex)
    {
        Console.WriteLine($"  MiniLM Silk unavailable: {ex.Message}");
    }
}
else
{
    Console.WriteLine($"MiniLM weights not found at: {modelDir}");
}

if (embedders.Count == 0)
{
    Console.WriteLine("Falling back to HashEmbeddingGenerator (deterministic, no weights).\n");
    embedders.Add(("HashEmbeddingGenerator (fallback, no weights)", new HashEmbeddingGenerator(384), 384));
}

Console.WriteLine();
foreach (var (name, generator, dimensions) in embedders)
{
    Console.WriteLine($"=== Embedder: {name} ===");
    await RunDemoAsync(name, generator, dimensions, options, seeds, query, warmup, runs);
}

if (args.Contains("--no-serve"))
{
    Console.WriteLine("--no-serve: demo complete.");
    return;
}

// Serve with the preferred embedder (Silk > CPU > Hash).
var preferred = embedders.Last();
Console.WriteLine($"Serving TypeSafe endpoint using: {preferred.Name}");
var serveStore = await BuildStoreAsync(preferred.Generator, preferred.Dimensions, options, seeds);
var serveHead = await TrainHeadAsync(serveStore, preferred.Dimensions, options, seeds);

var builder = WebApplication.CreateBuilder(args);
builder.Services.AddSingleton(serveStore);
builder.Services.AddSingleton(serveHead);
var app = builder.Build();
app.MapGet("/", () => Results.Ok(new { name = "NivaraVdm", endpoint = "POST /v1/systemone", model = "nivara-vdm", embedder = preferred.Name }));
app.MapPost("/v1/systemone", async (HttpRequest http) =>
{
    using var doc = await System.Text.Json.JsonDocument.ParseAsync(http.Body);
    var root = doc.RootElement;
    string stateText = root.TryGetProperty("state", out var stateEl)
        ? (stateEl.ValueKind == System.Text.Json.JsonValueKind.String ? stateEl.GetString() ?? "" : stateEl.ToString())
        : "";

    var answers = new Dictionary<string, object?>();
    if (root.TryGetProperty("questions", out var questionsEl) && questionsEl.ValueKind == System.Text.Json.JsonValueKind.Object)
    {
        foreach (var q in questionsEl.EnumerateObject())
        {
            var qType = q.Value.TryGetProperty("type", out var t) ? t.GetString() : "choice";
            if (string.Equals(qType, "choice", StringComparison.OrdinalIgnoreCase))
            {
                var qOptions = options.ToList();
                if (q.Value.TryGetProperty("criteria", out var criteria) && criteria.ValueKind == System.Text.Json.JsonValueKind.Object)
                {
                    qOptions = criteria.EnumerateObject().Select(p => p.Name).Where(n => n != "no_match").ToList();
                    if (qOptions.Count == 0) qOptions = options.ToList();
                }

                var embedding = await serveStore.EmbedAsync(stateText);
                VdmChoiceDecision decision;
                if (qOptions.Count == serveHead.Options.Count && qOptions.All(o => serveHead.Options.Contains(o)))
                    decision = serveHead.Predict(embedding);
                else
                    decision = NearestToChoice(await serveStore.DecideNearestOutcomeAsync(embedding, qOptions, k: 3, minSupport: 1));

                answers[q.Name] = new
                {
                    type = "choice",
                    choice = decision.Choice,
                    confidence = decision.Confidence,
                    probabilities = decision.Probabilities,
                    venn = new { calibrated = decision.Calibrated, none_probability = decision.NoneProbability, abstained = decision.Abstained }
                };
            }
            else
            {
                answers[q.Name] = new { type = qType ?? "unknown", error = "unsupported question type in this sample" };
            }
        }
    }

    return Results.Json(new { model = root.TryGetProperty("model", out var m) ? m.GetString() : "nivara-vdm", state = stateText, answers });
});

Console.WriteLine("TypeSafe endpoint: POST http://localhost:5080/v1/systemone (Ctrl+C to stop).");
app.Urls.Add("http://localhost:5080");
app.Run();

static async Task RunDemoAsync(string name, IEmbeddingGenerator<string, Embedding<float>> embedder, int dimensions, string[] options, (string key, string option, double outcome, string text)[] seeds, string query, int warmup, int runs)
{
    var totalSw = Stopwatch.StartNew();
    var storeSw = Stopwatch.StartNew();
    var store = await BuildStoreAsync(embedder, dimensions, options, seeds);
    storeSw.Stop();
    Console.WriteLine($"  store/index ({seeds.Length} seeds): {storeSw.ElapsedMilliseconds} ms");

    Console.WriteLine($"Query: \"{query}\"");
    for (int i = 0; i < warmup; i++)
    {
        _ = await store.DecideNearestOutcomeAsync(query, options, k: 3, minSupport: 1, goal: "maximize");
    }

    var embedTimes = new List<long>();
    var decideTimes = new List<long>();
    NearestOutcomeDecision nearest = default!;
    for (int i = 0; i < runs; i++)
    {
        var embedSw = Stopwatch.StartNew();
        var embedding = await store.EmbedAsync(query);
        embedSw.Stop();

        var decideSw = Stopwatch.StartNew();
        nearest = await store.DecideNearestOutcomeAsync(query, options, k: 3, minSupport: 1, goal: "maximize");
        decideSw.Stop();
        embedTimes.Add(embedSw.ElapsedMilliseconds);
        decideTimes.Add(decideSw.ElapsedMilliseconds);
    }
    PrintNearestOutcome(nearest);

    var trainSw = Stopwatch.StartNew();
    var head = await TrainHeadAsync(store, dimensions, options, seeds);
    trainSw.Stop();
    Console.WriteLine($"  train head: {trainSw.ElapsedMilliseconds} ms");

    var predictTimes = new List<long>();
    VdmChoiceDecision decision = default!;
    var queryEmbedding = await store.EmbedAsync(query);
    for (int i = 0; i < runs; i++)
    {
        var predictSw = Stopwatch.StartNew();
        decision = head.Predict(queryEmbedding);
        predictSw.Stop();
        predictTimes.Add(predictSw.ElapsedMilliseconds);
    }
    PrintHeadDecision(decision);

    Console.WriteLine($"  runs={runs} warmup={warmup}");
    Console.WriteLine($"  queryEmbed ms: avg={embedTimes.Average():F1} min={embedTimes.Min()} max={embedTimes.Max()}");
    Console.WriteLine($"  decide ms:     avg={decideTimes.Average():F1} min={decideTimes.Min()} max={decideTimes.Max()}");
    Console.WriteLine($"  predict ms:    avg={predictTimes.Average():F1} min={predictTimes.Min()} max={predictTimes.Max()}");
    totalSw.Stop();
    Console.WriteLine($"  total: {totalSw.ElapsedMilliseconds} ms");
    Console.WriteLine();
}

static async Task<OutcomeStore> BuildStoreAsync(IEmbeddingGenerator<string, Embedding<float>> embedder, int dimensions, string[] options, (string key, string option, double outcome, string text)[] seeds)
{
    var profile = new EmbeddingProfile("nivara-vdm", "local", dimensions, "text");
    var vectorStore = new InMemoryVectorStore(new() { EmbeddingGenerator = embedder });
    var collection = vectorStore.GetCollection<string, OutcomeRecord>("outcomes-" + Guid.NewGuid().ToString("N"));
    await collection.EnsureCollectionExistsAsync();
    var store = new OutcomeStore(collection, embedder, profile);
    await store.EnsureReadyAsync();
    foreach (var s in seeds)
    {
        await collection.UpsertAsync(new OutcomeRecord
        {
            Key = s.key,
            Option = s.option,
            Outcome = s.outcome,
            EvidenceId = s.key,
            Text = s.text,
            Profile = profile.Tag,
            Vector = await store.EmbedAsync(s.text)
        });
    }
    return store;
}

static async Task<VdmLinearChoiceHead> TrainHeadAsync(OutcomeStore store, int dimensions, string[] options, (string key, string option, double outcome, string text)[] seeds)
{
    var head = new VdmLinearChoiceHead(dimensions, options, learningRate: 0.05f);
    var examples = new List<LabeledExample>();
    foreach (var s in seeds)
        examples.Add(new LabeledExample(await store.EmbedAsync(s.text), s.option));
    var summary = head.Train(examples, epochs: 300);
    Console.WriteLine($"  head: epochs={summary.Epochs} examples={summary.ExampleCount} finalLoss={summary.FinalLoss:F6}");
    return head;
}

static string FindRepoRoot()
{
    var dir = new DirectoryInfo(AppContext.BaseDirectory);
    while (dir != null)
    {
        if (File.Exists(Path.Combine(dir.FullName, "Nivara.slnx"))) return dir.FullName;
        dir = dir.Parent;
    }
    return Directory.GetCurrentDirectory();
}

static void PrintNearestOutcome(NearestOutcomeDecision decision)
{
    Console.WriteLine("Nearest-outcome decision (MEVD search + Nivara reduction):");
    Console.WriteLine($"  answer: {decision.Answer}  goal={decision.Goal}  k={decision.K}  minSupport={decision.MinSupport}");
    foreach (var (option, summary) in decision.Options)
        Console.WriteLine($"  - {option}: mean={summary.MeanOutcome?.ToString("F3") ?? "null"} count={summary.Count} spread={summary.Spread?.ToString("F3") ?? "null"} meanDistance={summary.MeanDistance?.ToString("F3") ?? "null"} evidence=[{string.Join(", ", summary.EvidenceIds)}]");
    Console.WriteLine();
}

static void PrintHeadDecision(VdmChoiceDecision decision)
{
    Console.WriteLine("Trained head decision (AutoDiff linear choice family):");
    Console.WriteLine($"  choice: {decision.Choice}  confidence={decision.Confidence:F3}  abstained={decision.Abstained}  noneP={decision.NoneProbability:F3}");
    foreach (var (option, p) in decision.Probabilities)
        Console.WriteLine($"  - {option}: p={p:F3}");
    Console.WriteLine();
}

static VdmChoiceDecision NearestToChoice(NearestOutcomeDecision nearest)
{
    var probs = new Dictionary<string, double>(StringComparer.Ordinal);
    double total = 0;
    foreach (var (option, s) in nearest.Options)
    {
        var score = s.MeanOutcome ?? 0;
        var v = Math.Max(0, score) * Math.Max(1, s.Count);
        probs[option] = v;
        total += v;
    }
    if (total <= 0)
    {
        var uniform = 1.0 / Math.Max(1, nearest.Options.Count);
        foreach (var k in nearest.Options.Keys) probs[k] = uniform;
    }
    else
    {
        foreach (var k in probs.Keys.ToList()) probs[k] /= total;
    }
    var best = probs.OrderByDescending(kv => kv.Value).First();
    return new VdmChoiceDecision(best.Key, best.Value, probs, 0, false, false);
}
