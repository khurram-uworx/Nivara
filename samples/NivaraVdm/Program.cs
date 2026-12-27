using CommunityToolkit.VectorData.InMemory;
using Microsoft.Extensions.AI;
using Nivara.AI;
using Nivara.Samples;
using Nivara.Samples.Vdm;
using Nivara.Silk;
using System.Diagnostics;

Console.WriteLine("=== NivaraVdm — Venn-style Vector Decision Model (MEAI + MEVD + AutoDiff) ===\n");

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
const int HeadWeightSeed = 1;
const double AbstentionFloor = 0.5;
string repoRoot = FindRepoRoot();
string embedderName = SampleArgs.Require(args, "--embedder",
    "Missing required --embedder. Choose one: --embedder embeddinggemma2 | --embedder minilm | --embedder hash (explicit). Use --model-dir to override the default samples/data/<model> location.");
string serveHeadName = ServeHeadDemo.Resolve(args);
bool serveHeadRequested = SampleArgs.HasFlag(args, "--serve-head");
string defaultModelDir = embedderName.ToLowerInvariant() switch
{
    "embeddinggemma2" or "embeddinggemma" or "gemma" => Path.Combine(repoRoot, "samples", "data", "embeddinggemma2"),
    "minilm" => Path.Combine(repoRoot, "samples", "data", "minilm"),
    "hash" => Path.Combine(repoRoot, "samples", "data", "minilm"),
    _ => throw new ArgumentException($"Unknown embedder '{embedderName}'. Use --embedder embeddinggemma2|minilm|hash.")
};
string modelDir = SampleArgs.Get(args, "--model-dir") ?? defaultModelDir;

if (embedderName.Equals("minilm", StringComparison.OrdinalIgnoreCase))
{
    if (!Directory.Exists(modelDir) || !File.Exists(Path.Combine(modelDir, "model.safetensors")))
        throw new DirectoryNotFoundException($"MiniLM weights not found at: {modelDir}. NivaraVdm does not fall back to hash; provide --model-dir with local MiniLM weights or use --embedder hash explicitly.");
}

if (embedderName.Equals("embeddinggemma2", StringComparison.OrdinalIgnoreCase) ||
    embedderName.Equals("embeddinggemma", StringComparison.OrdinalIgnoreCase) ||
    embedderName.Equals("gemma", StringComparison.OrdinalIgnoreCase))
{
    if (!Directory.Exists(modelDir) || !File.Exists(Path.Combine(modelDir, "model.safetensors")))
        throw new DirectoryNotFoundException($"EmbeddingGemma-2 weights not found at: {modelDir}. NivaraVdm does not fall back to hash; download with: hf download google/embeddinggemma-2 --local-dir \"{modelDir}\" or use --embedder hash explicitly.");
}

var totalSw = Stopwatch.StartNew();

var loadSw = Stopwatch.StartNew();
using IEmbeddingGenerator<string, Embedding<float>> generator = CreateEmbedder(embedderName, modelDir);
int dimensions = GetGeneratorDimension(generator, embedderName);
loadSw.Stop();
Console.WriteLine($"Embedder: {DescribeEmbedder(embedderName)}  dims={dimensions}  modelDir={modelDir}");
Console.WriteLine($"  load: {loadSw.ElapsedMilliseconds} ms\n");

bool useSilk = SampleArgs.HasFlag(args, "--silk");
using SilkRuntime? silkRuntime = useSilk ? new SilkRuntime(enableQueueProfiling: false) : null;
if (silkRuntime is not null)
    Console.WriteLine($"Silk/OpenCL ({silkRuntime.DeviceName}): SpaceOps and both VDM heads. No CPU fallback.\n");

async Task RunBenchmarkAsync(IEmbeddingGenerator<string, Embedding<float>> embedder, int dims, string[] opts, (string key, string option, double outcome, string text)[] seedCases, string q, int warmup, int iters)
{
    var store = await BuildStoreAsync(embedder, dims, opts, seedCases);
    async Task RunOnceAsync()
    {
        var examples = new List<LabeledExample>(seedCases.Length);
        foreach (var s in seedCases)
        {
            var emb = await store.EmbedAsync(s.text);
            examples.Add(new LabeledExample(emb, s.option));
        }
        using var head = DemoLinearHead.Create(silkRuntime, dims, opts, HeadWeightSeed);
        _ = head.Train(examples, epochs: 300);
        var qEmb = await store.EmbedAsync(q);
        _ = head.Predict(qEmb);
    }

    for (int i = 0; i < warmup; i++) await RunOnceAsync();
    var samples = new List<double>(iters);
    for (int i = 0; i < iters; i++)
    {
        var sw = Stopwatch.StartNew();
        await RunOnceAsync();
        sw.Stop();
        samples.Add(sw.Elapsed.TotalMilliseconds);
    }
    samples.Sort();
    double median = samples[samples.Count / 2];
    double mean = samples.Average();
    Console.WriteLine("=== NivaraVdm benchmark ===");
    Console.WriteLine("workload: embed 9 labeled cases + train linear head (300 epochs, lr=0.05, weightSeed=1, Adam, CE, uncalibrated) + embed query + predict");
    Console.WriteLine($"embedder={DescribeEmbedder(embedderName)} dims={dims} warmup={warmup} iters={iters}");
    Console.WriteLine($"median={median:F3} ms  mean={mean:F3} ms  min={samples[0]:F3} ms  max={samples[^1]:F3} ms");
}

if (SampleArgs.HasFlag(args, "--benchmark"))
{
    int warmup = SampleArgs.GetInt(args, "--warmup", 3);
    int iters = SampleArgs.GetInt(args, "--iters", 10);
    await RunBenchmarkAsync(generator, dimensions, options, seeds, query, warmup, iters);
    totalSw.Stop();
    Console.WriteLine($"total={totalSw.ElapsedMilliseconds} ms");
    return;
}

Console.WriteLine("=== Demo ===");
var demoSw = Stopwatch.StartNew();
var store = await BuildStoreAsync(generator, dimensions, options, seeds);
demoSw.Stop();
Console.WriteLine($"  store/index ({seeds.Length} seeds): {demoSw.ElapsedMilliseconds} ms");
Console.WriteLine($"Query: \"{query}\"");
var querySw = Stopwatch.StartNew();
var queryEmbedding = await store.EmbedAsync(query);
var embedQueryMs = querySw.ElapsedMilliseconds;
var nearest = await store.DecideNearestOutcomeAsync(queryEmbedding, options, k: 3, minSupport: 1);
var decideMs = querySw.ElapsedMilliseconds;
PrintNearestOutcome(nearest);

if (SampleArgs.HasFlag(args, "--space-ops"))
{
    Console.WriteLine("\n=== Space operations (no head/training) ===");
    var seedVectors = new ReadOnlyMemory<float>[seeds.Length];
    var seedLabelIndices = new int[seeds.Length];
    for (int i = 0; i < seeds.Length; i++)
    {
        seedVectors[i] = await store.EmbedAsync(seeds[i].text);
        seedLabelIndices[i] = Array.IndexOf(options, seeds[i].option);
    }

    var nearestReference = SpaceOps.NearestReference(queryEmbedding.Span, seedLabelIndices, seedVectors, options);
    Console.WriteLine($"nearest reference: {nearestReference.Label} (margin {nearestReference.Margin:F4}) — {nearestReference.Semantics}");

    var outlierResult = silkRuntime is null
        ? SpaceOps.KnnOutlierScores(seedVectors, k: 2)
        : SilkSpaceOps.KnnOutlierScores(silkRuntime, seedVectors, k: 2);
    Console.WriteLine($"k-NN outlier scores (k=2): {string.Join(", ", outlierResult.Scores.Select(v => v.ToString("F3")))}");

    var membership = silkRuntime is null
        ? SpaceOps.MembershipByKnnDistance(queryEmbedding.Span, seedVectors)
        : SilkSpaceOps.MembershipByKnnDistance(silkRuntime, queryEmbedding.Span, seedVectors);
    Console.WriteLine($"membership: {membership.IsMember} (distance {membership.Distance:F4}, cutoff {membership.ReferenceCutoff:F4}) — {membership.Semantics}");

    var accountVectors = seedVectors.Where((_, i) => seedLabelIndices[i] == 0).ToArray();
    var billingVectors = seedVectors.Where((_, i) => seedLabelIndices[i] == 1).ToArray();
    var shift = silkRuntime is null
        ? SpaceOps.PopulationShiftRbfMmd(accountVectors, billingVectors, permutations: 99)
        : SilkSpaceOps.PopulationShiftRbfMmd(silkRuntime, accountVectors, billingVectors, permutations: 99);
    Console.WriteLine($"population shift: shifted={shift.Shifted} p={shift.PValue:F4} effect={shift.EffectSize:F4} — {shift.Semantics}");

    totalSw.Stop();
    Console.WriteLine($"--space-ops: demo complete. total={totalSw.ElapsedMilliseconds} ms backend={(silkRuntime is null ? "cpu" : "silk")}");
    return;
}

if (SampleArgs.HasFlag(args, "--space-ops-tools"))
{
    Console.WriteLine("\n=== Space operations as MEAI agent tools ===");
    var tools = SpaceOpsAIFunctions.CreateAll(silkRuntime);
    ChatOptions chatOptions = new() { Tools = [.. tools] };
    Console.WriteLine($"Registered {chatOptions.Tools!.Count} AIFunction tools for IChatClient (backend={(silkRuntime is null ? "cpu" : "silk")}):");
    foreach (var tool in tools)
        Console.WriteLine($"  - {tool.Name}: {tool.Description}");

    var seedVectors = new ReadOnlyMemory<float>[seeds.Length];
    var seedLabelIndices = new int[seeds.Length];
    for (int i = 0; i < seeds.Length; i++)
    {
        seedVectors[i] = await store.EmbedAsync(seeds[i].text);
        seedLabelIndices[i] = Array.IndexOf(options, seeds[i].option);
    }

    var referencesFlat = new float[seedVectors.Length * dimensions];
    for (int i = 0; i < seedVectors.Length; i++)
        seedVectors[i].Span.CopyTo(referencesFlat.AsSpan(i * dimensions, dimensions));

    var nearestTool = tools.Single(t => t.Name == SpaceOpsAIFunctions.NearestReferenceToolName);
    var toolArguments = new AIFunctionArguments
    {
        ["query"] = System.Text.Json.JsonSerializer.SerializeToElement(queryEmbedding.ToArray()),
        ["referenceLabelIndices"] = System.Text.Json.JsonSerializer.SerializeToElement(seedLabelIndices),
        ["referencesFlat"] = System.Text.Json.JsonSerializer.SerializeToElement(referencesFlat),
        ["labels"] = System.Text.Json.JsonSerializer.SerializeToElement(options)
    };
    var toolResult = await nearestTool.InvokeAsync(toolArguments);
    Console.WriteLine($"Agent call {nearestTool.Name} -> {toolResult}");

    var outlierTool = tools.Single(t => t.Name == SpaceOpsAIFunctions.KnnOutlierScoresToolName);
    var outlierResult = await outlierTool.InvokeAsync(new AIFunctionArguments
    {
        ["vectorsFlat"] = System.Text.Json.JsonSerializer.SerializeToElement(referencesFlat),
        ["dimensions"] = dimensions,
        ["k"] = 2
    });
    Console.WriteLine($"Agent call {outlierTool.Name} -> {outlierResult}");

    var centroidTool = tools.Single(t => t.Name == SpaceOpsAIFunctions.LeaveOneOutCentroidDistancesToolName);
    var centroidResult = await centroidTool.InvokeAsync(new AIFunctionArguments
    {
        ["vectorsFlat"] = System.Text.Json.JsonSerializer.SerializeToElement(referencesFlat),
        ["dimensions"] = dimensions
    });
    Console.WriteLine($"Agent call {centroidTool.Name} -> {centroidResult}");

    var membershipTool = tools.Single(t => t.Name == SpaceOpsAIFunctions.MembershipToolName);
    var membershipResult = await membershipTool.InvokeAsync(new AIFunctionArguments
    {
        ["candidate"] = System.Text.Json.JsonSerializer.SerializeToElement(queryEmbedding.ToArray()),
        ["membersFlat"] = System.Text.Json.JsonSerializer.SerializeToElement(referencesFlat),
        ["k"] = 0,
        ["quantile"] = 0.95
    });
    Console.WriteLine($"Agent call {membershipTool.Name} -> {membershipResult}");

    var accountVectors = seedVectors.Where((_, i) => seedLabelIndices[i] == 0).ToArray();
    var billingVectors = seedVectors.Where((_, i) => seedLabelIndices[i] == 1).ToArray();
    var accountFlat = new float[accountVectors.Length * dimensions];
    for (int i = 0; i < accountVectors.Length; i++)
        accountVectors[i].Span.CopyTo(accountFlat.AsSpan(i * dimensions, dimensions));
    var billingFlat = new float[billingVectors.Length * dimensions];
    for (int i = 0; i < billingVectors.Length; i++)
        billingVectors[i].Span.CopyTo(billingFlat.AsSpan(i * dimensions, dimensions));

    var populationShiftTool = tools.Single(t => t.Name == SpaceOpsAIFunctions.PopulationShiftToolName);
    var populationShiftResult = await populationShiftTool.InvokeAsync(new AIFunctionArguments
    {
        ["aFlat"] = System.Text.Json.JsonSerializer.SerializeToElement(accountFlat),
        ["bFlat"] = System.Text.Json.JsonSerializer.SerializeToElement(billingFlat),
        ["dimensions"] = dimensions,
        ["permutations"] = 99,
        ["seed"] = 42,
        ["alpha"] = 0.05
    });
    Console.WriteLine($"Agent call {populationShiftTool.Name} -> {populationShiftResult}");

    var compareTool = tools.Single(t => t.Name == SpaceOpsAIFunctions.CompareChoiceLogitsToolName);
    var compareResult = await compareTool.InvokeAsync(new AIFunctionArguments
    {
        ["baseOptions"] = System.Text.Json.JsonSerializer.SerializeToElement(options),
        ["baseLogitsFlat"] = System.Text.Json.JsonSerializer.SerializeToElement(new double[] { 0.1, 0.9, 0.2, -0.1 }),
        ["variantOptions"] = System.Text.Json.JsonSerializer.SerializeToElement(options),
        ["variantLogitsFlat"] = System.Text.Json.JsonSerializer.SerializeToElement(new double[] { 0.2, 0.8, 0.1, -0.1 }),
        ["rowCount"] = 1
    });
    Console.WriteLine($"Agent call {compareTool.Name} -> {compareResult}");

    totalSw.Stop();
    Console.WriteLine($"--space-ops-tools: demo complete. total={totalSw.ElapsedMilliseconds} ms");
    return;
}

if (SampleArgs.HasFlag(args, "--decision-log"))
{
    Console.WriteLine("\n=== Decision log (batch nearest-outcome, epsilon metadata, ranking) ===");
    const double epsilon = 0.2;
    const int randomSeed = 14;
    var policy = new NearestOutcomeDecisionOptions
    {
        Epsilon = epsilon,
        Random = new Random(randomSeed)
    };
    string[] states =
    [
        "I was billed twice and need a refund",
        "package not delivered tracking stuck",
        "I cannot sign in to my account password reset"
    ];
    var decisions = await store.DecideNearestOutcomeBatchAsync(states, options, k: 3, minSupport: 1, goal: "maximize", policy);
    for (int i = 0; i < decisions.Count; i++)
    {
        var log = OutcomeDecisionLog.FromDecision($"state-{i}", decisions[i]);
        Console.WriteLine($"decision-log state={log.StateId} answer={log.Answer} action={log.Action ?? "null"} propensity={FormatPropensity(log.ActionProbability)} exploratory={log.Exploratory} evidence={FormatEvidence(log, options)}");
    }

    var ranking = VdmRanking.RankCandidates(["ship-3", "bill-3", "acct-3"], [0.4, 0.9, 0.9]);
    Console.WriteLine($"decision-log ranking: {string.Join(", ", ranking.Candidates.Select(c => $"{c.CandidateId}:{c.Score:F1}"))} | {ranking.Semantics}");
    totalSw.Stop();
    Console.WriteLine($"--decision-log: demo complete. total={totalSw.ElapsedMilliseconds} ms epsilon={epsilon.ToString("F1", System.Globalization.CultureInfo.InvariantCulture)} seed={randomSeed}");
    return;
}

if (SampleArgs.HasFlag(args, "--choice-heads"))
{
    await ChoiceHeadDemo.RunAsync(store, dimensions, options, seeds, query, silkRuntime);
    totalSw.Stop();
    Console.WriteLine($"--choice-heads: demo complete. total={totalSw.ElapsedMilliseconds} ms");
    return;
}

if (SampleArgs.HasFlag(args, "--org"))
{
    await OrgDecisionDemo.RunAsync(store, dimensions);
    totalSw.Stop();
    Console.WriteLine($"--org: demo complete. total={totalSw.ElapsedMilliseconds} ms");
    return;
}

if (serveHeadRequested && SampleArgs.HasFlag(args, "--no-serve"))
{
    await ServeHeadDemo.PrintPreviewAsync(store, dimensions, options, seeds, query, silkRuntime, serveHeadName);
    totalSw.Stop();
    Console.WriteLine($"--serve-head: demo complete. total={totalSw.ElapsedMilliseconds} ms");
    return;
}

var trainSeeds = seeds.Where(s => s.key is not ("acct-3" or "bill-3" or "ship-3")).ToArray();
var heldOutSeeds = seeds.Where(s => s.key is "acct-3" or "bill-3" or "ship-3").ToArray();
var trainSw = Stopwatch.StartNew();
using var head = await TrainHeadAsync(store, dimensions, options, trainSeeds, HeadWeightSeed, "served head", silkRuntime, abstentionThreshold: AbstentionFloor);
trainSw.Stop();
Console.WriteLine($"  train head: {trainSw.ElapsedMilliseconds} ms");

var heldOut = await ToLabeledAsync(store, heldOutSeeds);
var calibration = head.CalibrateTemperature(heldOut, apply: true);
PrintCalibration(calibration, head.IsCalibrated);
var selection = head.SelectAbstentionThreshold(heldOut, minCoverage: 1.0 / heldOut.Count, apply: false);
if (selection.Found && selection.Threshold is > 0)
    selection = head.SelectAbstentionThreshold(heldOut, minCoverage: 1.0 / heldOut.Count, apply: true);
PrintThresholdSelection(selection, head.AbstentionThreshold);
PrintCalibrationDiagnostics(head.EvaluateCalibration(heldOut));

var predictSw = Stopwatch.StartNew();
var decision = head.Predict(queryEmbedding);
predictSw.Stop();
PrintHeadDecision(decision, serveHeadName == "linear"
    ? "Served head decision (held-out calibrated; this head serves /v1/systemone):"
    : $"Linear demo head (held-out calibrated; /v1/systemone serves --serve-head {serveHeadName}):");
Console.WriteLine(serveHeadName == "linear"
    ? "Held-out decisions (same served head):"
    : "Held-out decisions (linear demo head, not the endpoint head):");
foreach (var s in heldOutSeeds)
    PrintHeadDecisionLine(s.key, head.Predict(await store.EmbedAsync(s.text)));
Console.WriteLine();

using (var noneHead = await TrainHeadAsync(store, dimensions, options, trainSeeds, HeadWeightSeed, "with-none head", silkRuntime, includeNone: true, abstentionThreshold: 1.0))
{
    Console.WriteLine("With-none resolution (not served; threshold 1.0 forces a refusal):");
    PrintHeadDecision(noneHead.Predict(queryEmbedding), "With-none head decision:");
}

if (silkRuntime is not null)
{
    var cosine = new SilkVdmCosineAbstentionChoiceHead(silkRuntime, dimensions);
    var optionEmbeddings = new ReadOnlyMemory<float>[options.Length];
    for (int i = 0; i < options.Length; i++)
        optionEmbeddings[i] = await store.EmbedAsync(options[i]);
    var cosineDecision = cosine.Score(queryEmbedding, queryEmbedding, optionEmbeddings, options);
    PrintHeadDecision(cosineDecision, serveHeadName == "cosine"
        ? "Cosine-abstention head (Silk/OpenCL, heuristic; this head serves /v1/systemone):"
        : "Cosine-abstention head (Silk/OpenCL, heuristic, not served):");
}

Console.WriteLine($"  timing: queryEmbed={embedQueryMs} ms  decide={decideMs - embedQueryMs} ms  predict={predictSw.ElapsedMilliseconds} ms");

if (SampleArgs.HasFlag(args, "--no-serve"))
{
    totalSw.Stop();
    Console.WriteLine($"--no-serve: demo complete. total={totalSw.ElapsedMilliseconds} ms");
    return;
}

// Serve with the same embedder. Omitted --serve-head keeps the calibrated linear head.
Console.WriteLine($"Serving decision endpoint using: {DescribeEmbedder(embedderName)} head={serveHeadName}");
var serveStore = store;
IVdmChoiceHead serveHead = await ServeHeadDemo.CreateEndpointHeadAsync(
    serveStore, dimensions, options, trainSeeds, silkRuntime, serveHeadName, head);
var decisionClient = new VdmDecisionClient(serveStore, serveHead)
{
    NearestK = 3,
    MinSupport = 1,
    Goal = "maximize"
};

var builder = WebApplication.CreateBuilder(args);
builder.Services.AddSingleton(serveStore);
builder.Services.AddSingleton(serveHead);
builder.Services.AddSingleton(decisionClient);
var app = builder.Build();
app.MapGet("/", () => Results.Ok(new { name = "NivaraVdm", endpoint = "POST /v1/systemone", model = "nivara-vdm", embedder = DescribeEmbedder(embedderName) }));
app.MapPost("/v1/systemone", async (HttpRequest http) =>
{
    using var doc = await System.Text.Json.JsonDocument.ParseAsync(http.Body);
    var root = doc.RootElement;
    string stateText = root.TryGetProperty("state", out var stateEl)
        ? (stateEl.ValueKind == System.Text.Json.JsonValueKind.String ? stateEl.GetString() ?? string.Empty : stateEl.ToString())
        : string.Empty;
    string model = root.TryGetProperty("model", out var modelEl) && modelEl.ValueKind == System.Text.Json.JsonValueKind.String
        ? modelEl.GetString() ?? "nivara-vdm"
        : "nivara-vdm";

    var meaiQuestions = new List<DecisionQuestion>();
    var wireAnswers = new Dictionary<string, object?>(StringComparer.Ordinal);

    if (root.TryGetProperty("questions", out var questionsEl) && questionsEl.ValueKind == System.Text.Json.JsonValueKind.Object)
    {
        foreach (var q in questionsEl.EnumerateObject())
        {
            string qType = q.Value.TryGetProperty("type", out var t) && t.ValueKind == System.Text.Json.JsonValueKind.String ? t.GetString() ?? "choice" : "choice";
            string instructions = q.Value.TryGetProperty("instructions", out var inst) && inst.ValueKind == System.Text.Json.JsonValueKind.String
                ? inst.GetString() ?? string.Empty
                : string.Empty;

            switch (qType.ToLowerInvariant())
            {
                case "choice":
                    {
                        var candidates = new List<DecisionCandidate>();
                        if (q.Value.TryGetProperty("criteria", out var criteria) && criteria.ValueKind == System.Text.Json.JsonValueKind.Object)
                        {
                            foreach (var c in criteria.EnumerateObject())
                            {
                                if (string.Equals(c.Name, "no_match", StringComparison.OrdinalIgnoreCase))
                                    continue;
                                string description = c.Value.ValueKind == System.Text.Json.JsonValueKind.String ? c.Value.GetString() ?? c.Name : c.Name;
                                candidates.Add(new DecisionCandidate(c.Name, description));
                            }
                        }
                        if (candidates.Count == 0)
                            candidates = options.Select(o => new DecisionCandidate(o, o)).ToList();

                        meaiQuestions.Add(new ChoiceDecisionQuestion(q.Name, candidates, instructions));
                        break;
                    }
                case "noul":
                case "binary":
                    {
                        string trueDesc = q.Value.TryGetProperty("criterion_true", out var ct) && ct.ValueKind == System.Text.Json.JsonValueKind.String ? ct.GetString() ?? "true" : "true";
                        string falseDesc = q.Value.TryGetProperty("criterion_false", out var cf) && cf.ValueKind == System.Text.Json.JsonValueKind.String ? cf.GetString() ?? "false" : "false";
                        meaiQuestions.Add(new BinaryDecisionQuestion(q.Name, instructions, trueDesc, falseDesc));
                        break;
                    }
                case "score":
                    {
                        var levels = new List<DecisionScoreLevel>();
                        if (q.Value.TryGetProperty("criteria", out var criteria) && criteria.ValueKind == System.Text.Json.JsonValueKind.Array)
                        {
                            foreach (var level in criteria.EnumerateArray())
                            {
                                string name = level.TryGetProperty("name", out var n) && n.ValueKind == System.Text.Json.JsonValueKind.String ? n.GetString() ?? string.Empty : string.Empty;
                                string desc = level.TryGetProperty("description", out var d) && d.ValueKind == System.Text.Json.JsonValueKind.String ? d.GetString() ?? name : name;
                                if (!string.IsNullOrWhiteSpace(name))
                                    levels.Add(new DecisionScoreLevel(name, desc));
                            }
                        }
                        meaiQuestions.Add(new ScoreDecisionQuestion(q.Name, levels, instructions));
                        break;
                    }
                default:
                    wireAnswers[q.Name] = new { type = qType, error = "unsupported question type in this sample" };
                    break;
            }
        }
    }

    string responseModel = model;
    if (meaiQuestions.Count > 0)
    {
        var request = new DecisionRequest(meaiQuestions)
        {
            State = System.Text.Json.JsonSerializer.SerializeToElement(stateText)
        };

        var response = await decisionClient.GetDecisionAsync(request, cancellationToken: http.HttpContext.RequestAborted);
        responseModel = response.ModelId ?? model;
        foreach (var answer in response.Answers)
            wireAnswers[answer.QuestionId] = VdmSystemOneWire.Map(answer);
    }

    return Results.Json(new { model = responseModel, answers = wireAnswers });
});

totalSw.Stop();
Console.WriteLine($"total before serve: {totalSw.ElapsedMilliseconds} ms");
Console.WriteLine("Decision endpoint: POST http://localhost:5080/v1/systemone (Ctrl+C to stop).");
app.Urls.Add("http://localhost:5080");
app.Run();

static IEmbeddingGenerator<string, Embedding<float>> CreateEmbedder(string name, string modelDir)
{
    return name.ToLowerInvariant() switch
    {
        "minilm" => MiniLMEmbedder.CreateGenerator(modelDir, useSilk: true),
        "embeddinggemma2" or "embeddinggemma" or "gemma" => EmbeddingGemma2Embedder.CreateGenerator(modelDir, useSilk: true),
        "hash" => new HashEmbeddingGenerator(),
        _ => throw new ArgumentException($"Unknown embedder '{name}'. Use --embedder minilm|embeddinggemma2|hash.")
    };
}

static int GetGeneratorDimension(IEmbeddingGenerator<string, Embedding<float>> generator, string name)
{
    if (generator is Nivara.AI.NivaraEmbeddingGenerator<string> nivara)
        return nivara.EmbeddingDimension;
    if (name.Equals("hash", StringComparison.OrdinalIgnoreCase))
        return 384;
    // Probe once.
    var emb = generator.GenerateAsync(["probe"]).GetAwaiter().GetResult();
    return emb[0].Vector.Length;
}

static string DescribeEmbedder(string name) => name.ToLowerInvariant() switch
{
    "minilm" => "MiniLM (Silk/OpenCL, Nivara)",
    "embeddinggemma2" or "embeddinggemma" or "gemma" => "EmbeddingGemma-2-270m text (Silk/OpenCL, Nivara)",
    "hash" => "HashEmbeddingGenerator (deterministic, no weights)",
    _ => name
};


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

static async Task<List<LabeledExample>> ToLabeledAsync(OutcomeStore store, (string key, string option, double outcome, string text)[] seeds)
{
    var examples = new List<LabeledExample>(seeds.Length);
    foreach (var s in seeds)
        examples.Add(new LabeledExample(await store.EmbedAsync(s.text), s.option));
    return examples;
}

static async Task<DemoLinearHead> TrainHeadAsync(
    OutcomeStore store,
    int dimensions,
    string[] options,
    (string key, string option, double outcome, string text)[] seeds,
    int weightSeed,
    string label,
    SilkRuntime? silkRuntime,
    bool includeNone = false,
    double? abstentionThreshold = null)
{
    var head = DemoLinearHead.Create(silkRuntime, dimensions, options, weightSeed, includeNone, abstentionThreshold);
    var summary = head.Train(await ToLabeledAsync(store, seeds), epochs: 300);
    Console.WriteLine($"  {label}: epochs={summary.Epochs} examples={summary.ExampleCount} finalLoss={summary.FinalLoss:F6} weightSeed={weightSeed} backend={(silkRuntime is null ? "cpu" : "silk")}");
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
    Console.WriteLine($"  answer: {decision.Answer}  goal={decision.Goal}  k={decision.K}  minSupport={decision.MinSupport} distance={decision.DistanceMetric}");
    foreach (var (option, summary) in decision.Options)
        Console.WriteLine($"  - {option}: mean={summary.MeanOutcome?.ToString("F3") ?? "null"} count={summary.Count} spread={summary.Spread?.ToString("F3") ?? "null"} meanDistance={summary.MeanDistance?.ToString("F3") ?? "null"} evidence=[{string.Join(", ", summary.EvidenceIds)}]");
    Console.WriteLine();
}

static void PrintCalibration(VdmTemperatureCalibration calibration, bool calibrated)
{
    Console.WriteLine("Temperature calibration (held-out acct-3/bill-3/ship-3, applied to the served head):");
    Console.WriteLine($"  T={calibration.Temperature:F6}  examples={calibration.ExampleCount}  nll={calibration.NegativeLogLikelihood:F6}  baselineNll={calibration.BaselineNegativeLogLikelihood:F6}  applied={calibration.Applied}  calibrated={calibrated}");
    Console.WriteLine();
}

static void PrintCalibrationDiagnostics(VdmCalibrationDiagnostics diagnostics)
{
    Console.WriteLine("Held-out calibration diagnostics (not a certification; Calibrated is unchanged):");
    Console.WriteLine($"  examples={diagnostics.ExampleCount}  answered={diagnostics.AnsweredCount}  coverage={diagnostics.Coverage:F3}  answeredAccuracy={diagnostics.AnsweredAccuracy:F3}  ece={diagnostics.ExpectedCalibrationError:F6}  brier={diagnostics.BrierScore:F6}  meanNll={diagnostics.MeanNegativeLogLikelihood:F6}");
    foreach (var bin in diagnostics.Bins)
    {
        if (bin.Count == 0)
            continue;
        Console.WriteLine($"  bin [{bin.RangeStart:F2}, {bin.RangeEnd:F2}] n={bin.Count}  confidence={bin.AverageConfidence:F3}  accuracy={bin.Accuracy:F3}");
    }
    Console.WriteLine();
}

static void PrintThresholdSelection(VdmThresholdSelection selection, double? activeThreshold)
{
    Console.WriteLine("Abstention threshold (held-out min coverage 1/3; floor 0.5 if the selection is missing or 0):");
    Console.WriteLine($"  found={selection.Found}  applied={selection.Applied}  selected={FormatThreshold(selection.Threshold)}  coverage={selection.Coverage:F3}  answeredAccuracy={selection.AnsweredAccuracy:F3}  active={FormatThreshold(activeThreshold)}");
    Console.WriteLine();
}

static void PrintHeadDecision(VdmChoiceDecision decision, string label)
{
    Console.WriteLine(label);
    PrintHeadDecisionLine("choice", decision);
    foreach (var (option, p) in decision.Probabilities)
        Console.WriteLine($"  - {option}: p={p:F3}");
    Console.WriteLine();
}

static void PrintHeadDecisionLine(string key, VdmChoiceDecision decision)
{
    Console.WriteLine($"  {key}: {decision.Choice}  confidence={decision.Confidence:F3}  abstained={decision.Abstained}  calibrated={decision.Calibrated}  noneP={decision.NoneProbability:F3}  threshold={FormatThreshold(decision.AbstentionThreshold)}");
}

static string FormatThreshold(double? threshold) => threshold?.ToString("F3") ?? "null";

static string FormatPropensity(double? propensity) =>
    propensity?.ToString("G17", System.Globalization.CultureInfo.InvariantCulture) ?? "null";

static string FormatEvidence(OutcomeDecisionLog log, IReadOnlyList<string> optionOrder)
{
    var parts = new string[optionOrder.Count];
    for (int i = 0; i < optionOrder.Count; i++)
    {
        string option = optionOrder[i];
        log.EvidenceIdsByOption.TryGetValue(option, out var ids);
        parts[i] = $"{option}:[{string.Join(", ", ids ?? [])}]";
    }

    return string.Join(";", parts);
}

sealed class DemoLinearHead : IVdmIdentifiedChoiceHead, IDisposable
{
    readonly VdmLinearChoiceHead? cpu;
    readonly SilkVdmLinearChoiceHead? silk;

    DemoLinearHead(VdmLinearChoiceHead cpu) => this.cpu = cpu;

    DemoLinearHead(SilkVdmLinearChoiceHead silk) => this.silk = silk;

    public static DemoLinearHead Create(
        SilkRuntime? runtime,
        int dimensions,
        IReadOnlyList<string> options,
        int weightSeed,
        bool includeNone = false,
        double? abstentionThreshold = null)
    {
        if (runtime is null)
        {
            return new DemoLinearHead(new VdmLinearChoiceHead(
                dimensions,
                options,
                weightSeed: weightSeed,
                learningRate: 0.05f,
                includeNone: includeNone,
                abstentionThreshold: abstentionThreshold));
        }

        return new DemoLinearHead(new SilkVdmLinearChoiceHead(
            runtime,
            dimensions,
            options,
            weightSeed,
            learningRate: 0.05f,
            includeNone: includeNone,
            abstentionThreshold: abstentionThreshold));
    }

    public string HeadId => silk is null ? cpu!.HeadId : silk.HeadId;

    public bool IsCalibrated => silk?.IsCalibrated ?? cpu!.IsCalibrated;

    public double? AbstentionThreshold => silk?.AbstentionThreshold ?? cpu!.AbstentionThreshold;

    public TrainingSummary Train(IReadOnlyList<LabeledExample> examples, int epochs)
        => silk is null ? cpu!.Train(examples, epochs) : silk.Train(examples, epochs);

    public VdmChoiceDecision Predict(ReadOnlyMemory<float> embedding)
        => silk is null ? cpu!.Predict(embedding) : silk.Predict(embedding);

    public VdmTemperatureCalibration CalibrateTemperature(IReadOnlyList<LabeledExample> examples, bool apply = true)
        => silk is null ? cpu!.CalibrateTemperature(examples, apply) : silk.CalibrateTemperature(examples, apply);

    public VdmThresholdSelection SelectAbstentionThreshold(
        IReadOnlyList<LabeledExample> examples,
        double? minAccuracy = null,
        double? minCoverage = null,
        bool apply = false)
        => silk is null
            ? cpu!.SelectAbstentionThreshold(examples, minAccuracy, minCoverage, apply)
            : silk.SelectAbstentionThreshold(examples, minAccuracy, minCoverage, apply);

    public VdmCalibrationDiagnostics EvaluateCalibration(IReadOnlyList<LabeledExample> examples, int binCount = 10)
        => silk is null ? cpu!.EvaluateCalibration(examples, binCount) : silk.EvaluateCalibration(examples, binCount);

    public ValueTask<VdmChoiceDecision?> DecideAsync(VdmChoiceContext context, CancellationToken cancellationToken = default)
        => silk is null
            ? ((IVdmChoiceHead)cpu!).DecideAsync(context, cancellationToken)
            : silk.DecideAsync(context, cancellationToken);

    public void Dispose()
    {
        silk?.Dispose();
        cpu?.Dispose();
    }
}


