using Microsoft.Extensions.AI;
using Nivara.AI;
using Nivara.Samples;
using Nivara.Silk;
using System.Text.Json;

static class ServeHeadDemo
{
    public static readonly string[] Allowed = ["linear", "cosine", "keyword", "learned"];
    const int PreviewEpochs = 80;
    const int PreviewWeightSeed = 1;
    const float PreviewLearningRate = 0.05f;

    public static string Resolve(string[] args)
    {
        if (!SampleArgs.HasFlag(args, "--serve-head"))
            return "linear";

        string? value = SampleArgs.Get(args, "--serve-head");
        if (string.IsNullOrWhiteSpace(value) || value.StartsWith('-'))
            throw new ArgumentException($"Missing value for --serve-head. Allowed: {string.Join(", ", Allowed)}.");
        if (!Allowed.Any(name => name.Equals(value, StringComparison.OrdinalIgnoreCase)))
            throw new ArgumentException($"Unknown --serve-head value '{value}'. Allowed: {string.Join(", ", Allowed)}.");
        return value.ToLowerInvariant();
    }

    public static async Task PrintPreviewAsync(
        OutcomeStore store,
        int dimensions,
        IReadOnlyList<string> options,
        (string key, string option, double outcome, string text)[] seeds,
        string query,
        SilkRuntime? silkRuntime,
        string serveHeadName)
    {
        using var client = await CreatePreviewClientAsync(store, dimensions, options, seeds, silkRuntime, serveHeadName);
        DecisionRequest request = serveHeadName is "cosine" or "keyword"
            ? OverlapRequest()
            : LearnedRequest(query);
        var response = await client.GetDecisionAsync(request);
        Console.WriteLine($"serve-head {serveHeadName}: {ChoiceHeadDemo.FormatAnswer(response.Answers[0])}");
    }

    public static async Task<IVdmChoiceHead> CreateEndpointHeadAsync(
        OutcomeStore store,
        int dimensions,
        IReadOnlyList<string> options,
        (string key, string option, double outcome, string text)[] trainSeeds,
        SilkRuntime? silkRuntime,
        string serveHeadName,
        IVdmChoiceHead linearHead)
    {
        if (serveHeadName == "linear")
            return linearHead;
        if (serveHeadName == "cosine")
            return Cosine(dimensions, silkRuntime);
        if (serveHeadName == "keyword")
            return new KeywordMarginChoiceHead();
        if (serveHeadName == "learned")
            return await TrainLearnedAsync(store, dimensions, options, trainSeeds);

        throw new ArgumentException($"Unknown --serve-head value '{serveHeadName}'. Allowed: {string.Join(", ", Allowed)}.");
    }

    static async Task<VdmDecisionClient> CreatePreviewClientAsync(
        OutcomeStore store,
        int dimensions,
        IReadOnlyList<string> options,
        (string key, string option, double outcome, string text)[] seeds,
        SilkRuntime? silkRuntime,
        string serveHeadName)
    {
        IVdmChoiceHead head = serveHeadName switch
        {
            "cosine" => Cosine(dimensions, silkRuntime),
            "keyword" => new KeywordMarginChoiceHead(),
            "learned" => await TrainLearnedAsync(store, dimensions, options, TrainSeeds(seeds)),
            "linear" => await TrainLinearPreviewAsync(store, dimensions, options, TrainSeeds(seeds)),
            _ => throw new ArgumentException($"Unknown --serve-head value '{serveHeadName}'. Allowed: {string.Join(", ", Allowed)}.")
        };
        return new VdmDecisionClient(store, head) { NearestK = 3, MinSupport = 1, Goal = "maximize" };
    }

    static IVdmChoiceHead Cosine(int dimensions, SilkRuntime? silkRuntime) =>
        silkRuntime is null
            ? VdmCosineAbstentionChoiceHead.Heuristic(dimensions)
            : new SilkVdmCosineAbstentionChoiceHead(silkRuntime, dimensions);

    static async Task<SampleLearnedChoiceHead> TrainLearnedAsync(
        OutcomeStore store,
        int dimensions,
        IReadOnlyList<string> options,
        (string key, string option, double outcome, string text)[] trainSeeds)
    {
        var head = new SampleLearnedChoiceHead(dimensions, options, PreviewWeightSeed, PreviewLearningRate);
        var examples = new List<LabeledExample>(trainSeeds.Length);
        foreach (var seed in trainSeeds)
            examples.Add(new LabeledExample(await store.EmbedAsync(seed.text), seed.option));
        head.Train(examples, PreviewEpochs);
        return head;
    }

    static async Task<VdmLinearChoiceHead> TrainLinearPreviewAsync(
        OutcomeStore store,
        int dimensions,
        IReadOnlyList<string> options,
        (string key, string option, double outcome, string text)[] trainSeeds)
    {
        var head = new VdmLinearChoiceHead(dimensions, options, weightSeed: PreviewWeightSeed, learningRate: PreviewLearningRate);
        var examples = new List<LabeledExample>(trainSeeds.Length);
        foreach (var seed in trainSeeds)
            examples.Add(new LabeledExample(await store.EmbedAsync(seed.text), seed.option));
        head.Train(examples, PreviewEpochs);
        return head;
    }

    static (string key, string option, double outcome, string text)[] TrainSeeds(
        (string key, string option, double outcome, string text)[] seeds) =>
        seeds.Where(seed => seed.key is not ("acct-3" or "bill-3" or "ship-3")).ToArray();

    static DecisionRequest OverlapRequest() =>
        new([
            new ChoiceDecisionQuestion("team",
            [
                new DecisionCandidate("account", "account login password"),
                new DecisionCandidate("billing", "billing refund duplicate charge billing"),
                new DecisionCandidate("shipping", "shipping delivery tracking")
            ], "Which team should handle the refund billing issue?")
        ])
        {
            State = JsonSerializer.SerializeToElement("billing refund duplicate charge billing")
        };

    static DecisionRequest LearnedRequest(string query) =>
        new([
            new ChoiceDecisionQuestion("team",
            [
                new DecisionCandidate("account", "account"),
                new DecisionCandidate("billing", "billing"),
                new DecisionCandidate("shipping", "shipping")
            ], "Which team should handle this issue?")
        ])
        {
            State = JsonSerializer.SerializeToElement(query)
        };
}
