using Microsoft.Extensions.AI;
using Nivara.AI;
using Nivara.AutoDiff;
using Nivara.AutoDiff.Nn;
using Nivara.AutoDiff.Nn.Functional;
using Nivara.AutoDiff.Nn.Initializers;
using Nivara.AutoDiff.Optimizer;
using Nivara.AutoDiff.Utilities;
using Nivara.Silk;
using System.Globalization;
using System.Numerics.Tensors;
using System.Text.Json;

static class ChoiceHeadDemo
{
    const int LearnedEpochs = 80;
    const int LearnedWeightSeed = 1;
    const float LearnedLearningRate = 0.05f;

    public static async Task RunAsync(
        OutcomeStore store,
        int dimensions,
        IReadOnlyList<string> options,
        (string key, string option, double outcome, string text)[] seeds,
        string query,
        SilkRuntime? silkRuntime)
    {
        ArgumentNullException.ThrowIfNull(store);
        ArgumentNullException.ThrowIfNull(options);
        ArgumentNullException.ThrowIfNull(seeds);
        ArgumentNullException.ThrowIfNull(query);

        Console.WriteLine("\n=== Choice heads (pluggable IVdmChoiceHead through VdmDecisionClient) ===");
        Console.WriteLine("Hash embeddings are deterministic, not semantic. MiniLM or EmbeddingGemma is what makes the cosine choice meaningful.");
        Console.WriteLine($"cosine backend={(silkRuntime is null ? "cpu" : "silk")}  learned backend=cpu");

        await RunCosineAsync(store, dimensions, silkRuntime);
        await RunCustomAsync(store);
        await RunLearnedAsync(store, dimensions, options, seeds, query);
    }

    static async Task RunCosineAsync(OutcomeStore store, int dimensions, SilkRuntime? silkRuntime)
    {
        IVdmChoiceHead head = silkRuntime is null
            ? VdmCosineAbstentionChoiceHead.Heuristic(dimensions)
            : new SilkVdmCosineAbstentionChoiceHead(silkRuntime, dimensions);
        using var client = new VdmDecisionClient(store, head) { NearestK = 3, MinSupport = 1, Goal = "maximize" };

        await PrintAsync(client, "cosine", CosineRequest(
            "Which team should handle the refund billing issue?",
            [("account", "account login password"), ("billing", "billing refund duplicate charge billing"), ("shipping", "shipping delivery tracking")],
            "billing refund duplicate charge billing"));
        await PrintAsync(client, "cosine-missing-question", CosineRequest(
            instructions: null,
            [("account", "account"), ("billing", "billing")],
            "refund duplicate charge billing"));
        await PrintAsync(client, "cosine-none-label", CosineRequest(
            "Route the issue",
            [("no_match", "no match"), ("billing", "payments")],
            "refund duplicate charge billing"));
    }

    static async Task RunCustomAsync(OutcomeStore store)
    {
        var head = new KeywordMarginChoiceHead();
        using var client = new VdmDecisionClient(store, head) { NearestK = 3, MinSupport = 1, Goal = "maximize" };
        const string state = "billing refund duplicate charge billing";
        (string, string)[] options =
        [
            ("account", "account login password"),
            ("billing", "billing refund duplicate charge billing"),
            ("shipping", "shipping delivery tracking")
        ];

        await PrintAsync(client, "custom-decide", CosineRequest(
            "Which team should handle the refund billing issue?", options, state));
        await PrintAsync(client, "custom-defer", CosineRequest(
            "defer to nearest evidence", options, state));
        await PrintAsync(client, "custom-refuse", CosineRequest(
            "abstain when the case is ambiguous", options, state));
    }

    static async Task RunLearnedAsync(
        OutcomeStore store,
        int dimensions,
        IReadOnlyList<string> options,
        (string key, string option, double outcome, string text)[] seeds,
        string query)
    {
        var trainSeeds = seeds.Where(s => s.key is not ("acct-3" or "bill-3" or "ship-3")).ToArray();
        var examples = new List<LabeledExample>(trainSeeds.Length);
        foreach (var seed in trainSeeds)
            examples.Add(new LabeledExample(await store.EmbedAsync(seed.text), seed.option));

        using var head = new SampleLearnedChoiceHead(dimensions, options, LearnedWeightSeed, LearnedLearningRate);
        using var client = new VdmDecisionClient(store, head) { NearestK = 3, MinSupport = 1, Goal = "maximize" };
        var request = new DecisionRequest([new ChoiceDecisionQuestion("team", options.Select(o => new DecisionCandidate(o, o)).ToList(), "Which team should handle this issue?")])
        {
            State = JsonSerializer.SerializeToElement(query)
        };

        float before = head.MeanLoss(examples);
        await PrintAsync(client, "learned-before", request, before, head.Bias0);
        float after = head.Train(examples, LearnedEpochs);
        await PrintAsync(client, "learned-after", request, after, head.Bias0);
    }

    static DecisionRequest CosineRequest(string? instructions, (string id, string description)[] options, string state)
    {
        var candidates = new List<DecisionCandidate>(options.Length);
        foreach (var (id, description) in options)
            candidates.Add(new DecisionCandidate(id, description));

        ChoiceDecisionQuestion question = instructions is null
            ? new ChoiceDecisionQuestion("team", candidates)
            : new ChoiceDecisionQuestion("team", candidates, instructions);
        return new DecisionRequest([question])
        {
            State = JsonSerializer.SerializeToElement(state)
        };
    }

    static async Task PrintAsync(VdmDecisionClient client, string label, DecisionRequest request, float? loss = null, float? bias0 = null)
    {
        var response = await client.GetDecisionAsync(request);
        var answer = response.Answers[0];
        string line = $"choice-heads {label}: {FormatAnswer(answer)}";
        if (loss is not null)
            line += $" loss={loss.Value.ToString("F6", CultureInfo.InvariantCulture)}";
        if (bias0 is not null)
            line += $" bias0={bias0.Value.ToString("G9", CultureInfo.InvariantCulture)}";
        Console.WriteLine(line);
    }

    public static string FormatAnswer(DecisionAnswer answer)
    {
        if (!VdmDecisionMetadata.TryGet(answer, out var metadata) || metadata is null)
            return "metadata=missing";

        string kind = answer switch
        {
            ChoiceDecisionAnswer choice => $"answer=choice selected={choice.SelectedCandidateId}",
            UnansweredDecisionAnswer unanswered => $"answer=unanswered reason={unanswered.Reason}",
            _ => $"answer={answer.GetType().Name}"
        };
        string threshold = metadata.AbstentionThreshold?.ToString("F3", CultureInfo.InvariantCulture) ?? "-";
        return string.Create(CultureInfo.InvariantCulture,
            $"{kind} source={metadata.Source} headId={metadata.HeadId ?? "-"} calibrated={metadata.Calibrated} abstained={metadata.Abstained} none={metadata.NoneProbability:F6} confidence={metadata.Confidence:F6} fallback={metadata.FallbackReason ?? "-"} abstention={metadata.AbstentionReason ?? "-"} threshold={threshold}");
    }
}

sealed class KeywordMarginChoiceHead : IVdmIdentifiedChoiceHead
{
    public string HeadId => "keyword-margin";

    public ValueTask<VdmChoiceDecision?> DecideAsync(VdmChoiceContext context, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(context);
        cancellationToken.ThrowIfCancellationRequested();
        if (context.Options.Count == 0)
        {
            context.ReportNotApplicable(VdmDecisionMetadata.FallbackReasonInsufficientOptions);
            return new ValueTask<VdmChoiceDecision?>((VdmChoiceDecision?)null);
        }

        string instructions = ChoiceHeadDemoInstruction(context.Question);
        if (HasToken(instructions, "abstain"))
            return new ValueTask<VdmChoiceDecision?>(Abstain(context));
        if (HasToken(instructions, "defer"))
        {
            context.ReportNotApplicable(VdmDecisionMetadata.FallbackReasonNotApplicable);
            return new ValueTask<VdmChoiceDecision?>((VdmChoiceDecision?)null);
        }

        return new ValueTask<VdmChoiceDecision?>(Decide(context, instructions));
    }

    static VdmChoiceDecision Decide(VdmChoiceContext context, string instructions)
    {
        string haystack = context.StateText + " " + instructions;
        int best = 0;
        int bestScore = -1;
        for (int i = 0; i < context.Options.Count; i++)
        {
            string needle = context.Options[i].Description ?? context.Options[i].Id;
            int score = Overlap(haystack, needle);
            if (score > bestScore)
            {
                bestScore = score;
                best = i;
            }
        }

        var probabilities = new Dictionary<string, double>(context.Options.Count, StringComparer.Ordinal);
        double rest = context.Options.Count == 1 ? 0d : 0.3d / (context.Options.Count - 1);
        for (int i = 0; i < context.Options.Count; i++)
            probabilities[context.Options[i].Id] = i == best ? 0.7d : rest;

        return new VdmChoiceDecision(
            context.Options[best].Id,
            0.7d,
            probabilities,
            NoneProbability: 0d,
            Abstained: false,
            Calibrated: false);
    }

    static VdmChoiceDecision Abstain(VdmChoiceContext context)
    {
        var probabilities = new Dictionary<string, double>(context.Options.Count, StringComparer.Ordinal);
        for (int i = 0; i < context.Options.Count; i++)
            probabilities[context.Options[i].Id] = i == 0 ? 0.4d : 0.2d;

        return new VdmChoiceDecision(
            context.Options[0].Id,
            Confidence: 0.4d,
            probabilities,
            NoneProbability: 0.2d,
            Abstained: true,
            Calibrated: false,
            AbstentionThreshold: 0.9d);
    }

    static int Overlap(string haystack, string needle)
    {
        int score = 0;
        foreach (var token in needle.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries))
        {
            if (haystack.Contains(token, StringComparison.OrdinalIgnoreCase))
                score++;
        }

        return score;
    }

    static bool HasToken(string text, string token)
    {
        foreach (var part in text.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries))
        {
            if (part.Equals(token, StringComparison.OrdinalIgnoreCase))
                return true;
        }

        return false;
    }

    static string ChoiceHeadDemoInstruction(DecisionQuestion question)
    {
        IList<AIContent>? contents = question.Instructions;
        if (contents is null || contents.Count == 0)
            return string.Empty;
        if (contents.Count == 1 && contents[0] is TextContent text)
            return text.Text ?? string.Empty;
        return string.Join("\n", contents.OfType<TextContent>().Select(t => t.Text));
    }
}

sealed class SampleLearnedChoiceHead : IVdmIdentifiedChoiceHead, IDisposable
{
    readonly int dimensions;
    readonly string[] options;
    readonly Linear<float> linear;
    readonly Adam<float> optimizer;
    readonly CrossEntropyLoss<float> lossFn = new(Reduction.Mean);

    public SampleLearnedChoiceHead(int dimensions, IReadOnlyList<string> options, int weightSeed, float learningRate)
    {
        if (dimensions <= 0)
            throw new ArgumentOutOfRangeException(nameof(dimensions));
        ArgumentNullException.ThrowIfNull(options);
        if (options.Count == 0)
            throw new ArgumentException("At least one option is required.", nameof(options));
        if (learningRate <= 0f || !float.IsFinite(learningRate))
            throw new ArgumentOutOfRangeException(nameof(learningRate));

        this.dimensions = dimensions;
        this.options = options.ToArray();
        linear = new Linear<float>(dimensions, this.options.Length, bias: true, new KaimingUniformInitializer<float>(weightSeed));
        optimizer = new Adam<float>(learningRate);
        optimizer.AddParameterGroup(linear.GetParameters().Values);
    }

    public string HeadId => "sample-linear";

    public float Bias0 => linear.Bias!.Tensor[0];

    public ValueTask<VdmChoiceDecision?> DecideAsync(VdmChoiceContext context, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(context);
        cancellationToken.ThrowIfCancellationRequested();
        if (!Covers(context))
        {
            context.ReportNotApplicable(VdmDecisionMetadata.FallbackReasonOptionsMismatch);
            return new ValueTask<VdmChoiceDecision?>((VdmChoiceDecision?)null);
        }

        if (context.StateEmbedding.Length != dimensions)
            throw new ArgumentException($"Embedding dimension {context.StateEmbedding.Length} does not match head dimension {dimensions}.", nameof(context));

        var probabilities = Probabilities(context.StateEmbedding.Span);
        int best = 0;
        for (int i = 1; i < options.Length; i++)
        {
            if (probabilities[options[i]] > probabilities[options[best]])
                best = i;
        }

        return new ValueTask<VdmChoiceDecision?>(new VdmChoiceDecision(
            options[best],
            probabilities[options[best]],
            probabilities,
            NoneProbability: 0d,
            Abstained: false,
            Calibrated: false));
    }

    public float MeanLoss(IReadOnlyList<LabeledExample> examples)
    {
        var prepared = Prepare(examples);
        return Loss(prepared, step: false);
    }

    public float Train(IReadOnlyList<LabeledExample> examples, int epochs)
    {
        if (epochs < 1)
            throw new ArgumentOutOfRangeException(nameof(epochs));

        var prepared = Prepare(examples);
        float last = 0f;
        for (int epoch = 0; epoch < epochs; epoch++)
            last = Loss(prepared, step: true);
        return last;
    }

    public void Dispose()
    {
        optimizer.Dispose();
        linear.Dispose();
    }

    float Loss((float[] Rows, int[] Labels) prepared, bool step)
    {
        int count = prepared.Labels.Length;
        float sum = 0f;
        for (int i = 0; i < count; i++)
        {
            var row = new float[dimensions];
            prepared.Rows.AsSpan(i * dimensions, dimensions).CopyTo(row);
            var oneHot = new float[options.Length];
            oneHot[prepared.Labels[i]] = 1f;
            var x = ReverseGradTensor<float>.FromMatrix(row, 1, dimensions, requiresGrad: false);
            var y = ReverseGradTensor<float>.FromMatrix(oneHot, 1, options.Length, requiresGrad: false);

            // Training is opt-in. Embeddings stay frozen; only this head's linear layer steps.
            using (GradientUtils.Grad())
            {
                var logits = linear.Forward(x);
                var loss = lossFn.Forward(logits, y);
                if (step)
                {
                    loss.Backward();
                    optimizer.Step();
                    optimizer.ZeroGrad();
                }

                sum += loss[0];
            }
        }

        return sum / count;
    }

    Dictionary<string, double> Probabilities(ReadOnlySpan<float> embedding)
    {
        var row = new float[dimensions];
        embedding.CopyTo(row);
        var input = ReverseGradTensor<float>.FromMatrix(row, 1, dimensions, requiresGrad: false);
        var logitsTensor = linear.Forward(input);
        var logits = new float[options.Length];
        for (int i = 0; i < logits.Length; i++)
        {
            float value = logitsTensor[i];
            if (!float.IsFinite(value))
                throw new InvalidOperationException("Learned choice head produced a non-finite logit.");
            logits[i] = value;
        }

        var softened = new float[logits.Length];
        TensorPrimitives.SoftMax(logits, softened);
        var probabilities = new Dictionary<string, double>(options.Length, StringComparer.Ordinal);
        for (int i = 0; i < options.Length; i++)
            probabilities[options[i]] = softened[i];
        return probabilities;
    }

    (float[] Rows, int[] Labels) Prepare(IReadOnlyList<LabeledExample> examples)
    {
        ArgumentNullException.ThrowIfNull(examples);
        if (examples.Count == 0)
            throw new ArgumentException("At least one labeled example is required.", nameof(examples));

        var rows = new float[examples.Count * dimensions];
        var labels = new int[examples.Count];
        for (int i = 0; i < examples.Count; i++)
        {
            if (examples[i].Embedding.Length != dimensions)
                throw new ArgumentException($"Embedding dimension {examples[i].Embedding.Length} does not match head dimension {dimensions}.", nameof(examples));
            int label = Array.IndexOf(options, examples[i].Option);
            if (label < 0)
                throw new ArgumentException($"Unknown option '{examples[i].Option}'.", nameof(examples));
            examples[i].Embedding.Span.CopyTo(rows.AsSpan(i * dimensions, dimensions));
            labels[i] = label;
        }

        return (rows, labels);
    }

    bool Covers(VdmChoiceContext context)
    {
        if (context.Options.Count == 0)
            return false;
        for (int i = 0; i < context.Options.Count; i++)
        {
            if (Array.IndexOf(options, context.Options[i].Id) < 0)
                return false;
        }

        return true;
    }
}
