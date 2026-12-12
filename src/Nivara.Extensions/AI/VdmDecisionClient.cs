using Microsoft.Extensions.AI;
using System.Text;
using System.Text.Json;

namespace Nivara.AI;

/// <summary>
/// In-process MEAI <see cref="IDecisionClient"/> backed by a Venn-style Vector Decision Model (VDM).
/// Decisions are produced from MEVD nearest-outcome evidence and/or a trained <see cref="VdmLinearChoiceHead"/>
/// over frozen embeddings. The client reports probabilities as observed by the engine and returns
/// <see cref="UnansweredDecisionAnswer"/> (Reason=Refusal) when the engine cannot decide a question.
/// </summary>
public sealed class VdmDecisionClient : IDecisionClient
{
    static readonly DecisionClientMetadata Metadata = new(
        providerName: "nivara-vdm",
        defaultModelId: "nivara-vdm",
        supportedKinds: [DecisionKind.Binary, DecisionKind.Choice, DecisionKind.Score]);

    readonly OutcomeStore store;
    readonly VdmLinearChoiceHead? head;
    readonly string defaultModelId;

    /// <summary>
    /// Initializes a new VDM decision client.
    /// </summary>
    /// <param name="store">The outcome store used for embedding and nearest-outcome decisions.</param>
    /// <param name="head">Optional trained choice head. When present and its options cover the question candidates, it is used for the decision.</param>
    /// <param name="defaultModelId">Optional model id reported in responses.</param>
    public VdmDecisionClient(OutcomeStore store, VdmLinearChoiceHead? head = null, string? defaultModelId = null)
    {
        this.store = store ?? throw new ArgumentNullException(nameof(store));
        this.head = head;
        this.defaultModelId = string.IsNullOrWhiteSpace(defaultModelId) ? "nivara-vdm" : defaultModelId;
    }

    /// <inheritdoc />
    public async Task<DecisionResponse> GetDecisionAsync(
        DecisionRequest request,
        DecisionOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(request);
        cancellationToken.ThrowIfCancellationRequested();

        if (request.State is null && request.Contents.Count == 0)
            throw new ArgumentException("The decision request must provide state, contents, or both.", nameof(request));

        string stateText = VdmDecisionMapping.StateToText(request);
        ReadOnlyMemory<float> embedding = await store.EmbedAsync(stateText, cancellationToken).ConfigureAwait(false);

        var answers = new List<DecisionAnswer>(request.Questions.Count);
        foreach (var question in request.Questions)
        {
            cancellationToken.ThrowIfCancellationRequested();
            answers.Add(await AnswerAsync(question, embedding, cancellationToken).ConfigureAwait(false));
        }

        return new DecisionResponse(answers)
        {
            ModelId = options?.ModelId ?? defaultModelId,
        };
    }

    async Task<DecisionAnswer> AnswerAsync(DecisionQuestion question, ReadOnlyMemory<float> embedding, CancellationToken cancellationToken)
    {
        switch (question)
        {
            case BinaryDecisionQuestion binary:
                return await AnswerBinaryAsync(binary, embedding, cancellationToken).ConfigureAwait(false);
            case ChoiceDecisionQuestion choice:
                return await AnswerChoiceAsync(choice, embedding, cancellationToken).ConfigureAwait(false);
            case ScoreDecisionQuestion score:
                return await AnswerScoreAsync(score, embedding, cancellationToken).ConfigureAwait(false);
            default:
                throw new NotSupportedException($"Decision question type '{question.GetType().Name}' is not supported by the Nivara VDM decision client.");
        }
    }

    async Task<DecisionAnswer> AnswerBinaryAsync(BinaryDecisionQuestion question, ReadOnlyMemory<float> embedding, CancellationToken cancellationToken)
    {
        var optionIds = new[] { "true", "false" };
        var distribution = await DecideDistributionAsync(optionIds, embedding, cancellationToken).ConfigureAwait(false);
        if (distribution is null)
            return Refused(question);

        double trueProbability = distribution.TryGetValue("true", out var p) ? p : 0d;
        return new BinaryDecisionAnswer(question.Id, trueProbability);
    }

    async Task<DecisionAnswer> AnswerChoiceAsync(ChoiceDecisionQuestion question, ReadOnlyMemory<float> embedding, CancellationToken cancellationToken)
    {
        var optionIds = question.Candidates.Select(c => c.Id).ToArray();
        var distribution = await DecideDistributionAsync(optionIds, embedding, cancellationToken).ConfigureAwait(false);
        if (distribution is null)
            return Refused(question);

        var probabilities = new List<DecisionProbability>(optionIds.Length);
        string selected = optionIds[0];
        double best = double.NegativeInfinity;
        for (int i = 0; i < optionIds.Length; i++)
        {
            string id = optionIds[i];
            double value = distribution.TryGetValue(id, out var p) ? p : 0d;
            probabilities.Add(new DecisionProbability(id, value));
            if (value > best)
            {
                best = value;
                selected = id;
            }
        }

        return new ChoiceDecisionAnswer(question.Id, selected, probabilities);
    }

    async Task<DecisionAnswer> AnswerScoreAsync(ScoreDecisionQuestion question, ReadOnlyMemory<float> embedding, CancellationToken cancellationToken)
    {
        var levelIds = question.Levels.Select(l => l.Id).ToArray();
        var distribution = await DecideDistributionAsync(levelIds, embedding, cancellationToken).ConfigureAwait(false);
        if (distribution is null)
            return Refused(question);

        var probabilities = new List<DecisionProbability>(levelIds.Length);
        for (int i = 0; i < levelIds.Length; i++)
        {
            string id = levelIds[i];
            double value = distribution.TryGetValue(id, out var p) ? p : 0d;
            probabilities.Add(new DecisionProbability(id, value));
        }

        var answer = new ScoreDecisionAnswer(question.Id, score: null, probabilities);
        double? expected = answer.GetExpectedScore(question);
        // Recreate with the computed score so the answer carries the provider-reported score.
        return new ScoreDecisionAnswer(question.Id, expected, probabilities);
    }

    async Task<IReadOnlyDictionary<string, double>?> DecideDistributionAsync(
        IReadOnlyList<string> optionIds,
        ReadOnlyMemory<float> embedding,
        CancellationToken cancellationToken)
    {
        if (optionIds.Count == 0)
            return null;

        if (head is not null && optionIds.All(id => head.Options.Contains(id, StringComparer.Ordinal)))
        {
            var headDecision = head.Predict(embedding);
            if (headDecision.Abstained || VdmDecisionMapping.IsNone(headDecision.Choice))
                return null;

            // Report head probabilities for the requested candidate ids as observed (not renormalized).
            var result = new Dictionary<string, double>(StringComparer.Ordinal);
            foreach (var id in optionIds)
                result[id] = headDecision.Probabilities.TryGetValue(id, out var p) ? p : 0d;
            return result;
        }

        var nearest = await store.DecideNearestOutcomeAsync(embedding, optionIds, ct: cancellationToken).ConfigureAwait(false);
        if (string.Equals(nearest.Answer, "none", StringComparison.OrdinalIgnoreCase))
            return null;

        // Evidence-derived distribution (same formula as VDM nearest-outcome sample): score = max(0, meanOutcome) * max(1, count).
        var scores = new Dictionary<string, double>(StringComparer.Ordinal);
        double total = 0d;
        bool anySupported = false;
        foreach (var optionId in optionIds)
        {
            if (nearest.Options.TryGetValue(optionId, out var summary) && summary.Supported)
            {
                anySupported = true;
                double value = Math.Max(0d, summary.MeanOutcome ?? 0d) * Math.Max(1, summary.Count);
                scores[optionId] = value;
                total += value;
            }
            else
            {
                scores[optionId] = 0d;
            }
        }

        if (!anySupported)
            return null;

        var distribution = new Dictionary<string, double>(StringComparer.Ordinal);
        if (total <= 0d)
        {
            double uniform = 1d / optionIds.Count;
            foreach (var optionId in optionIds)
                distribution[optionId] = uniform;
        }
        else
        {
            foreach (var optionId in optionIds)
                distribution[optionId] = scores[optionId] / total;
        }

        return distribution;
    }

    static DecisionAnswer Refused(DecisionQuestion question) =>
        new UnansweredDecisionAnswer(question.Id, question.Kind)
        {
            Reason = DecisionUnansweredReason.Refusal,
        };

    /// <inheritdoc />
    public object? GetService(Type serviceType, object? serviceKey = null)
    {
        ArgumentNullException.ThrowIfNull(serviceType);

        return
            serviceKey is not null ? null :
            serviceType == typeof(DecisionClientMetadata) ? Metadata :
            serviceType == typeof(VdmDecisionClient) ? this :
            serviceType.IsInstanceOfType(this) ? this :
            null;
    }

    /// <inheritdoc />
    public void Dispose()
    {
        // Store/head are owned by the caller.
    }
}

static class VdmDecisionMapping
{
    internal static string StateToText(DecisionRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);

        var sb = new StringBuilder();
        if (request.State is JsonElement state)
            AppendState(sb, state);

        foreach (AIContent content in request.Contents)
        {
            if (sb.Length > 0)
                sb.Append('\n');
            sb.Append(ContentToText(content));
        }

        return sb.ToString();
    }

    static void AppendState(StringBuilder sb, JsonElement state)
    {
        switch (state.ValueKind)
        {
            case JsonValueKind.String:
                sb.Append(state.GetString());
                return;
            case JsonValueKind.Null:
            case JsonValueKind.Undefined:
                return;
            default:
                sb.Append(state.GetRawText());
                return;
        }
    }

    static string ContentToText(AIContent content) => content switch
    {
        TextContent text => text.Text ?? string.Empty,
        _ => throw new NotSupportedException(
            $"Content of type '{content.GetType().Name}' is not supported by the Nivara VDM decision client."),
    };

    internal static bool IsNone(string option)
        => string.Equals(option, "none", StringComparison.OrdinalIgnoreCase)
        || string.Equals(option, "no_match", StringComparison.OrdinalIgnoreCase);
}
