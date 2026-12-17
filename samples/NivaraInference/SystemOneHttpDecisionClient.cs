using Microsoft.Extensions.AI;
using System.Net.Http.Json;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace NivaraInference;

/// <summary>
/// Minimal MEAI <see cref="IDecisionClient"/> over the SystemOne HTTP wire protocol
/// (<c>POST /v1/systemone</c>) used by non-Ollama SystemOne decision-model engines (e.g. Ollaya).
/// The <c>ollama</c> engine path uses the OllamaSharp MEAI decision client (<c>AsIDecisionClient()</c>).
/// </summary>
sealed class SystemOneHttpDecisionClient : IDecisionClient
{
    readonly HttpClient http;
    readonly string model;
    readonly DecisionClientMetadata metadata;

    public SystemOneHttpDecisionClient(string baseUrl, string model)
    {
        http = new HttpClient { BaseAddress = new Uri(baseUrl), Timeout = TimeSpan.FromSeconds(120) };
        this.model = model;
        metadata = new DecisionClientMetadata(providerName: "systemone-http", defaultModelId: model,
            supportedKinds: [DecisionKind.Binary, DecisionKind.Choice, DecisionKind.Score]);
    }

    public async Task<DecisionResponse> GetDecisionAsync(DecisionRequest request, DecisionOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(request);

        string state = request.State is JsonElement el && el.ValueKind == JsonValueKind.String
            ? el.GetString() ?? string.Empty
            : request.State is JsonElement el2 ? el2.GetRawText() : string.Empty;

        // SystemOne wire format: questions is an object keyed by question name.
        var questions = new JsonObject();
        foreach (var q in request.Questions)
        {
            switch (q)
            {
                case ChoiceDecisionQuestion choice:
                    {
                        var criteria = new JsonObject();
                        foreach (var c in choice.Candidates)
                            criteria[c.Id] = ContentText(c.Description) ?? c.Id;
                        questions[choice.Id] = new JsonObject
                        {
                            ["type"] = "choice",
                            ["instructions"] = ContentText(choice.Instructions),
                            ["criteria"] = criteria,
                        };
                        break;
                    }
                case BinaryDecisionQuestion binary:
                    questions[binary.Id] = new JsonObject
                    {
                        ["type"] = "noul",
                        ["instructions"] = ContentText(binary.Instructions),
                        ["criterion_true"] = ContentText(binary.TrueDescription) ?? "true",
                        ["criterion_false"] = ContentText(binary.FalseDescription) ?? "false",
                    };
                    break;
                case ScoreDecisionQuestion score:
                    {
                        // SystemOne expects score criteria as an array of levels.
                        var criteria = new JsonArray();
                        foreach (var level in score.Levels)
                            criteria.Add(new JsonObject { ["name"] = level.Id, ["description"] = ContentText(level.Description) ?? level.Id });
                        questions[score.Id] = new JsonObject
                        {
                            ["type"] = "score",
                            ["instructions"] = ContentText(score.Instructions),
                            ["criteria"] = criteria,
                        };
                        break;
                    }
                default:
                    throw new NotSupportedException($"Question type '{q.GetType().Name}' is not supported by the SystemOne HTTP client.");
            }
        }

        var payload = new JsonObject
        {
            ["model"] = options?.ModelId ?? model,
            ["state"] = state,
            ["questions"] = questions,
        };

        using var response = await http.PostAsJsonAsync("/v1/systemone", payload, cancellationToken).ConfigureAwait(false);
        var body = await response.Content.ReadAsStringAsync(cancellationToken).ConfigureAwait(false);
        if (!response.IsSuccessStatusCode)
            throw new InvalidOperationException($"SystemOne endpoint returned {(int)response.StatusCode}: {body}");

        using var doc = JsonDocument.Parse(body);
        if (!doc.RootElement.TryGetProperty("answers", out var answersEl) || answersEl.ValueKind != JsonValueKind.Object)
            throw new InvalidOperationException("SystemOne response missing 'answers' object.");

        var answers = new List<DecisionAnswer>(request.Questions.Count);
        foreach (var q in request.Questions)
        {
            if (!answersEl.TryGetProperty(q.Id, out var a))
                throw new InvalidOperationException($"SystemOne response missing answer for '{q.Id}'.");
            answers.Add(ParseAnswer(q, a));
        }

        return new DecisionResponse(answers) { ModelId = options?.ModelId ?? model };
    }

    static DecisionAnswer ParseAnswer(DecisionQuestion question, JsonElement a)
    {
        if (a.TryGetProperty("error", out var err) && err.ValueKind == JsonValueKind.String)
        {
            return new UnansweredDecisionAnswer(question.Id, question.Kind)
            {
                Reason = DecisionUnansweredReason.Refusal,
                AdditionalProperties = new() { ["error"] = err.GetString() },
            };
        }

        switch (question)
        {
            case BinaryDecisionQuestion:
                {
                    // SystemOne noul answer: {"type":"noul","noul":<probability>}
                    double p = a.TryGetProperty("noul", out var noul) ? noul.GetDouble()
                        : a.TryGetProperty("probability", out var prob) ? prob.GetDouble()
                        : 0d;
                    return new BinaryDecisionAnswer(question.Id, p);
                }
            case ChoiceDecisionQuestion choice:
                {
                    string selected = a.TryGetProperty("choice", out var c) ? c.GetString() ?? string.Empty : string.Empty;
                    var probs = new List<DecisionProbability>(choice.Candidates.Count);
                    if (a.TryGetProperty("probabilities", out var pmap) && pmap.ValueKind == JsonValueKind.Object)
                    {
                        foreach (var cand in choice.Candidates)
                            probs.Add(new DecisionProbability(cand.Id, pmap.TryGetProperty(cand.Id, out var pv) ? pv.GetDouble() : 0d));
                    }
                    else
                    {
                        foreach (var cand in choice.Candidates)
                            probs.Add(new DecisionProbability(cand.Id, string.Equals(cand.Id, selected, StringComparison.Ordinal) ? 1d : 0d));
                    }

                    var ans = new ChoiceDecisionAnswer(question.Id, selected, probs);
                    if (a.TryGetProperty("confidence", out var conf))
                    {
                        ans.AdditionalProperties ??= new();
                        ans.AdditionalProperties["confidence"] = conf.GetDouble();
                    }
                    return ans;
                }
            case ScoreDecisionQuestion score:
                {
                    double val = a.TryGetProperty("score", out var s) ? s.GetDouble() : 0d;
                    var probs = new List<DecisionProbability>(score.Levels.Count);
                    if (a.TryGetProperty("probabilities", out var pmap) && pmap.ValueKind == JsonValueKind.Object)
                    {
                        // probabilities may be keyed by index ("0","1",...) or by level name
                        for (int i = 0; i < score.Levels.Count; i++)
                        {
                            var level = score.Levels[i];
                            double pv = 0d;
                            if (pmap.TryGetProperty(level.Id, out var byName))
                                pv = byName.GetDouble();
                            else if (pmap.TryGetProperty(i.ToString(), out var byIndex))
                                pv = byIndex.GetDouble();
                            probs.Add(new DecisionProbability(level.Id, pv));
                        }
                    }
                    else
                    {
                        foreach (var level in score.Levels)
                            probs.Add(new DecisionProbability(level.Id, 0d));
                    }

                    var ans = new ScoreDecisionAnswer(question.Id, val, probs);
                    if (a.TryGetProperty("confidence", out var conf))
                    {
                        ans.AdditionalProperties ??= new();
                        ans.AdditionalProperties["confidence"] = conf.GetDouble();
                    }
                    return ans;
                }
            default:
                throw new NotSupportedException($"Question type '{question.GetType().Name}' is not supported.");
        }
    }

    static string? ContentText(IList<AIContent>? contents)
    {
        if (contents is null || contents.Count == 0) return null;
        if (contents.Count == 1 && contents[0] is TextContent t) return t.Text;
        return string.Join("\n", contents.OfType<TextContent>().Select(t => t.Text));
    }

    public object? GetService(Type serviceType, object? serviceKey = null)
        => serviceKey is null && (serviceType == typeof(DecisionClientMetadata) || serviceType.IsInstanceOfType(this)) ? (serviceType == typeof(DecisionClientMetadata) ? metadata : this) : null;

    public void Dispose() => http.Dispose();
}
