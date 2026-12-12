using Microsoft.Extensions.AI;
using Nivara.AI;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace Nivara.Samples.Inference;

/// <summary>
/// Maps MEAI decision requests/answers (Microsoft.Extensions.AI, MEAI001) to Nivara's Laya
/// question/decision types. Pure mapping — no device or checkpoint dependency.
/// </summary>
public static class NivaraLayaDecisionMapping
{
    internal const string ConfidenceKey = "confidence";
    internal const string AnswerConfidenceKey = "answer_confidence";
    internal const string TemperatureKey = "temperature";
    internal const string ActProbabilityKey = "act_probability";

    /// <summary>Flattens a decision request state/contents into prompt text for Laya.</summary>
    public static string StateToText(DecisionRequest request)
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
            $"Content of type '{content.GetType().Name}' is not supported by the Nivara Laya decision client."),
    };

    /// <summary>Maps a MEAI decision question to a Laya question.</summary>
    public static LayaQuestion ToLayaQuestion(DecisionQuestion question)
    {
        ArgumentNullException.ThrowIfNull(question);

        return question switch
        {
            BinaryDecisionQuestion binary => new LayaQuestion
            {
                Id = binary.Id,
                Type = LayaQuestionType.Noul,
                Instructions = InstructionsToText(binary.Instructions),
                NoulFalseCriterion = InstructionsToOptionalText(binary.FalseDescription) ?? string.Empty,
                NoulTrueCriterion = InstructionsToOptionalText(binary.TrueDescription) ?? string.Empty,
            },
            ChoiceDecisionQuestion choice => new LayaQuestion
            {
                Id = choice.Id,
                Type = LayaQuestionType.Choice,
                Instructions = InstructionsToText(choice.Instructions),
                Options = MapChoiceOptions(choice.Candidates),
            },
            ScoreDecisionQuestion score => new LayaQuestion
            {
                Id = score.Id,
                Type = LayaQuestionType.Score,
                Instructions = InstructionsToText(score.Instructions),
                ScoreCriteria = MapScoreCriteria(score.Levels),
            },
            _ => throw new NotSupportedException(
                $"Decision question type '{question.GetType().Name}' is not supported by the Nivara Laya decision client."),
        };
    }

    /// <summary>Maps a Laya decision back to a MEAI decision answer.</summary>
    public static DecisionAnswer ToAnswer(DecisionQuestion question, LayaDecision decision)
    {
        ArgumentNullException.ThrowIfNull(question);
        ArgumentNullException.ThrowIfNull(decision);

        switch (question)
        {
            case BinaryDecisionQuestion:
                {
                    var answer = new BinaryDecisionAnswer(question.Id, decision.NoulProbability ?? 0.0)
                    {
                        AdditionalProperties = CreateAdditionalProperties(decision),
                    };
                    return answer;
                }

            case ChoiceDecisionQuestion choice:
                {
                    var probabilities = new List<DecisionProbability>(choice.Candidates.Count);
                    for (int i = 0; i < choice.Candidates.Count; i++)
                    {
                        double value = i < decision.Probabilities.Count ? decision.Probabilities[i] : 0.0;
                        probabilities.Add(new DecisionProbability(choice.Candidates[i].Id, value));
                    }

                    var answer = new ChoiceDecisionAnswer(
                        question.Id,
                        decision.Choice ?? string.Empty,
                        probabilities)
                    {
                        AdditionalProperties = CreateAdditionalProperties(decision),
                    };
                    answer.AdditionalProperties[ConfidenceKey] = decision.AnswerConfidence;
                    return answer;
                }

            case ScoreDecisionQuestion scoreQuestion:
                {
                    var probabilities = new List<DecisionProbability>(scoreQuestion.Levels.Count);
                    for (int i = 0; i < scoreQuestion.Levels.Count; i++)
                    {
                        double value = i < decision.Probabilities.Count ? decision.Probabilities[i] : 0.0;
                        probabilities.Add(new DecisionProbability(scoreQuestion.Levels[i].Id, value));
                    }

                    double scoreValue = decision.Score ?? 0.0;
                    double max = Math.Max(0, scoreQuestion.Levels.Count - 1);
                    scoreValue = Math.Min(Math.Max(scoreValue, 0d), max);

                    var answer = new ScoreDecisionAnswer(question.Id, scoreValue, probabilities)
                    {
                        AdditionalProperties = CreateAdditionalProperties(decision),
                    };
                    answer.AdditionalProperties[ConfidenceKey] = decision.AnswerConfidence;
                    return answer;
                }

            default:
                throw new NotSupportedException(
                    $"Decision question type '{question.GetType().Name}' is not supported by the Nivara Laya decision client.");
        }
    }

    static AdditionalPropertiesDictionary CreateAdditionalProperties(LayaDecision decision) =>
        new()
        {
            [AnswerConfidenceKey] = decision.AnswerConfidence,
            [ConfidenceKey] = decision.AnswerConfidence,
            ["calibrated_confidence"] = decision.Confidence,
            [TemperatureKey] = decision.Temperature.Scale,
            [ActProbabilityKey] = decision.ActionProbability,
        };

    static IReadOnlyList<LayaChoiceOption> MapChoiceOptions(IReadOnlyList<DecisionCandidate> candidates)
    {
        var options = new List<LayaChoiceOption>(candidates.Count);
        foreach (var candidate in candidates)
        {
            string? description = InstructionsToOptionalText(candidate.Description);
            options.Add(new LayaChoiceOption(candidate.Id, description));
        }
        return options;
    }

    static IReadOnlyList<string?> MapScoreCriteria(IReadOnlyList<DecisionScoreLevel> levels)
    {
        var result = new List<string?>(levels.Count);
        foreach (var level in levels)
            result.Add(InstructionsToOptionalText(level.Description) ?? level.Id);
        return result;
    }

    static string InstructionsToText(IList<AIContent> contents)
    {
        if (contents.Count == 0)
            return string.Empty;

        if (contents.Count == 1)
            return ContentToText(contents[0]);

        var sb = new StringBuilder();
        foreach (var content in contents)
        {
            if (sb.Length > 0)
                sb.Append('\n');
            sb.Append(ContentToText(content));
        }
        return sb.ToString();
    }

    static string? InstructionsToOptionalText(IList<AIContent>? contents)
    {
        if (contents is null || contents.Count == 0)
            return null;
        var text = InstructionsToText(contents);
        return text.Length == 0 ? null : text;
    }
}
