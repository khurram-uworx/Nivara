using Microsoft.Extensions.AI;
using Nivara.AI;
using Nivara.Samples.Inference;
using NUnit.Framework;
using System.Text.Json;

namespace Nivara.Tests.Inference;

public class NivaraLayaDecisionMappingTests
{
    [Test]
    public void StateToText_StringState_ReturnsText()
    {
        var request = new DecisionRequest([new BinaryDecisionQuestion("q1", "ok?")])
        {
            State = JsonSerializer.SerializeToElement("hello"),
        };

        Assert.That(NivaraLayaDecisionMapping.StateToText(request), Is.EqualTo("hello"));
    }

    [Test]
    public void StateToText_NullJsonState_ReturnsEmpty()
    {
        var request = new DecisionRequest([new BinaryDecisionQuestion("q1", "ok?")])
        {
            State = JsonDocument.Parse("null").RootElement.Clone(),
        };

        Assert.That(NivaraLayaDecisionMapping.StateToText(request), Is.EqualTo(string.Empty));
    }

    [Test]
    public void StateToText_ObjectState_ReturnsRawJson()
    {
        var request = new DecisionRequest([new BinaryDecisionQuestion("q1", "ok?")])
        {
            State = JsonSerializer.SerializeToElement(new { a = new[] { 1, 2 }, b = "x" }),
        };

        var text = NivaraLayaDecisionMapping.StateToText(request);
        Assert.That(text, Does.Contain("\"a\""));
        Assert.That(text, Does.Contain("\"b\""));
        Assert.That(text, Does.Contain("\"x\""));
    }

    [Test]
    public void ToLayaQuestion_Choice_MapsCandidatesAndInstructions()
    {
        var cq = new ChoiceDecisionQuestion("q1",
        [
            new DecisionCandidate("model-release", "new model"),
            new DecisionCandidate("research", "paper"),
        ], "topic?");

        var lq = NivaraLayaDecisionMapping.ToLayaQuestion(cq);

        Assert.That(lq.Type, Is.EqualTo(LayaQuestionType.Choice));
        Assert.That(lq.Instructions, Is.EqualTo("topic?"));
        Assert.That(lq.Options.Select(o => o.Key), Is.EqualTo(new[] { "model-release", "research" }));
        Assert.That(lq.Options[0].Description, Is.EqualTo("new model"));
    }

    [Test]
    public void ToLayaQuestion_Binary_MapsCriteria()
    {
        var bq = new BinaryDecisionQuestion("n", "resolved?", "fixed", "not fixed");

        var lq = NivaraLayaDecisionMapping.ToLayaQuestion(bq);

        Assert.That(lq.Type, Is.EqualTo(LayaQuestionType.Noul));
        Assert.That(lq.Instructions, Is.EqualTo("resolved?"));
        Assert.That(lq.NoulTrueCriterion, Is.EqualTo("fixed"));
        Assert.That(lq.NoulFalseCriterion, Is.EqualTo("not fixed"));
    }

    [Test]
    public void ToLayaQuestion_Score_MapsLevels()
    {
        var sq = new ScoreDecisionQuestion("s",
        [
            new DecisionScoreLevel("low", "low"),
            new DecisionScoreLevel("high", "high"),
        ], "sig?");

        var lq = NivaraLayaDecisionMapping.ToLayaQuestion(sq);

        Assert.That(lq.Type, Is.EqualTo(LayaQuestionType.Score));
        Assert.That(lq.Instructions, Is.EqualTo("sig?"));
        Assert.That(lq.ScoreCriteria.Count, Is.EqualTo(2));
    }

    [Test]
    public void ToAnswer_Choice_MapsProbabilities()
    {
        var cq = new ChoiceDecisionQuestion("q1",
        [
            new DecisionCandidate("model-release", "new model"),
            new DecisionCandidate("research", "paper"),
        ], "topic?");

        var decision = new LayaDecision
        {
            QuestionId = "q1",
            Type = LayaQuestionType.Choice,
            Choice = "research",
            Probabilities = [0.2, 0.8],
            Confidence = 0.6,
            AnswerConfidence = 0.8,
            ActionProbability = 0.99,
            Temperature = new LayaTemperature(1.0, "choice:2", 1.0, false, false),
        };

        var answer = (ChoiceDecisionAnswer)NivaraLayaDecisionMapping.ToAnswer(cq, decision);

        Assert.That(answer.SelectedCandidateId, Is.EqualTo("research"));
        Assert.That(answer.Probabilities.Select(p => p.Id), Is.EqualTo(new[] { "model-release", "research" }));
        Assert.That(answer.Probabilities[1].Value, Is.EqualTo(0.8).Within(0.0001));
        Assert.That(answer.AdditionalProperties!["confidence"], Is.EqualTo(0.8));
    }

    [Test]
    public void ToAnswer_Binary_MapsProbability()
    {
        var bq = new BinaryDecisionQuestion("n", "done?", "yes", "no");
        var decision = new LayaDecision
        {
            QuestionId = "n",
            Type = LayaQuestionType.Noul,
            NoulProbability = 0.73,
            Probabilities = [0.27, 0.73],
            Confidence = 0.73,
            AnswerConfidence = 0.73,
            ActionProbability = 0.99,
            Temperature = new LayaTemperature(1.0, "noul:2", 1.0, false, false),
        };

        var answer = (BinaryDecisionAnswer)NivaraLayaDecisionMapping.ToAnswer(bq, decision);

        Assert.That(answer.TrueProbability, Is.EqualTo(0.73).Within(0.0001));
    }

    [Test]
    public void ToAnswer_Score_MapsScoreAndProbabilities()
    {
        var sq = new ScoreDecisionQuestion("s",
        [
            new DecisionScoreLevel("minor", "minor"),
            new DecisionScoreLevel("major", "major"),
        ], "sig?");
        var decision = new LayaDecision
        {
            QuestionId = "s",
            Type = LayaQuestionType.Score,
            Score = 0.7,
            Probabilities = [0.3, 0.7],
            Confidence = 0.4,
            AnswerConfidence = 0.7,
            ActionProbability = 0.99,
            Temperature = new LayaTemperature(1.0, "score:2", 1.0, false, false),
        };

        var answer = (ScoreDecisionAnswer)NivaraLayaDecisionMapping.ToAnswer(sq, decision);

        Assert.That(answer.Score, Is.EqualTo(0.7).Within(0.0001));
        Assert.That(answer.Probabilities.Select(p => p.Id), Is.EqualTo(new[] { "minor", "major" }));
    }
}
