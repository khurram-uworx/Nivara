using Microsoft.Extensions.AI;
using Nivara.AI;
using Nivara.Samples.Vdm;
using NUnit.Framework;
using System.Text.Json;

namespace Nivara.Tests.Vdm;

[TestFixture]
public class VdmSystemOneWireTests
{
    [Test]
    public void Map_Refusal_KeepsTypeAndErrorAndAddsCalibrationFields()
    {
        var answer = new UnansweredDecisionAnswer("team", DecisionKind.Choice)
        {
            Reason = DecisionUnansweredReason.Refusal
        };
        new VdmDecisionMetadata(
            Calibrated: true,
            NoneProbability: 0.1,
            Abstained: true,
            Confidence: 0.42,
            Source: "head",
            AbstentionReason: VdmDecisionMetadata.AbstentionReasonThreshold,
            AbstentionThreshold: 0.55).AttachTo(answer);

        var wire = Json(answer);

        Assert.That(wire.GetProperty("type").GetString(), Is.EqualTo("choice"));
        Assert.That(wire.GetProperty("error").GetString(), Is.EqualTo("refusal"));
        Assert.That(wire.GetProperty("source").GetString(), Is.EqualTo("head"));
        Assert.That(wire.GetProperty("abstentionReason").GetString(), Is.EqualTo("threshold"));
        Assert.That(wire.GetProperty("confidence").GetDouble(), Is.EqualTo(0.42).Within(1e-12));
        Assert.That(wire.GetProperty("calibrated").GetBoolean(), Is.True);
        Assert.That(wire.GetProperty("noneProbability").GetDouble(), Is.EqualTo(0.1).Within(1e-12));
        Assert.That(wire.GetProperty("abstained").GetBoolean(), Is.True);
        Assert.That(wire.GetProperty("threshold").GetDouble(), Is.EqualTo(0.55).Within(1e-12));
        Assert.That(wire.GetProperty("headId").ValueKind, Is.EqualTo(JsonValueKind.Null));
        Assert.That(wire.GetProperty("fallbackReason").ValueKind, Is.EqualTo(JsonValueKind.Null));
    }

    [Test]
    public void Map_RefusalWithoutThreshold_EmitsNullThreshold()
    {
        var answer = new UnansweredDecisionAnswer("team", DecisionKind.Choice)
        {
            Reason = DecisionUnansweredReason.Refusal
        };
        new VdmDecisionMetadata(false, 0d, true, 0d, "nearest_outcome", VdmDecisionMetadata.AbstentionReasonMissingEvidence, null)
            .AttachTo(answer);

        var wire = Json(answer);

        Assert.That(wire.GetProperty("error").GetString(), Is.EqualTo("refusal"));
        Assert.That(wire.GetProperty("abstentionReason").GetString(), Is.EqualTo("missing_evidence"));
        Assert.That(wire.GetProperty("threshold").ValueKind, Is.EqualTo(JsonValueKind.Null));
        Assert.That(wire.GetProperty("confidence").GetDouble(), Is.EqualTo(0d));
        Assert.That(wire.GetProperty("headId").ValueKind, Is.EqualTo(JsonValueKind.Null));
        Assert.That(wire.GetProperty("fallbackReason").ValueKind, Is.EqualTo(JsonValueKind.Null));
    }

    [Test]
    public void Map_Choice_AddsCalibrationFieldsWithoutDroppingChoice()
    {
        var answer = new ChoiceDecisionAnswer("team", "billing",
        [
            new DecisionProbability("account", 0.2),
            new DecisionProbability("billing", 0.8)
        ]);
        new VdmDecisionMetadata(true, 0.05, false, 0.8, "head").AttachTo(answer);

        var wire = Json(answer);

        Assert.That(wire.GetProperty("type").GetString(), Is.EqualTo("choice"));
        Assert.That(wire.GetProperty("choice").GetString(), Is.EqualTo("billing"));
        Assert.That(wire.GetProperty("probabilities").GetProperty("billing").GetDouble(), Is.EqualTo(0.8).Within(1e-12));
        Assert.That(wire.GetProperty("confidence").GetDouble(), Is.EqualTo(0.8).Within(1e-12));
        Assert.That(wire.GetProperty("source").GetString(), Is.EqualTo("head"));
        Assert.That(wire.GetProperty("calibrated").GetBoolean(), Is.True);
        Assert.That(wire.GetProperty("abstained").GetBoolean(), Is.False);
        Assert.That(wire.GetProperty("noneProbability").GetDouble(), Is.EqualTo(0.05).Within(1e-12));
        Assert.That(wire.TryGetProperty("error", out _), Is.False);
        Assert.That(wire.TryGetProperty("threshold", out _), Is.False);
        Assert.That(wire.GetProperty("headId").ValueKind, Is.EqualTo(JsonValueKind.Null));
        Assert.That(wire.GetProperty("fallbackReason").ValueKind, Is.EqualTo(JsonValueKind.Null));
    }

    [Test]
    public void Map_Binary_UsesNoulAndAddsCalibrationFields()
    {
        var answer = new BinaryDecisionAnswer("done", 0.7);
        new VdmDecisionMetadata(false, 0d, false, 0.7, "nearest_outcome").AttachTo(answer);

        var wire = Json(answer);

        Assert.That(wire.GetProperty("type").GetString(), Is.EqualTo("noul"));
        Assert.That(wire.GetProperty("noul").GetDouble(), Is.EqualTo(0.7).Within(1e-12));
        Assert.That(wire.GetProperty("confidence").GetDouble(), Is.EqualTo(0.7).Within(1e-12));
        Assert.That(wire.GetProperty("source").GetString(), Is.EqualTo("nearest_outcome"));
        Assert.That(wire.GetProperty("calibrated").GetBoolean(), Is.False);
        Assert.That(wire.GetProperty("abstained").GetBoolean(), Is.False);
        Assert.That(wire.GetProperty("headId").ValueKind, Is.EqualTo(JsonValueKind.Null));
        Assert.That(wire.GetProperty("fallbackReason").ValueKind, Is.EqualTo(JsonValueKind.Null));
    }

    [Test]
    public void Map_Score_AddsCalibrationFields()
    {
        var answer = new ScoreDecisionAnswer("severity", 0.4,
        [
            new DecisionProbability("low", 0.6),
            new DecisionProbability("high", 0.4)
        ]);
        new VdmDecisionMetadata(false, 0d, false, 0.6, "head").AttachTo(answer);

        var wire = Json(answer);

        Assert.That(wire.GetProperty("type").GetString(), Is.EqualTo("score"));
        Assert.That(wire.GetProperty("score").GetDouble(), Is.EqualTo(0.4).Within(1e-12));
        Assert.That(wire.GetProperty("probabilities").GetProperty("low").GetDouble(), Is.EqualTo(0.6).Within(1e-12));
        Assert.That(wire.GetProperty("confidence").GetDouble(), Is.EqualTo(0.6).Within(1e-12));
        Assert.That(wire.GetProperty("source").GetString(), Is.EqualTo("head"));
        Assert.That(wire.GetProperty("noneProbability").GetDouble(), Is.EqualTo(0d));
        Assert.That(wire.GetProperty("headId").ValueKind, Is.EqualTo(JsonValueKind.Null));
        Assert.That(wire.GetProperty("fallbackReason").ValueKind, Is.EqualTo(JsonValueKind.Null));
    }

    [Test]
    public void Map_Answered_EmitsHeadIdAndFallbackReason()
    {
        var answer = new ChoiceDecisionAnswer("team", "billing",
        [
            new DecisionProbability("billing", 0.8)
        ]);
        new VdmDecisionMetadata(
            Calibrated: false,
            NoneProbability: 0d,
            Abstained: false,
            Confidence: 0.8,
            Source: "nearest_outcome",
            AbstentionReason: null,
            AbstentionThreshold: null,
            HeadId: "linear",
            FallbackReason: VdmDecisionMetadata.FallbackReasonOptionsMismatch).AttachTo(answer);

        var wire = Json(answer);

        Assert.That(wire.GetProperty("headId").GetString(), Is.EqualTo("linear"));
        Assert.That(wire.GetProperty("fallbackReason").GetString(), Is.EqualTo("options_mismatch"));
        Assert.That(wire.GetProperty("fallbackReasons").ValueKind, Is.EqualTo(JsonValueKind.Null));
        Assert.That(wire.GetProperty("choice").GetString(), Is.EqualTo("billing"));
    }

    [Test]
    public void Map_Refusal_EmitsFallbackReasonList()
    {
        var answer = new UnansweredDecisionAnswer("team", DecisionKind.Choice)
        {
            Reason = DecisionUnansweredReason.Refusal
        };
        new VdmDecisionMetadata(
            Calibrated: false,
            NoneProbability: 0d,
            Abstained: true,
            Confidence: 0d,
            Source: "nearest_outcome",
            AbstentionReason: null,
            AbstentionThreshold: null,
            HeadId: "cosine",
            FallbackReason: VdmDecisionMetadata.FallbackReasonNoneLabel,
            FallbackReasons: [VdmDecisionMetadata.FallbackReasonOptionsMismatch, VdmDecisionMetadata.FallbackReasonNoneLabel])
            .AttachTo(answer);

        var wire = Json(answer);
        var reasons = wire.GetProperty("fallbackReasons");

        Assert.That(reasons.GetArrayLength(), Is.EqualTo(2));
        Assert.That(reasons[0].GetString(), Is.EqualTo("options_mismatch"));
        Assert.That(reasons[1].GetString(), Is.EqualTo("none_label"));
        Assert.That(wire.GetProperty("fallbackReason").GetString(), Is.EqualTo("none_label"));
    }

    static JsonElement Json(DecisionAnswer answer)
        => JsonSerializer.SerializeToElement(VdmSystemOneWire.Map(answer));
}
