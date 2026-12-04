using Nivara.AI;
using Nivara.Samples.Chat.Helpers;
using NUnit.Framework;

namespace Nivara.Tests.Samples;

[TestFixture]
public sealed class AdaptiveTrainingTests
{
    const int HiddenSize = 64;

    static AdaptiveTrainingExample Example(string query, int target, int seed)
    {
        var features = new float[4 * HiddenSize];
        for (var row = 0; row < 4; row++)
            for (var column = 0; column < HiddenSize; column++)
                features[row * HiddenSize + column] = MathF.Sin((row + 1) * (column + seed + 1) * 0.13f);

        return new AdaptiveTrainingExample(query, $"chunk-{query}", features, 4, HiddenSize, [1, 2], target);
    }

    static float[] Values(Nivara.AutoDiff.Nn.Parameter<float> parameter)
    {
        parameter.Tensor.Data.TryGetSpan(out var span);
        return span.ToArray();
    }

    [Test]
    public void TrainAndCompare_UpdatesChoicePathAndLeavesActionPathUnchanged()
    {
        var head = new LayaDecisionHead<float>(HiddenSize, headLayerCount: 1);
        var training = new[]
        {
            Example("train-a", 0, 1),
            Example("train-b", 1, 2),
            Example("train-c", 0, 3),
            Example("train-d", 1, 4)
        };
        var holdout = new[] { Example("test-a", 0, 5), Example("test-b", 1, 6) };
        var scorerBefore = Values(head.scorerOut.Weight!);
        var actionBefore = Values(head.actOut.Weight!);

        var report = AdaptiveTraining.TrainAndCompare(head, training, holdout, epochs: 2);

        Assert.Multiple(() =>
        {
            Assert.That(report.Baseline.Count, Is.EqualTo(holdout.Length));
            Assert.That(report.Trained.Count, Is.EqualTo(holdout.Length));
            Assert.That(report.TrainingExamples, Is.EqualTo(training.Length));
            Assert.That(Values(head.scorerOut.Weight!), Is.Not.EqualTo(scorerBefore));
            Assert.That(Values(head.actOut.Weight!), Is.EqualTo(actionBefore));
        });
    }

    [Test]
    public void TrainAndCompare_RejectsQueryOverlapBetweenTrainAndHoldout()
    {
        var head = new LayaDecisionHead<float>(HiddenSize, headLayerCount: 0);
        Assert.Throws<ArgumentException>(() => AdaptiveTraining.TrainAndCompare(
            head,
            [Example("same-query", 0, 1)],
            [Example("same-query", 1, 2)],
            epochs: 1));
    }

    [Test]
    public void UpdateJoint_ActionOnly_UpdatesSharedAndActionParameters()
    {
        var head = new LayaDecisionHead<float>(HiddenSize, headLayerCount: 1);
        var actionExamples = new[]
        {
            Example("act-a", 0, 11),
            Example("act-b", 1, 12),
            Example("act-c", 0, 13),
            Example("act-d", 1, 14)
        };
        var typeBefore = Values(head.typeEmb.Weight!);
        var headBefore = Values(head.HeadLayers[0].GetParameters().Values.First());
        var scorerBefore = Values(head.scorerOut.Weight!);
        var actBefore = Values(head.actOut.Weight!);

        AdaptiveTraining.UpdateJoint(head, [], actionExamples, choiceWeight: 0f, actionWeight: 1f, epochs: 2);

        Assert.Multiple(() =>
        {
            Assert.That(Values(head.typeEmb.Weight!), Is.Not.EqualTo(typeBefore));
            Assert.That(Values(head.HeadLayers[0].GetParameters().Values.First()), Is.Not.EqualTo(headBefore));
            Assert.That(Values(head.scorerOut.Weight!), Is.EqualTo(scorerBefore),
                "scorer is not on the pooled-row act path and features are detached");
            Assert.That(Values(head.actOut.Weight!), Is.Not.EqualTo(actBefore));
        });
    }

    [Test]
    public void TrainJointAndCompare_ReportsChoiceAndActionMetrics()
    {
        var head = new LayaDecisionHead<float>(HiddenSize, headLayerCount: 1);
        var choiceTraining = new[] { Example("ct-a", 0, 21), Example("ct-b", 1, 22) };
        var actionTraining = new[] { Example("at-a", 0, 23), Example("at-b", 1, 24) };
        var choiceHoldout = new[] { Example("ch-a", 0, 25), Example("ch-b", 1, 26) };
        var actionHoldout = new[] { Example("ah-a", 0, 27), Example("ah-b", 1, 28) };

        var report = AdaptiveTraining.TrainJointAndCompare(
            head, choiceTraining, actionTraining, choiceHoldout, actionHoldout, epochs: 2);

        Assert.Multiple(() =>
        {
            Assert.That(report.ChoiceBaseline.Count, Is.EqualTo(choiceHoldout.Length));
            Assert.That(report.ChoiceTrained.Count, Is.EqualTo(choiceHoldout.Length));
            Assert.That(report.ActionBaseline.Count, Is.EqualTo(actionHoldout.Length));
            Assert.That(report.ActionTrained.Count, Is.EqualTo(actionHoldout.Length));
            Assert.That(report.ChoiceTrainingExamples, Is.EqualTo(choiceTraining.Length));
            Assert.That(report.ActionTrainingExamples, Is.EqualTo(actionTraining.Length));
        });
    }
}
