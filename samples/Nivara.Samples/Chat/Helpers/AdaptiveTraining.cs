using Nivara.AI;
using Nivara.AutoDiff;
using Nivara.AutoDiff.Nn;
using Nivara.AutoDiff.Nn.Functional;
using Nivara.AutoDiff.Operations;
using Nivara.AutoDiff.Optimizer;
using Nivara.AutoDiff.Utilities;

namespace Nivara.Samples.Chat.Helpers;

public sealed record AdaptiveObservedChoice(
    int Target,
    int Predicted,
    double AnswerConfidence);

public sealed record AdaptiveChoiceMetrics(
    int Count,
    int Correct,
    int PredictedRelevant,
    int TrueRelevant,
    double Accuracy,
    double RelevantPrecision,
    double RelevantRecall,
    double RelevantF1);

public sealed record AdaptiveTrainingReport(
    AdaptiveChoiceMetrics Baseline,
    AdaptiveChoiceMetrics Trained,
    int TrainingExamples,
    int HoldoutExamples);

public sealed record AdaptiveJointTrainingReport(
    AdaptiveChoiceMetrics ChoiceBaseline,
    AdaptiveChoiceMetrics ChoiceTrained,
    AdaptiveChoiceMetrics ActionBaseline,
    AdaptiveChoiceMetrics ActionTrained,
    int ChoiceTrainingExamples,
    int ActionTrainingExamples,
    int ChoiceHoldoutExamples,
    int ActionHoldoutExamples);

public static class AdaptiveTraining
{
    public const int DefaultEpochs = 5;
    public const float DefaultLearningRate = 0.0005f;

    public static void Update(
        LayaDecisionHead<float, float> head,
        IReadOnlyList<AdaptiveTrainingExample> examples,
        int epochs = DefaultEpochs,
        float learningRate = DefaultLearningRate)
    {
        ArgumentNullException.ThrowIfNull(head);
        ArgumentNullException.ThrowIfNull(examples);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(epochs);
        if (!float.IsFinite(learningRate) || learningRate <= 0f)
            throw new ArgumentOutOfRangeException(nameof(learningRate));
        if (GradientUtils.IsGradEnabled)
            throw new InvalidOperationException("AdaptiveTraining.Update owns its GradientUtils.Grad() scope.");
        if (examples.Count == 0)
            throw new ArgumentException("At least one example is required for an adaptive update.", nameof(examples));

        foreach (var example in examples)
            ValidateExample(head, example);

        using var optimizer = new Adam<float>(learningRate);
        optimizer.AddParameterGroup(ChoiceParameters(head));
        var loss = new CrossEntropyLoss<float>();

        for (var epoch = 0; epoch < epochs; epoch++)
        {
            optimizer.ZeroGrad();
            using (GradientUtils.Grad())
            {
                ReverseGradTensor<float>? batchLoss = null;
                foreach (var example in examples)
                {
                    var hidden = ReverseGradTensor<float>.FromMatrix(
                        (float[])example.Features.Clone(), example.SequenceLength, example.HiddenSize);
                    var logits = head.ForwardChoiceLogits(
                        hidden, LayaQuestionType.Choice, example.MarkerPositions, example.SequenceLength);
                    var exampleLoss = loss.Forward(logits, [example.Target]);
                    batchLoss = batchLoss is null
                        ? exampleLoss
                        : ReverseGradOperations.Add(batchLoss, exampleLoss);
                }

                ReverseGradOperations.DivideScalar(batchLoss!, examples.Count).Backward();
            }

            optimizer.Step();
        }
    }

    public static AdaptiveTrainingReport TrainAndCompare(
        LayaDecisionHead<float, float> head,
        IReadOnlyList<AdaptiveTrainingExample> trainingExamples,
        IReadOnlyList<AdaptiveTrainingExample> holdoutExamples,
        int epochs = DefaultEpochs,
        float learningRate = DefaultLearningRate)
    {
        ArgumentNullException.ThrowIfNull(head);
        ArgumentNullException.ThrowIfNull(trainingExamples);
        ArgumentNullException.ThrowIfNull(holdoutExamples);
        EnsureQueryDisjoint(trainingExamples, holdoutExamples);

        var baseline = Evaluate(head, holdoutExamples);
        Update(head, trainingExamples, epochs, learningRate);
        var trained = Evaluate(head, holdoutExamples);
        return new AdaptiveTrainingReport(baseline, trained, trainingExamples.Count, holdoutExamples.Count);
    }

    public static AdaptiveChoiceMetrics Evaluate(
        LayaDecisionHead<float, float> head,
        IReadOnlyList<AdaptiveTrainingExample> examples)
    {
        ArgumentNullException.ThrowIfNull(head);
        ArgumentNullException.ThrowIfNull(examples);
        if (GradientUtils.IsGradEnabled)
            throw new InvalidOperationException("Adaptive choice evaluation must run outside GradientUtils.Grad().");
        if (examples.Count == 0)
            throw new ArgumentException("At least one example is required for adaptive evaluation.", nameof(examples));

        var correct = 0;
        var predictedRelevant = 0;
        var trueRelevant = 0;
        var truePositive = 0;
        foreach (var example in examples)
        {
            ValidateExample(head, example);
            var hidden = ReverseGradTensor<float>.FromMatrix(
                (float[])example.Features.Clone(), example.SequenceLength, example.HiddenSize);
            var logits = head.ForwardChoiceLogits(
                hidden, LayaQuestionType.Choice, example.MarkerPositions, example.SequenceLength);
            logits.Data.TryGetSpan(out var values);
            var predicted = values[0] >= values[1] ? 0 : 1;
            if (predicted == example.Target)
                correct++;
            if (predicted == 0)
                predictedRelevant++;
            if (example.Target == 0)
            {
                trueRelevant++;
                if (predicted == 0)
                    truePositive++;
            }
        }

        var precision = predictedRelevant == 0 ? 0d : (double)truePositive / predictedRelevant;
        var recall = trueRelevant == 0 ? 0d : (double)truePositive / trueRelevant;
        var f1 = precision + recall == 0d ? 0d : 2d * precision * recall / (precision + recall);
        return new AdaptiveChoiceMetrics(
            examples.Count,
            correct,
            predictedRelevant,
            trueRelevant,
            (double)correct / examples.Count,
            precision,
            recall,
            f1);
    }

    public static IReadOnlyList<AdaptiveObservedChoice> Observe(
        LayaDecisionHead<float, float> head,
        IReadOnlyList<AdaptiveTrainingExample> examples,
        LayaCalibration calibration)
    {
        ArgumentNullException.ThrowIfNull(head);
        ArgumentNullException.ThrowIfNull(examples);
        ArgumentNullException.ThrowIfNull(calibration);
        if (examples.Count == 0)
            throw new ArgumentException("At least one example is required for adaptive observation.", nameof(examples));

        var temperature = calibration.Resolve(LayaQuestionType.Choice, 2);
        var observed = new List<AdaptiveObservedChoice>(examples.Count);
        foreach (var example in examples)
        {
            ValidateExample(head, example);
            var hidden = ReverseGradTensor<float>.FromMatrix(
                (float[])example.Features.Clone(), example.SequenceLength, example.HiddenSize);
            var output = head.Forward(hidden, LayaQuestionType.Choice, example.MarkerPositions, example.SequenceLength);
            var values = output.Logits;
            var predicted = values[0] >= values[1] ? 0 : 1;
            var logits = new[] { values[0], values[1] };
            var probabilities = LayaCalibration.SoftmaxAtTemperature(logits, 2, temperature.Scale);
            var confidence = LayaCalibration.AnswerConfidence(probabilities, 2);
            observed.Add(new AdaptiveObservedChoice(example.Target, predicted, confidence));
        }

        return observed;
    }

    static IReadOnlyList<Parameter<float>> ChoiceParameters(LayaDecisionHead<float, float> head)
    {
        var parameters = new List<Parameter<float>>();
        parameters.AddRange(head.typeEmb.GetParameters().Values);
        foreach (var layer in head.HeadLayers)
            parameters.AddRange(layer.GetParameters().Values);
        parameters.AddRange(head.scorerNorm.GetParameters().Values);
        parameters.AddRange(head.scorerHidden.GetParameters().Values);
        parameters.AddRange(head.scorerOut.GetParameters().Values);
        return parameters;
    }

    internal static void ValidateExample(LayaDecisionHead<float, float> head, AdaptiveTrainingExample example)
    {
        ArgumentNullException.ThrowIfNull(example);
        ArgumentNullException.ThrowIfNull(example.Features);
        ArgumentNullException.ThrowIfNull(example.MarkerPositions);
        ArgumentException.ThrowIfNullOrWhiteSpace(example.Query);
        ArgumentException.ThrowIfNullOrWhiteSpace(example.ChunkId);
        if (example.Target is < 0 or > 1)
            throw new ArgumentOutOfRangeException(nameof(example), example.Target, "Binary choice targets must be 0 or 1.");
        if (example.SequenceLength <= 0 || example.HiddenSize != head.HiddenSize
            || example.Features.Length != (long)example.SequenceLength * example.HiddenSize)
            throw new ArgumentException("Example features must match [sequenceLength, head.HiddenSize].", nameof(example));
        if (example.MarkerPositions.Length != 2
            || example.MarkerPositions[0] == example.MarkerPositions[1]
            || example.MarkerPositions.Any(marker => marker < 0 || marker >= example.SequenceLength))
            throw new ArgumentException("Binary relevance examples require two valid option markers.", nameof(example));
        if (example.Features.Any(value => !float.IsFinite(value)))
            throw new ArgumentException("Example feature values must be finite.", nameof(example));
    }

    static void EnsureQueryDisjoint(
        IReadOnlyList<AdaptiveTrainingExample> trainingExamples,
        IReadOnlyList<AdaptiveTrainingExample> holdoutExamples)
    {
        var queries = trainingExamples.Select(example => example.Query).ToHashSet(StringComparer.Ordinal);
        if (holdoutExamples.Any(example => queries.Contains(example.Query)))
            throw new ArgumentException("Training and holdout examples must use disjoint queries.", nameof(holdoutExamples));
    }

    public static void UpdateAct(
        LayaDecisionHead<float, float> head,
        IReadOnlyList<AdaptiveTrainingExample> examples,
        int epochs = DefaultEpochs,
        float learningRate = DefaultLearningRate)
        => UpdateAction(head, examples, epochs, learningRate);

    public static void UpdateAction(
        LayaDecisionHead<float, float> head,
        IReadOnlyList<AdaptiveTrainingExample> examples,
        int epochs = DefaultEpochs,
        float learningRate = DefaultLearningRate)
    {
        ArgumentNullException.ThrowIfNull(head);
        ArgumentNullException.ThrowIfNull(examples);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(epochs);
        if (!float.IsFinite(learningRate) || learningRate <= 0f)
            throw new ArgumentOutOfRangeException(nameof(learningRate));
        if (GradientUtils.IsGradEnabled)
            throw new InvalidOperationException("AdaptiveTraining.UpdateAct owns its GradientUtils.Grad() scope.");
        if (examples.Count == 0)
            throw new ArgumentException("At least one example is required for an adaptive update.", nameof(examples));

        foreach (var example in examples)
            ValidateExample(head, example);

        using var optimizer = new Adam<float>(learningRate);
        optimizer.AddParameterGroup(ActParameters(head));
        var loss = new CrossEntropyLoss<float>();

        for (var epoch = 0; epoch < epochs; epoch++)
        {
            optimizer.ZeroGrad();
            using (GradientUtils.Grad())
            {
                ReverseGradTensor<float>? batchLoss = null;
                foreach (var example in examples)
                {
                    var hidden = ReverseGradTensor<float>.FromMatrix(
                        (float[])example.Features.Clone(), example.SequenceLength, example.HiddenSize);
                    var logits = head.ForwardActLogits(
                        hidden, LayaQuestionType.Choice, example.MarkerPositions, example.SequenceLength);
                    var exampleLoss = loss.Forward(logits, [example.Target]);
                    batchLoss = batchLoss is null
                        ? exampleLoss
                        : ReverseGradOperations.Add(batchLoss, exampleLoss);
                }

                ReverseGradOperations.DivideScalar(batchLoss!, examples.Count).Backward();
            }

            optimizer.Step();
        }
    }

    public static AdaptiveTrainingReport TrainActAndCompare(
        LayaDecisionHead<float, float> head,
        IReadOnlyList<AdaptiveTrainingExample> trainingExamples,
        IReadOnlyList<AdaptiveTrainingExample> holdoutExamples,
        int epochs = DefaultEpochs,
        float learningRate = DefaultLearningRate)
        => TrainActionAndCompare(head, trainingExamples, holdoutExamples, epochs, learningRate);

    public static AdaptiveTrainingReport TrainActionAndCompare(
        LayaDecisionHead<float, float> head,
        IReadOnlyList<AdaptiveTrainingExample> trainingExamples,
        IReadOnlyList<AdaptiveTrainingExample> holdoutExamples,
        int epochs = DefaultEpochs,
        float learningRate = DefaultLearningRate)
    {
        ArgumentNullException.ThrowIfNull(head);
        ArgumentNullException.ThrowIfNull(trainingExamples);
        ArgumentNullException.ThrowIfNull(holdoutExamples);
        EnsureQueryDisjoint(trainingExamples, holdoutExamples);

        var baseline = EvaluateAct(head, holdoutExamples);
        UpdateAct(head, trainingExamples, epochs, learningRate);
        var trained = EvaluateAct(head, holdoutExamples);
        return new AdaptiveTrainingReport(baseline, trained, trainingExamples.Count, holdoutExamples.Count);
    }

    public static AdaptiveChoiceMetrics EvaluateAct(
        LayaDecisionHead<float, float> head,
        IReadOnlyList<AdaptiveTrainingExample> examples)
        => EvaluateAction(head, examples);

    public static AdaptiveChoiceMetrics EvaluateAction(
        LayaDecisionHead<float, float> head,
        IReadOnlyList<AdaptiveTrainingExample> examples)
    {
        ArgumentNullException.ThrowIfNull(head);
        ArgumentNullException.ThrowIfNull(examples);
        if (GradientUtils.IsGradEnabled)
            throw new InvalidOperationException("Adaptive action evaluation must run outside GradientUtils.Grad().");
        if (examples.Count == 0)
            throw new ArgumentException("At least one example is required for adaptive evaluation.", nameof(examples));

        var correct = 0;
        var predictedProceed = 0;
        var trueProceed = 0;
        var truePositive = 0;
        foreach (var example in examples)
        {
            ValidateExample(head, example);
            var hidden = ReverseGradTensor<float>.FromMatrix(
                (float[])example.Features.Clone(), example.SequenceLength, example.HiddenSize);
            var logits = head.ForwardActLogits(
                hidden, LayaQuestionType.Choice, example.MarkerPositions, example.SequenceLength);
            logits.Data.TryGetSpan(out var values);
            var predicted = values[0] >= values[1] ? 0 : 1;
            if (predicted == example.Target)
                correct++;
            if (predicted == 0)
                predictedProceed++;
            if (example.Target == 0)
            {
                trueProceed++;
                if (predicted == 0)
                    truePositive++;
            }
        }

        var precision = predictedProceed == 0 ? 0d : (double)truePositive / predictedProceed;
        var recall = trueProceed == 0 ? 0d : (double)truePositive / trueProceed;
        var f1 = precision + recall == 0d ? 0d : 2d * precision * recall / (precision + recall);
        return new AdaptiveChoiceMetrics(
            examples.Count,
            correct,
            predictedProceed,
            trueProceed,
            (double)correct / examples.Count,
            precision,
            recall,
            f1);
    }

    public static void UpdateJoint(
        LayaDecisionHead<float, float> head,
        IReadOnlyList<AdaptiveTrainingExample> choiceExamples,
        IReadOnlyList<AdaptiveTrainingExample> actionExamples,
        float choiceWeight = 1f,
        float actionWeight = 1f,
        int epochs = DefaultEpochs,
        float learningRate = DefaultLearningRate)
    {
        ArgumentNullException.ThrowIfNull(head);
        ArgumentNullException.ThrowIfNull(choiceExamples);
        ArgumentNullException.ThrowIfNull(actionExamples);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(epochs);
        if (!float.IsFinite(learningRate) || learningRate <= 0f)
            throw new ArgumentOutOfRangeException(nameof(learningRate));
        if (!float.IsFinite(choiceWeight) || choiceWeight < 0f)
            throw new ArgumentOutOfRangeException(nameof(choiceWeight));
        if (!float.IsFinite(actionWeight) || actionWeight < 0f)
            throw new ArgumentOutOfRangeException(nameof(actionWeight));
        if (choiceWeight <= 0f && actionWeight <= 0f)
            throw new ArgumentException("At least one joint loss weight must be positive.");
        if (choiceWeight > 0f && choiceExamples.Count == 0)
            throw new ArgumentException("Choice examples are required when choiceWeight is positive.", nameof(choiceExamples));
        if (actionWeight > 0f && actionExamples.Count == 0)
            throw new ArgumentException("Action examples are required when actionWeight is positive.", nameof(actionExamples));
        if (GradientUtils.IsGradEnabled)
            throw new InvalidOperationException("AdaptiveTraining.UpdateJoint owns its GradientUtils.Grad() scope.");

        foreach (var example in choiceExamples)
            ValidateExample(head, example);
        foreach (var example in actionExamples)
            ValidateExample(head, example);

        var parameters = new List<Parameter<float>>();
        var seen = new HashSet<Parameter<float>>();
        foreach (var parameter in ChoiceParameters(head))
            if (seen.Add(parameter))
                parameters.Add(parameter);
        foreach (var parameter in ActParameters(head))
            if (seen.Add(parameter))
                parameters.Add(parameter);

        using var optimizer = new Adam<float>(learningRate);
        optimizer.AddParameterGroup(parameters);
        var loss = new CrossEntropyLoss<float>();

        for (var epoch = 0; epoch < epochs; epoch++)
        {
            optimizer.ZeroGrad();
            using (GradientUtils.Grad())
            {
                ReverseGradTensor<float>? totalLoss = null;

                if (choiceWeight > 0f)
                {
                    ReverseGradTensor<float>? choiceLoss = null;
                    foreach (var example in choiceExamples)
                    {
                        var hidden = ReverseGradTensor<float>.FromMatrix(
                            (float[])example.Features.Clone(), example.SequenceLength, example.HiddenSize);
                        var logits = head.ForwardChoiceLogits(
                            hidden, LayaQuestionType.Choice, example.MarkerPositions, example.SequenceLength);
                        var exampleLoss = loss.Forward(logits, [example.Target]);
                        choiceLoss = choiceLoss is null
                            ? exampleLoss
                            : ReverseGradOperations.Add(choiceLoss, exampleLoss);
                    }

                    var weightedChoice = ReverseGradOperations.DivideScalar(
                        ReverseGradOperations.DivideScalar(choiceLoss!, choiceExamples.Count), 1f / choiceWeight);
                    totalLoss = weightedChoice;
                }

                if (actionWeight > 0f)
                {
                    ReverseGradTensor<float>? actionLoss = null;
                    foreach (var example in actionExamples)
                    {
                        var hidden = ReverseGradTensor<float>.FromMatrix(
                            (float[])example.Features.Clone(), example.SequenceLength, example.HiddenSize);
                        var logits = head.ForwardActLogits(
                            hidden, LayaQuestionType.Choice, example.MarkerPositions, example.SequenceLength,
                            detachSharedRepresentation: false);
                        var exampleLoss = loss.Forward(logits, [example.Target]);
                        actionLoss = actionLoss is null
                            ? exampleLoss
                            : ReverseGradOperations.Add(actionLoss, exampleLoss);
                    }

                    var weightedAction = ReverseGradOperations.DivideScalar(
                        ReverseGradOperations.DivideScalar(actionLoss!, actionExamples.Count), 1f / actionWeight);
                    totalLoss = totalLoss is null
                        ? weightedAction
                        : ReverseGradOperations.Add(totalLoss, weightedAction);
                }

                totalLoss!.Backward();
            }

            optimizer.Step();
        }
    }

    public static AdaptiveJointTrainingReport TrainJointAndCompare(
        LayaDecisionHead<float, float> head,
        IReadOnlyList<AdaptiveTrainingExample> choiceTrainingExamples,
        IReadOnlyList<AdaptiveTrainingExample> actionTrainingExamples,
        IReadOnlyList<AdaptiveTrainingExample> choiceHoldoutExamples,
        IReadOnlyList<AdaptiveTrainingExample> actionHoldoutExamples,
        float choiceWeight = 1f,
        float actionWeight = 1f,
        int epochs = DefaultEpochs,
        float learningRate = DefaultLearningRate)
    {
        ArgumentNullException.ThrowIfNull(head);
        ArgumentNullException.ThrowIfNull(choiceTrainingExamples);
        ArgumentNullException.ThrowIfNull(actionTrainingExamples);
        ArgumentNullException.ThrowIfNull(choiceHoldoutExamples);
        ArgumentNullException.ThrowIfNull(actionHoldoutExamples);
        EnsureQueryDisjoint(choiceTrainingExamples, choiceHoldoutExamples);
        EnsureQueryDisjoint(actionTrainingExamples, actionHoldoutExamples);

        var choiceBaseline = Evaluate(head, choiceHoldoutExamples);
        var actionBaseline = EvaluateAction(head, actionHoldoutExamples);
        UpdateJoint(
            head, choiceTrainingExamples, actionTrainingExamples, choiceWeight, actionWeight, epochs, learningRate);
        var choiceTrained = Evaluate(head, choiceHoldoutExamples);
        var actionTrained = EvaluateAction(head, actionHoldoutExamples);

        return new AdaptiveJointTrainingReport(
            choiceBaseline,
            choiceTrained,
            actionBaseline,
            actionTrained,
            choiceTrainingExamples.Count,
            actionTrainingExamples.Count,
            choiceHoldoutExamples.Count,
            actionHoldoutExamples.Count);
    }

    static IReadOnlyList<Parameter<float>> ActParameters(LayaDecisionHead<float, float> head)
    {
        var parameters = new List<Parameter<float>>();
        parameters.AddRange(head.actInput.GetParameters().Values);
        parameters.AddRange(head.actOut.GetParameters().Values);
        return parameters;
    }
}
