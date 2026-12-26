using System.Numerics.Tensors;

namespace Nivara.AI;

static class VdmChoicePolicy
{
    internal readonly record struct EvaluatedExample(
        int PredictedIndex,
        int Label,
        double Confidence,
        bool IsNoneWin,
        bool IsCorrect,
        double LabelProbability,
        double BrierScore);

    readonly record struct ThresholdMetrics(int AnsweredCount, double Coverage, double AnsweredAccuracy);

    internal static double[] Softmax(ReadOnlySpan<float> logits, double temperature)
    {
        double max = double.NegativeInfinity;
        for (int i = 0; i < logits.Length; i++)
        {
            double scaled = logits[i] / temperature;
            if (scaled > max) max = scaled;
        }

        var exps = new double[logits.Length];
        double sum = 0;
        for (int i = 0; i < logits.Length; i++)
        {
            exps[i] = Math.Exp(logits[i] / temperature - max);
            sum += exps[i];
        }

        if (sum <= 0d || !double.IsFinite(sum))
            throw new InvalidOperationException("Softmax produced a non-finite probability mass.");

        var probs = new double[logits.Length];
        for (int i = 0; i < logits.Length; i++)
            probs[i] = exps[i] / sum;
        return probs;
    }

    internal static double[] Softmax(ReadOnlySpan<double> logits, double temperature)
    {
        double max = double.NegativeInfinity;
        for (int i = 0; i < logits.Length; i++)
        {
            var scaled = logits[i] / temperature;
            if (scaled > max) max = scaled;
        }

        var probs = new double[logits.Length];
        double sum = 0d;
        for (int i = 0; i < logits.Length; i++)
        {
            var value = Math.Exp((logits[i] / temperature) - max);
            probs[i] = value;
            sum += value;
        }

        if (sum <= 0d || !double.IsFinite(sum))
            throw new InvalidOperationException("Softmax produced a non-finite probability mass.");

        for (int i = 0; i < probs.Length; i++)
            probs[i] /= sum;
        return probs;
    }

    internal static int ArgMax(ReadOnlySpan<double> values)
        => ArgMax(values, values.Length);

    internal static int ArgMax(ReadOnlySpan<double> values, int length)
    {
        int best = 0;
        for (int i = 1; i < length; i++)
            if (values[i] > values[best]) best = i;
        return best;
    }

    internal static bool IsNone(string option)
        => string.Equals(option, "none", StringComparison.OrdinalIgnoreCase)
        || string.Equals(option, "no_match", StringComparison.OrdinalIgnoreCase);

    internal static string[] CopyLinearOptions(IReadOnlyList<string> options, bool includeNone)
    {
        ArgumentNullException.ThrowIfNull(options);
        var list = new List<string>(options.Count + 1);
        var seen = new HashSet<string>(StringComparer.Ordinal);
        int noneCount = 0;
        for (int i = 0; i < options.Count; i++)
        {
            if (string.IsNullOrWhiteSpace(options[i]))
                throw new ArgumentException("Option must not be empty.", nameof(options));

            string label = options[i];
            if (!seen.Add(label))
                throw new ArgumentException($"Duplicate option '{label}' is not allowed.", nameof(options));
            if (IsNone(label))
                noneCount++;
            list.Add(label);
        }

        if (includeNone && noneCount == 0)
        {
            list.Add("none");
            noneCount = 1;
        }

        if (noneCount > 1)
            throw new ArgumentException("At most one none/no_match option is allowed.", nameof(options));
        if (list.Count < 2)
            throw new ArgumentException("At least two options are required.", nameof(options));
        return list.ToArray();
    }

    internal static string[] CopyCosineLabels(IReadOnlyList<string> labels, string paramName)
    {
        ArgumentNullException.ThrowIfNull(labels);
        var copy = new string[labels.Count];
        var seen = new HashSet<string>(StringComparer.Ordinal);
        for (int i = 0; i < labels.Count; i++)
        {
            var label = labels[i];
            if (label is null)
                throw new ArgumentException("Option labels must not contain null.", paramName);
            if (string.IsNullOrWhiteSpace(label))
                throw new ArgumentException("Option must not be empty.", paramName);
            if (IsNone(label))
                throw new ArgumentException("Option labels must not include 'none'/'no_match'; the head adds a none outcome implicitly.", paramName);
            if (!seen.Add(label))
                throw new ArgumentException($"Duplicate option '{label}' is not allowed.", paramName);
            copy[i] = label;
        }

        return copy;
    }

    internal static void ValidateTemperature(double value, string paramName)
    {
        if (!double.IsFinite(value) || value <= 0d)
            throw new ArgumentOutOfRangeException(paramName, value, "Temperature must be finite and positive.");
    }

    internal static void ValidateAbstentionThreshold(double value, string paramName)
    {
        if (!double.IsFinite(value) || value < 0d || value > 1d)
            throw new ArgumentOutOfRangeException(paramName, value, "Abstention threshold must be finite and in [0, 1].");
    }

    internal static void ValidatePositiveFinite(double value, string paramName)
    {
        if (!double.IsFinite(value) || value <= 0d)
            throw new ArgumentOutOfRangeException(paramName, "Value must be finite and positive.");
    }

    internal static void ValidateLearningRate(float value, string paramName)
    {
        if (!float.IsFinite(value) || value <= 0f)
            throw new ArgumentOutOfRangeException(paramName, value, "Learning rate must be finite and positive.");
    }

    internal static void ValidateFinite(double value, string paramName)
    {
        if (!double.IsFinite(value))
            throw new ArgumentOutOfRangeException(paramName, "Value must be finite.");
    }

    internal static void ValidateFinite(ReadOnlySpan<float> values, string paramName)
    {
        if (values.Length != 0 && !TensorPrimitives.IsFiniteAll(values))
            throw new ArgumentException("Embedding values must be finite.", paramName);
    }

    internal static void RequireFiniteLogits(ReadOnlySpan<float> logits)
    {
        if (logits.Length != 0 && !TensorPrimitives.IsFiniteAll(logits))
            throw new InvalidOperationException("Choice head produced non-finite logits.");
    }

    internal static void ValidateObjective(double? minAccuracy, double? minCoverage)
    {
        bool hasAccuracy = minAccuracy.HasValue;
        bool hasCoverage = minCoverage.HasValue;
        if (hasAccuracy == hasCoverage)
            throw new ArgumentException("Specify exactly one of minAccuracy or minCoverage.");

        double value = hasAccuracy ? minAccuracy!.Value : minCoverage!.Value;
        string name = hasAccuracy ? nameof(minAccuracy) : nameof(minCoverage);
        if (!double.IsFinite(value) || value < 0d || value > 1d)
            throw new ArgumentOutOfRangeException(name, value, "Target must be finite and in [0, 1].");
    }

    internal static VdmThresholdSelection SelectAbstentionThreshold(
        EvaluatedExample[] rows,
        double? minAccuracy,
        double? minCoverage)
    {
        ValidateObjective(minAccuracy, minCoverage);

        var candidates = BuildThresholdCandidates(rows);
        VdmThresholdSelection? best = null;
        foreach (var threshold in candidates)
        {
            var metrics = EvaluateThreshold(rows, threshold);
            if (minAccuracy.HasValue)
            {
                if (metrics.AnsweredCount == 0 || metrics.AnsweredAccuracy + 1e-12 < minAccuracy.Value)
                    continue;
                if (best is null
                    || metrics.Coverage > best.Coverage + 1e-12
                    || (Math.Abs(metrics.Coverage - best.Coverage) <= 1e-12 && metrics.AnsweredAccuracy > best.AnsweredAccuracy + 1e-12)
                    || (Math.Abs(metrics.Coverage - best.Coverage) <= 1e-12 && Math.Abs(metrics.AnsweredAccuracy - best.AnsweredAccuracy) <= 1e-12 && threshold < best.Threshold!.Value))
                {
                    best = new VdmThresholdSelection(
                        Threshold: threshold,
                        ExampleCount: rows.Length,
                        AnsweredCount: metrics.AnsweredCount,
                        Coverage: metrics.Coverage,
                        AnsweredAccuracy: metrics.AnsweredAccuracy,
                        Found: true,
                        Applied: false,
                        TargetAccuracy: minAccuracy,
                        TargetCoverage: null);
                }
            }
            else
            {
                if (metrics.Coverage + 1e-12 < minCoverage!.Value)
                    continue;
                if (best is null
                    || metrics.AnsweredAccuracy > best.AnsweredAccuracy + 1e-12
                    || (Math.Abs(metrics.AnsweredAccuracy - best.AnsweredAccuracy) <= 1e-12 && threshold > best.Threshold!.Value + 1e-12))
                {
                    best = new VdmThresholdSelection(
                        Threshold: threshold,
                        ExampleCount: rows.Length,
                        AnsweredCount: metrics.AnsweredCount,
                        Coverage: metrics.Coverage,
                        AnsweredAccuracy: metrics.AnsweredAccuracy,
                        Found: true,
                        Applied: false,
                        TargetAccuracy: null,
                        TargetCoverage: minCoverage);
                }
            }
        }

        if (best is null)
        {
            var baseline = EvaluateThreshold(rows, 0.0);
            return new VdmThresholdSelection(
                Threshold: null,
                ExampleCount: rows.Length,
                AnsweredCount: baseline.AnsweredCount,
                Coverage: baseline.Coverage,
                AnsweredAccuracy: baseline.AnsweredAccuracy,
                Found: false,
                Applied: false,
                TargetAccuracy: minAccuracy,
                TargetCoverage: minCoverage);
        }

        return best;
    }

    internal static VdmCalibrationDiagnostics EvaluateCalibration(
        EvaluatedExample[] rows,
        double? abstentionThreshold,
        int binCount)
    {
        if (binCount < 1)
            throw new ArgumentOutOfRangeException(nameof(binCount), binCount, "Bin count must be at least 1.");

        double activeThreshold = abstentionThreshold ?? 0.0;
        var answered = new List<(double Confidence, bool Correct, double LabelProbability, double BrierScore)>(rows.Length);
        for (int i = 0; i < rows.Length; i++)
        {
            var row = rows[i];
            if (row.IsNoneWin || row.Confidence < activeThreshold)
                continue;
            answered.Add((row.Confidence, row.IsCorrect, row.LabelProbability, row.BrierScore));
        }

        int answeredCount = answered.Count;
        double coverage = rows.Length == 0 ? 0.0 : answeredCount / (double)rows.Length;
        int correctAnswered = 0;
        double brierSum = 0.0;
        double nllSum = 0.0;
        for (int i = 0; i < answered.Count; i++)
        {
            if (answered[i].Correct) correctAnswered++;
            brierSum += answered[i].BrierScore;
            nllSum += -Math.Log(Math.Max(answered[i].LabelProbability, double.Epsilon));
        }
        double answeredAccuracy = answeredCount == 0 ? 0.0 : correctAnswered / (double)answeredCount;
        double brierScore = answeredCount == 0 ? 0.0 : brierSum / answeredCount;
        double meanNll = answeredCount == 0 ? 0.0 : nllSum / answeredCount;

        var bins = new VdmReliabilityBin[binCount];
        double ece = 0.0;
        for (int b = 0; b < binCount; b++)
        {
            double start = (double)b / binCount;
            double end = (double)(b + 1) / binCount;
            int count = 0;
            double confidenceSum = 0.0;
            int correctCount = 0;
            for (int i = 0; i < answered.Count; i++)
            {
                double c = answered[i].Confidence;
                bool inBin = b == binCount - 1
                    ? c >= start && c <= end
                    : c >= start && c < end;
                if (!inBin)
                    continue;
                count++;
                confidenceSum += c;
                if (answered[i].Correct)
                    correctCount++;
            }

            double avgConfidence = count == 0 ? 0.0 : confidenceSum / count;
            double accuracy = count == 0 ? 0.0 : correctCount / (double)count;
            bins[b] = new VdmReliabilityBin(start, end, count, avgConfidence, accuracy);
            if (count > 0 && answeredCount > 0)
                ece += (Math.Abs(avgConfidence - accuracy) * count) / answeredCount;
        }

        return new VdmCalibrationDiagnostics(
            ExampleCount: rows.Length,
            AnsweredCount: answeredCount,
            Coverage: coverage,
            AnsweredAccuracy: answeredAccuracy,
            ExpectedCalibrationError: ece,
            BrierScore: brierScore,
            MeanNegativeLogLikelihood: meanNll,
            Bins: bins);
    }

    static double[] BuildThresholdCandidates(EvaluatedExample[] rows)
    {
        var set = new SortedSet<double> { 0.0 };
        for (int i = 0; i < rows.Length; i++)
        {
            if (!rows[i].IsNoneWin)
                set.Add(rows[i].Confidence);
        }
        return set.ToArray();
    }

    static ThresholdMetrics EvaluateThreshold(EvaluatedExample[] rows, double threshold)
    {
        int answeredCount = 0;
        int correctCount = 0;
        for (int i = 0; i < rows.Length; i++)
        {
            var row = rows[i];
            if (row.IsNoneWin || row.Confidence < threshold)
                continue;
            answeredCount++;
            if (row.IsCorrect)
                correctCount++;
        }

        double coverage = rows.Length == 0 ? 0.0 : answeredCount / (double)rows.Length;
        double answeredAccuracy = answeredCount == 0 ? 0.0 : correctCount / (double)answeredCount;
        return new ThresholdMetrics(answeredCount, coverage, answeredAccuracy);
    }
}
