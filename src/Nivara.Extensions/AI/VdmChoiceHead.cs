using Nivara.AutoDiff;
using Nivara.AutoDiff.Nn;
using Nivara.AutoDiff.Nn.Initializers;
using Nivara.AutoDiff.Nn.Functional;
using Nivara.AutoDiff.Optimizer;
using Nivara.AutoDiff.Utilities;
using System.Buffers;
using System.Threading.Tasks;

namespace Nivara.AI;

/// <summary>
/// Venn-VDM-like linear choice family: multinomial logistic regression over frozen embedding vectors.
/// Reader is frozen (MEAI); only this head learns. Mirrors Venn's linear family:
/// scores per named option via a linear map, softmax probabilities. Supports an explicit
/// "none/no_match" option (Venn-style abstention path) when included in options, an inference-time
/// softmax temperature, and an optional confidence abstention threshold.
/// </summary>
public sealed class VdmLinearChoiceHead : IVdmChoiceHead, IDisposable
{
    const double FitLogTemperatureMin = -5.0;
    const double FitLogTemperatureMax = 5.0;
    const int FitGridSteps = 200;
    const int FitRefineIterations = 80;
    const int ParallelNllElementThreshold = 8192;

    readonly Linear<float> linear;
    readonly Adam<float> optimizer;
    readonly CrossEntropyLoss<float> lossFn = new(Reduction.Mean);

    double temperature;
    double? abstentionThreshold;
    bool isCalibrated;

    /// <summary>
    /// Initializes a new linear choice head.
    /// </summary>
    /// <param name="dimensions">Embedding dimension.</param>
    /// <param name="options">Named options the head scores.</param>
    /// <param name="learningRate">Adam learning rate used by <see cref="Train(IReadOnlyList{LabeledExample}, int)"/>.</param>
    /// <param name="includeNone">Whether to append an explicit <c>none</c> option when none is listed.</param>
    /// <param name="temperature">Positive finite softmax temperature applied to logits at prediction time. Defaults to <c>1.0</c> (unscaled).</param>
    /// <param name="abstentionThreshold">Optional confidence threshold in <c>[0, 1]</c>; predictions whose top probability is strictly below it abstain. Defaults to disabled.</param>
    public VdmLinearChoiceHead(
        int dimensions,
        IReadOnlyList<string> options,
        float learningRate = 0.01f,
        bool includeNone = false,
        double temperature = 1.0,
        double? abstentionThreshold = null)
        : this(dimensions, options, learningRate, includeNone, temperature, abstentionThreshold, weightInitializer: null)
    {
    }

    internal VdmLinearChoiceHead(int dimensions, IReadOnlyList<string> options, int weightSeed, float learningRate = 0.01f)
        : this(dimensions, options, learningRate, includeNone: false, temperature: 1.0, abstentionThreshold: null,
            new KaimingUniformInitializer<float>(weightSeed))
    {
    }

    VdmLinearChoiceHead(
        int dimensions,
        IReadOnlyList<string> options,
        float learningRate,
        bool includeNone,
        double temperature,
        double? abstentionThreshold,
        IInitializer<float>? weightInitializer)
    {
        if (dimensions <= 0) throw new ArgumentOutOfRangeException(nameof(dimensions));
        ArgumentNullException.ThrowIfNull(options);
        ValidateTemperature(temperature, nameof(temperature));
        if (abstentionThreshold.HasValue)
            ValidateAbstentionThreshold(abstentionThreshold.Value, nameof(abstentionThreshold));
        var list = options.ToList();
        if (includeNone && !list.Any(o => IsNone(o)))
            list.Add("none");
        if (list.Count < 2) throw new ArgumentException("At least two options are required.", nameof(options));

        Dimensions = dimensions;
        Options = list.ToArray();
        this.temperature = temperature;
        this.abstentionThreshold = abstentionThreshold;
        linear = weightInitializer is null
            ? new Linear<float>(dimensions, Options.Count)
            : new Linear<float>(dimensions, Options.Count, bias: true, weightInitializer);
        optimizer = new Adam<float>(learningRate);
        optimizer.AddParameterGroup(linear.GetParameters().Values);
    }

    /// <summary>Gets the embedding dimension.</summary>
    public int Dimensions { get; }
    /// <summary>Gets the named options.</summary>
    public IReadOnlyList<string> Options { get; }
    /// <summary>Gets the active softmax temperature applied to logits at prediction time.</summary>
    public double Temperature => temperature;
    /// <summary>Gets the confidence abstention threshold, or <c>null</c> when disabled.</summary>
    public double? AbstentionThreshold => abstentionThreshold;
    /// <summary>
    /// Gets or sets the choice label returned when threshold abstention triggers and no none/no_match option is modeled.
    /// When <c>null</c> (default), the argmax label is kept and <see cref="VdmChoiceDecision.Abstained"/> signals abstention.
    /// </summary>
    public string? ThresholdAbstentionChoice { get; init; }
    /// <summary>
    /// Gets a value indicating whether a temperature calibration transform has been fitted and applied to this head.
    /// This means calibrated temperature scaling is applied; it does not claim ECE/bootstrap/report-backed certification.
    /// </summary>
    public bool IsCalibrated => isCalibrated;

    /// <summary>Predicts a Venn-like choice answer (probabilities conditioned on listed options).</summary>
    public VdmChoiceDecision Predict(ReadOnlyMemory<float> embedding)
    {
        var logits = ForwardLogits(embedding);
        var probs = Softmax(logits, temperature);
        int best = ArgMax(probs);
        var probabilities = new Dictionary<string, double>(StringComparer.Ordinal);
        for (int i = 0; i < Options.Count; i++)
            probabilities[Options[i]] = probs[i];

        string bestOption = Options[best];
        double confidence = probs[best];
        double noneProbability = 0.0;
        int noneIndex = -1;
        for (int i = 0; i < Options.Count; i++)
        {
            if (IsNone(Options[i]))
            {
                noneProbability = probs[i];
                noneIndex = i;
            }
        }

        bool belowThreshold = AbstentionThreshold.HasValue && confidence < AbstentionThreshold.Value;
        bool abstained = IsNone(bestOption) || belowThreshold;
        string choice = belowThreshold
            ? (noneIndex >= 0 ? Options[noneIndex] : (ThresholdAbstentionChoice ?? bestOption))
            : bestOption;

        return new VdmChoiceDecision(
            Choice: choice,
            Confidence: confidence,
            Probabilities: probabilities,
            NoneProbability: noneProbability,
            Abstained: abstained,
            Calibrated: isCalibrated);
    }

    ValueTask<VdmChoiceDecision?> IVdmChoiceHead.DecideAsync(VdmChoiceContext context, CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(context);
        cancellationToken.ThrowIfCancellationRequested();

        if (!context.Options.All(option => Options.Contains(option.Id, StringComparer.Ordinal)))
            return ValueTask.FromResult<VdmChoiceDecision?>(null);

        return ValueTask.FromResult<VdmChoiceDecision?>(Predict(context.StateEmbedding));
    }

    /// <summary>
    /// Fits a post-hoc temperature scaling transform on labeled examples by minimizing mean negative
    /// log-likelihood over <c>log(temperature)</c> in <c>[-5, 5]</c>. Pass held-out examples (not the
    /// training set) for an honest fit. Temperature is inference-only; <see cref="Train(IReadOnlyList{LabeledExample}, int)"/> is unchanged.
    /// </summary>
    /// <param name="examples">Labeled examples used to fit the temperature; each option must be one of <see cref="Options"/>.</param>
    /// <param name="apply">When <c>true</c>, sets <see cref="Temperature"/> and marks the head calibrated; when <c>false</c>, the head is not modified.</param>
    /// <returns>The fitted temperature, example count, fitted and baseline negative log-likelihood, and whether it was applied.</returns>
    public VdmTemperatureCalibration CalibrateTemperature(IReadOnlyList<LabeledExample> examples, bool apply = true)
    {
        ArgumentNullException.ThrowIfNull(examples);
        if (examples.Count < 2)
            throw new ArgumentException("Temperature calibration requires at least two examples.", nameof(examples));

        int columns = Options.Count;
        var logits = new float[examples.Count * columns];
        var labels = new int[examples.Count];
        var distinctLabels = new HashSet<int>();
        for (int i = 0; i < examples.Count; i++)
        {
            var example = examples[i];
            if (example.Embedding.Length != Dimensions)
                throw new ArgumentException($"Example embedding dimension {example.Embedding.Length} does not match {Dimensions}.", nameof(examples));

            int label = IndexOfOption(example.Option);
            if (label < 0)
                throw new ArgumentException($"Unknown option '{example.Option}'.", nameof(examples));

            ForwardLogits(example.Embedding).AsSpan().CopyTo(logits.AsSpan(i * columns, columns));
            labels[i] = label;
            distinctLabels.Add(label);
        }
        if (distinctLabels.Count < 2)
            throw new ArgumentException("Temperature calibration requires at least two distinct target labels.", nameof(examples));

        double baselineNll = NegativeLogLikelihood(logits, columns, labels, 1.0);
        double bestLogTemperature = 0.0;
        double bestNll = baselineNll;
        double step = (FitLogTemperatureMax - FitLogTemperatureMin) / FitGridSteps;
        for (int i = 0; i <= FitGridSteps; i++)
        {
            double logTemperature = FitLogTemperatureMin + i * step;
            double nll = NegativeLogLikelihood(logits, columns, labels, Math.Exp(logTemperature));
            if (nll < bestNll)
            {
                bestNll = nll;
                bestLogTemperature = logTemperature;
            }
        }

        double lo = Math.Max(FitLogTemperatureMin, bestLogTemperature - step);
        double hi = Math.Min(FitLogTemperatureMax, bestLogTemperature + step);
        double refinedLogTemperature = RefineLogTemperature(logits, columns, labels, lo, hi);
        double fittedTemperature = Math.Exp(refinedLogTemperature);
        double fittedNll = NegativeLogLikelihood(logits, columns, labels, fittedTemperature);
        if (!(fittedNll <= bestNll))
        {
            fittedTemperature = Math.Exp(bestLogTemperature);
            fittedNll = bestNll;
        }

        if (apply)
        {
            temperature = fittedTemperature;
            isCalibrated = true;
        }

        return new VdmTemperatureCalibration(
            Temperature: fittedTemperature,
            ExampleCount: examples.Count,
            NegativeLogLikelihood: fittedNll,
            BaselineNegativeLogLikelihood: baselineNll,
            Applied: apply);
    }

    /// <summary>
    /// Selects an abstention confidence threshold on held-out examples for a caller-specified objective.
    /// Pass held-out examples (not the training set) for an honest selection. This is a deterministic,
    /// diagnostics-oriented helper; it does not change the meaning of <see cref="IsCalibrated"/>.
    /// </summary>
    /// <param name="examples">Labeled held-out examples; each option must be one of <see cref="Options"/>.</param>
    /// <param name="minAccuracy">Minimum empirical accuracy on answered rows, in <c>[0, 1]</c>. Specify exactly one objective.</param>
    /// <param name="minCoverage">Minimum coverage (answered / total examples), in <c>[0, 1]</c>. Specify exactly one objective.</param>
    /// <param name="apply">When <c>true</c> and a threshold is found, sets <see cref="AbstentionThreshold"/>; otherwise the head is not modified.</param>
    /// <returns>A result describing the selected threshold and achieved metrics. When no threshold satisfies the objective, <c>Found</c> is <c>false</c> and no mutation occurs.</returns>
    /// <remarks>
    /// Candidate thresholds are <c>0.0</c> plus distinct top confidences of non-none rows. A row is answered at
    /// threshold <c>t</c> when it is not a none/no_match argmax and <c>confidence &gt;= t</c>. Rows where none/no_match
    /// wins are excluded from the answerable pool but counted in <see cref="VdmThresholdSelection.ExampleCount"/>.
    /// For <paramref name="minAccuracy"/>, selection maximizes coverage, then answered accuracy, then prefers a lower threshold.
    /// For <paramref name="minCoverage"/>, selection maximizes answered accuracy, then prefers a higher threshold.
    /// Not-found results report baseline metrics for threshold-disabled evaluation (all non-none rows answered).
    /// </remarks>
    public VdmThresholdSelection SelectAbstentionThreshold(
        IReadOnlyList<LabeledExample> examples,
        double? minAccuracy = null,
        double? minCoverage = null,
        bool apply = false)
    {
        var rows = EvaluateExamples(examples, nameof(examples));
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

        if (apply)
        {
            abstentionThreshold = best.Threshold;
            return best with { Applied = true };
        }

        return best;
    }

    /// <summary>
    /// Computes plain calibration diagnostics over held-out examples using the head's current temperature
    /// and abstention threshold. Pass held-out examples (not the training set) for an honest measurement.
    /// This reports diagnostic values only; it does not certify calibration and does not change the meaning
    /// of <see cref="IsCalibrated"/>.
    /// </summary>
    /// <param name="examples">Labeled held-out examples; each option must be one of <see cref="Options"/>.</param>
    /// <param name="binCount">Number of equal-width reliability bins over <c>[0, 1]</c>.</param>
    /// <returns>Plain diagnostic values including ECE, Brier score, mean NLL, reliability bins, coverage, and answered accuracy.</returns>
    /// <remarks>
    /// Answered rows are rows whose argmax is not none/no_match and whose confidence is not below the current
    /// <see cref="AbstentionThreshold"/>. ECE/Brier/NLL are computed over answered rows only; when no rows are answered,
    /// aggregate metrics are <c>0</c> and bins are returned with zero counts.
    /// </remarks>
    public VdmCalibrationDiagnostics EvaluateCalibration(IReadOnlyList<LabeledExample> examples, int binCount = 10)
    {
        if (binCount < 1)
            throw new ArgumentOutOfRangeException(nameof(binCount), binCount, "Bin count must be at least 1.");

        var rows = EvaluateExamples(examples, nameof(examples));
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

    /// <summary>Computes logits for an embedding.</summary>
    public float[] ForwardLogits(ReadOnlyMemory<float> embedding)
    {
        if (embedding.Length != Dimensions)
            throw new ArgumentException($"Embedding dimension {embedding.Length} does not match head dimension {Dimensions}.");

        var input = ReverseGradTensor<float>.FromMatrix(embedding.ToArray(), 1, Dimensions, requiresGrad: false);
        var logits = linear.Forward(input);
        return logits.Data.ToArray();
    }

    /// <summary>
    /// Trains on labeled (embedding, option) examples with cross-entropy.
    /// Frozen reader, learned head (Venn linear family shape).
    /// One Adam step per example, in example order.
    /// </summary>
    public TrainingSummary Train(IReadOnlyList<LabeledExample> examples, int epochs = 200)
    {
        var prepared = PrepareExamples(examples);
        return TrainPerExample(prepared, epochs);
    }

    /// <summary>
    /// Trains on labeled examples with an explicit mini-batch size.
    /// </summary>
    /// <param name="examples">Labeled examples. Each option must be one of <see cref="Options"/>.</param>
    /// <param name="epochs">Number of passes over <paramref name="examples"/>.</param>
    /// <param name="batchSize">Rows per Adam step. <c>1</c> is the per-example trajectory of <see cref="Train(IReadOnlyList{LabeledExample}, int)"/>. A larger value takes one step on the mean cross-entropy of each contiguous mini-batch, including a shorter tail batch, and does not shuffle.</param>
    /// <returns>Epoch count, example count, and the mean per-example loss of the last epoch.</returns>
    /// <exception cref="ArgumentOutOfRangeException">Thrown when <paramref name="batchSize"/> is not positive.</exception>
    /// <remarks>
    /// <paramref name="batchSize"/> greater than one is a different optimizer trajectory from the per-example method. It is not a faster way to reproduce those weights.
    /// </remarks>
    public TrainingSummary Train(IReadOnlyList<LabeledExample> examples, int epochs, int batchSize)
    {
        if (batchSize <= 0)
            throw new ArgumentOutOfRangeException(nameof(batchSize), batchSize, "Batch size must be positive.");

        var prepared = PrepareExamples(examples);
        if (batchSize == 1)
            return TrainPerExample(prepared, epochs);
        return TrainMiniBatch(prepared, epochs, batchSize);
    }

    PreparedExamples PrepareExamples(IReadOnlyList<LabeledExample> examples)
    {
        ArgumentNullException.ThrowIfNull(examples);
        if (examples.Count == 0) throw new ArgumentException("Training requires at least one example.", nameof(examples));

        var embeddings = new float[examples.Count * Dimensions];
        var labels = new int[examples.Count];
        for (int i = 0; i < examples.Count; i++)
        {
            var example = examples[i];
            if (example.Embedding.Length != Dimensions)
                throw new ArgumentException($"Example embedding dimension {example.Embedding.Length} does not match {Dimensions}.", nameof(examples));

            int label = IndexOfOption(example.Option);
            if (label < 0)
                throw new ArgumentException($"Unknown option '{example.Option}'.", nameof(examples));

            example.Embedding.Span.CopyTo(embeddings.AsSpan(i * Dimensions, Dimensions));
            labels[i] = label;
        }

        return new PreparedExamples(embeddings, labels);
    }

    TrainingSummary TrainPerExample(PreparedExamples prepared, int epochs)
    {
        float lastLoss = 0f;
        var row = new float[Dimensions];
        var oneHot = new float[Options.Count];
        for (int epoch = 0; epoch < epochs; epoch++)
        {
            float epochLoss = 0f;
            for (int i = 0; i < prepared.Labels.Length; i++)
            {
                prepared.Embeddings.AsSpan(i * Dimensions, Dimensions).CopyTo(row);
                Array.Clear(oneHot);
                oneHot[prepared.Labels[i]] = 1f;
                var x = ReverseGradTensor<float>.FromMatrix(row, 1, Dimensions, requiresGrad: false);
                var y = ReverseGradTensor<float>.FromMatrix(oneHot, 1, Options.Count, requiresGrad: false);

                using (GradientUtils.Grad())
                {
                    var logits = linear.Forward(x);
                    var loss = lossFn.Forward(logits, y);
                    loss.Backward();
                    optimizer.Step();
                    optimizer.ZeroGrad();
                    epochLoss += loss[0];
                }
            }
            lastLoss = epochLoss / prepared.Labels.Length;
        }

        return new TrainingSummary(epochs, prepared.Labels.Length, lastLoss);
    }

    TrainingSummary TrainMiniBatch(PreparedExamples prepared, int epochs, int batchSize)
    {
        int count = prepared.Labels.Length;
        float lastLoss = 0f;
        for (int epoch = 0; epoch < epochs; epoch++)
        {
            double sum = 0.0;
            for (int start = 0; start < count; start += batchSize)
            {
                int n = Math.Min(batchSize, count - start);
                var input = new float[n * Dimensions];
                prepared.Embeddings.AsSpan(start * Dimensions, input.Length).CopyTo(input);
                var targets = new int[n];
                prepared.Labels.AsSpan(start, n).CopyTo(targets);
                var x = ReverseGradTensor<float>.FromMatrix(input, n, Dimensions, requiresGrad: false);

                using (GradientUtils.Grad())
                {
                    var logits = linear.Forward(x);
                    var loss = lossFn.Forward(logits, targets);
                    loss.Backward();
                    optimizer.Step();
                    optimizer.ZeroGrad();
                    sum += (double)loss[0] * n;
                }
            }

            lastLoss = (float)(sum / count);
        }

        return new TrainingSummary(epochs, count, lastLoss);
    }

    internal void CopyParametersTo(Span<float> weight, Span<float> bias)
    {
        if (linear.Weight is null)
            throw new InvalidOperationException("Linear weight has not been loaded.");
        if (!linear.Weight.Tensor.Data.TryGetSpan(out var weightSpan))
            throw new InvalidOperationException("Linear weight is not a contiguous span.");
        if (weight.Length != weightSpan.Length)
            throw new ArgumentException("Weight destination length does not match the head.", nameof(weight));
        weightSpan.CopyTo(weight);

        if (linear.Bias is null)
            throw new InvalidOperationException("Linear bias has not been loaded.");
        if (!linear.Bias.Tensor.Data.TryGetSpan(out var biasSpan))
            throw new InvalidOperationException("Linear bias is not a contiguous span.");
        if (bias.Length != biasSpan.Length)
            throw new ArgumentException("Bias destination length does not match the head.", nameof(bias));
        biasSpan.CopyTo(bias);
    }

    int IndexOfOption(string option)
    {
        for (int i = 0; i < Options.Count; i++)
            if (string.Equals(Options[i], option, StringComparison.Ordinal))
                return i;
        return -1;
    }

    EvaluatedExample[] EvaluateExamples(IReadOnlyList<LabeledExample> examples, string paramName)
    {
        ArgumentNullException.ThrowIfNull(examples);
        if (examples.Count < 2)
            throw new ArgumentException("At least two examples are required.", paramName);

        var rows = new EvaluatedExample[examples.Count];
        var distinctLabels = new HashSet<int>();
        for (int i = 0; i < examples.Count; i++)
        {
            var example = examples[i];
            if (example.Embedding.Length != Dimensions)
                throw new ArgumentException($"Example embedding dimension {example.Embedding.Length} does not match {Dimensions}.", paramName);

            int label = IndexOfOption(example.Option);
            if (label < 0)
                throw new ArgumentException($"Unknown option '{example.Option}'.", paramName);

            var logits = ForwardLogits(example.Embedding);
            var probs = Softmax(logits, temperature);
            int predicted = ArgMax(probs);
            double labelProbability = probs[label];
            double sumSquares = 0.0;
            for (int k = 0; k < probs.Length; k++)
                sumSquares += probs[k] * probs[k];
            double brier = sumSquares - 2.0 * labelProbability + 1.0;
            rows[i] = new EvaluatedExample(
                PredictedIndex: predicted,
                Label: label,
                Confidence: probs[predicted],
                IsNoneWin: IsNone(Options[predicted]),
                IsCorrect: predicted == label,
                LabelProbability: labelProbability,
                BrierScore: brier);
            distinctLabels.Add(label);
        }

        if (distinctLabels.Count < 2)
            throw new ArgumentException("At least two distinct target labels are required.", paramName);

        return rows;
    }

    static void ValidateObjective(double? minAccuracy, double? minCoverage)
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

    readonly record struct PreparedExamples(float[] Embeddings, int[] Labels);
    readonly record struct EvaluatedExample(int PredictedIndex, int Label, double Confidence, bool IsNoneWin, bool IsCorrect, double LabelProbability, double BrierScore);
    readonly record struct ThresholdMetrics(int AnsweredCount, double Coverage, double AnsweredAccuracy);

    static double[] Softmax(float[] logits, double temperature)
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

        var probs = new double[logits.Length];
        for (int i = 0; i < logits.Length; i++)
            probs[i] = exps[i] / sum;
        return probs;
    }

    static double NegativeLogLikelihood(float[] logits, int columns, int[] labels, double temperature)
    {
        int rows = labels.Length;
        if ((long)rows * columns < ParallelNllElementThreshold)
            return SerialNegativeLogLikelihood(logits, columns, labels, temperature);

        // Row contributions are independent. Sum them in index order so the total matches the serial scan.
        var pool = ArrayPool<double>.Shared;
        double[] contributions = pool.Rent(rows);
        try
        {
            Parallel.For(0, rows, i =>
            {
                contributions[i] = RowNegativeLogLikelihood(logits.AsSpan(i * columns, columns), labels[i], temperature);
            });

            double total = 0.0;
            for (int i = 0; i < rows; i++)
                total += contributions[i];
            return total / rows;
        }
        finally
        {
            pool.Return(contributions);
        }
    }

    static double SerialNegativeLogLikelihood(float[] logits, int columns, int[] labels, double temperature)
    {
        double total = 0.0;
        for (int i = 0; i < labels.Length; i++)
            total += RowNegativeLogLikelihood(logits.AsSpan(i * columns, columns), labels[i], temperature);
        return total / labels.Length;
    }

    static double RowNegativeLogLikelihood(ReadOnlySpan<float> row, int label, double temperature)
    {
        double max = double.NegativeInfinity;
        for (int k = 0; k < row.Length; k++)
        {
            double scaled = row[k] / temperature;
            if (scaled > max) max = scaled;
        }

        double sumExp = 0.0;
        for (int k = 0; k < row.Length; k++)
            sumExp += Math.Exp(row[k] / temperature - max);

        return Math.Log(sumExp) + max - row[label] / temperature;
    }

    static double RefineLogTemperature(float[] logits, int columns, int[] labels, double lo, double hi)
    {
        const double phi = 0.6180339887498949;
        double a = lo;
        double b = hi;
        double c = b - phi * (b - a);
        double d = a + phi * (b - a);
        double fc = NegativeLogLikelihood(logits, columns, labels, Math.Exp(c));
        double fd = NegativeLogLikelihood(logits, columns, labels, Math.Exp(d));
        for (int iteration = 0; iteration < FitRefineIterations && b - a > 1e-9; iteration++)
        {
            if (fc < fd)
            {
                b = d;
                d = c;
                fd = fc;
                c = b - phi * (b - a);
                fc = NegativeLogLikelihood(logits, columns, labels, Math.Exp(c));
            }
            else
            {
                a = c;
                c = d;
                fc = fd;
                d = a + phi * (b - a);
                fd = NegativeLogLikelihood(logits, columns, labels, Math.Exp(d));
            }
        }
        return 0.5 * (a + b);
    }

    static int ArgMax(double[] values)
    {
        int best = 0;
        for (int i = 1; i < values.Length; i++)
            if (values[i] > values[best]) best = i;
        return best;
    }

    static bool IsNone(string option)
        => string.Equals(option, "none", StringComparison.OrdinalIgnoreCase)
        || string.Equals(option, "no_match", StringComparison.OrdinalIgnoreCase);

    static void ValidateTemperature(double value, string paramName)
    {
        if (!double.IsFinite(value) || value <= 0d)
            throw new ArgumentOutOfRangeException(paramName, value, "Temperature must be finite and positive.");
    }

    static void ValidateAbstentionThreshold(double value, string paramName)
    {
        if (!double.IsFinite(value) || value < 0d || value > 1d)
            throw new ArgumentOutOfRangeException(paramName, value, "Abstention threshold must be finite and in [0, 1].");
    }

    /// <inheritdoc />
    public void Dispose()
    {
        optimizer.Dispose();
        linear.Dispose();
    }
}

/// <summary>A labeled embedding example for training a VDM choice head.</summary>
public sealed record LabeledExample(ReadOnlyMemory<float> Embedding, string Option);

/// <summary>A labeled example for calibrating a cosine VDM choice head.</summary>
/// <param name="State">The state embedding.</param>
/// <param name="Question">The question embedding.</param>
/// <param name="OptionEmbeddings">Embeddings for each candidate option.</param>
/// <param name="OptionLabels">Labels for each candidate option.</param>
/// <param name="CorrectOption">The correct option label for this example.</param>
public sealed record VdmCosineCalibrationExample(
    ReadOnlyMemory<float> State,
    ReadOnlyMemory<float> Question,
    IReadOnlyList<ReadOnlyMemory<float>> OptionEmbeddings,
    IReadOnlyList<string> OptionLabels,
    string CorrectOption);

/// <summary>A choice decision produced by a VDM choice head.</summary>
/// <param name="Choice">
/// The selected option. Equals the argmax option when not abstaining. When abstention is triggered by a confidence
/// threshold and the head models a none/no_match outcome, <c>Choice</c> resolves to that none option; when the head has
/// no none option, <c>Choice</c> remains the argmax label unless the head is configured to emit a canonical abstention
/// choice, and <see cref="Abstained"/> signals abstention.
/// </param>
/// <param name="Confidence">The top softmax probability over all outcomes (winner mass); never rewritten on abstention.</param>
/// <param name="Probabilities">Softmax probability per modeled outcome. Heads that model none/no_match include it.</param>
/// <param name="NoneProbability">
/// Probability mass of the none/no_match outcome modeled by the head, or <c>0</c> when the head has no none option.
/// </param>
/// <param name="Abstained">Whether the none/no_match outcome wins or the top confidence is strictly below the abstention threshold.</param>
/// <param name="Calibrated">Whether a temperature calibration transform was fitted and applied; not an ECE/bootstrap/report-backed certification.</param>
public sealed record VdmChoiceDecision(
    string Choice,
    double Confidence,
    IReadOnlyDictionary<string, double> Probabilities,
    double NoneProbability,
    bool Abstained,
    bool Calibrated);

/// <summary>Summary of a VDM head training run.</summary>
public sealed record TrainingSummary(int Epochs, int ExampleCount, float FinalLoss);

/// <summary>Result of fitting a post-hoc temperature calibration transform for a VDM linear choice head.</summary>
/// <param name="Temperature">Fitted softmax temperature, within <c>[exp(-5), exp(5)]</c>.</param>
/// <param name="ExampleCount">Number of labeled examples the fit used.</param>
/// <param name="NegativeLogLikelihood">Mean negative log-likelihood at the fitted temperature.</param>
/// <param name="BaselineNegativeLogLikelihood">Mean negative log-likelihood at the unscaled temperature <c>1.0</c>.</param>
/// <param name="Applied">Whether the fitted temperature was applied to the head (which marks it calibrated).</param>
public sealed record VdmTemperatureCalibration(
    double Temperature,
    int ExampleCount,
    double NegativeLogLikelihood,
    double BaselineNegativeLogLikelihood,
    bool Applied);

/// <summary>Result of selecting an abstention confidence threshold on held-out examples.</summary>
/// <param name="Threshold">Selected threshold, or <c>null</c> when no threshold satisfied the objective.</param>
/// <param name="ExampleCount">Number of labeled examples evaluated.</param>
/// <param name="AnsweredCount">Number of examples answered (not abstained) at the reported threshold/baseline.</param>
/// <param name="Coverage">Answered fraction over all evaluated examples.</param>
/// <param name="AnsweredAccuracy">Empirical accuracy among answered rows; <c>0</c> when none were answered.</param>
/// <param name="Found">Whether a threshold satisfying the objective was found.</param>
/// <param name="Applied">Whether the selected threshold was applied to the head.</param>
/// <param name="TargetAccuracy">Requested minimum answered accuracy, when that objective was used.</param>
/// <param name="TargetCoverage">Requested minimum coverage, when that objective was used.</param>
public sealed record VdmThresholdSelection(
    double? Threshold,
    int ExampleCount,
    int AnsweredCount,
    double Coverage,
    double AnsweredAccuracy,
    bool Found,
    bool Applied,
    double? TargetAccuracy,
    double? TargetCoverage);

/// <summary>Plain calibration diagnostics over held-out examples for a VDM linear choice head.</summary>
/// <param name="ExampleCount">Number of labeled examples evaluated.</param>
/// <param name="AnsweredCount">Number of examples answered under the head's current abstention settings.</param>
/// <param name="Coverage">Answered fraction over all evaluated examples.</param>
/// <param name="AnsweredAccuracy">Empirical accuracy among answered rows; <c>0</c> when none were answered.</param>
/// <param name="ExpectedCalibrationError">Weighted mean absolute gap between bin confidence and accuracy over answered rows.</param>
/// <param name="BrierScore">Mean multiclass Brier score over answered rows (<c>sum_k (p_k - y_k)^2</c>); <c>0</c> when none were answered.</param>
/// <param name="MeanNegativeLogLikelihood">Mean negative log-likelihood of the labeled option over answered rows; <c>0</c> when none were answered.</param>
/// <param name="Bins">Equal-width reliability bins over <c>[0, 1]</c>.</param>
/// <remarks>
/// This is a plain diagnostic measurement, not ECE/report-backed certification, and it does not change the meaning of
/// <see cref="VdmLinearChoiceHead.IsCalibrated"/> / <see cref="VdmChoiceDecision.Calibrated"/>.
/// Pass held-out examples (not the training set) for an honest measurement. Values are computed using the head's
/// current temperature and abstention threshold; when no rows are answered, aggregate metrics are <c>0</c> and bins are empty.
/// </remarks>
public sealed record VdmCalibrationDiagnostics(
    int ExampleCount,
    int AnsweredCount,
    double Coverage,
    double AnsweredAccuracy,
    double ExpectedCalibrationError,
    double BrierScore,
    double MeanNegativeLogLikelihood,
    IReadOnlyList<VdmReliabilityBin> Bins);

/// <summary>A reliability bin used by <see cref="VdmCalibrationDiagnostics"/>.</summary>
/// <param name="RangeStart">Inclusive lower bound of the bin range.</param>
/// <param name="RangeEnd">Upper bound of the bin range (inclusive for the final bin, exclusive otherwise).</param>
/// <param name="Count">Number of answered examples in the bin.</param>
/// <param name="AverageConfidence">Mean predicted confidence in the bin; <c>0</c> when empty.</param>
/// <param name="Accuracy">Empirical accuracy in the bin; <c>0</c> when empty.</param>
public sealed record VdmReliabilityBin(
    double RangeStart,
    double RangeEnd,
    int Count,
    double AverageConfidence,
    double Accuracy);
