using Nivara.AI;

namespace Nivara.Silk;

/// <summary>
/// Silk/OpenCL linear choice head. Weights and the linear map stay on the device.
/// The caller owns <see cref="SilkRuntime"/>; disposing this head does not dispose it.
/// There is no CPU fallback. F32 only.
/// </summary>
/// <remarks>
/// Temperature, abstention, and calibration stay on the host over downloaded logits.
/// This is a showcase of the native head, not a throughput claim: a few output classes
/// do not hide kernel launch cost.
/// </remarks>
public sealed class SilkVdmLinearChoiceHead : IVdmIdentifiedChoiceHead, IDisposable
{
    readonly SilkRuntime runtime;
    readonly float learningRate;
    readonly nint weightBuf;
    readonly nint biasBuf;
    readonly nint weightMoment;
    readonly nint weightMomentSq;
    readonly nint biasMoment;
    readonly nint biasMomentSq;

    SilkRuntime.SilkBuffer inputBuf = SilkRuntime.SilkBuffer.Empty;
    SilkRuntime.SilkBuffer logitsBuf = SilkRuntime.SilkBuffer.Empty;
    SilkRuntime.SilkBuffer dLogitsBuf = SilkRuntime.SilkBuffer.Empty;
    SilkRuntime.SilkBuffer dWeightBuf = SilkRuntime.SilkBuffer.Empty;
    SilkRuntime.SilkBuffer dBiasBuf = SilkRuntime.SilkBuffer.Empty;

    double temperature;
    double? abstentionThreshold;
    bool isCalibrated;
    int adamStep;
    bool disposed;

    /// <summary>
    /// Initializes a head whose weights are drawn from <see cref="Random.Shared"/> via Kaiming uniform.
    /// Option labels must be non-empty, ordinal-unique, and contain at most one none/no_match alias. Labels are not trimmed.
    /// </summary>
    public SilkVdmLinearChoiceHead(
        SilkRuntime runtime,
        int dimensions,
        IReadOnlyList<string> options,
        float learningRate = 0.01f,
        bool includeNone = false,
        double temperature = 1.0,
        double? abstentionThreshold = null)
        : this(runtime, dimensions, options, learningRate, includeNone, temperature, abstentionThreshold, weightSeed: null)
    {
    }

    /// <summary>
    /// Initializes a head with a reproducible Kaiming uniform weight seed. Bias stays zero.
    /// A positional integer fourth argument is this seed, not the learning rate.
    /// </summary>
    public SilkVdmLinearChoiceHead(
        SilkRuntime runtime,
        int dimensions,
        IReadOnlyList<string> options,
        int weightSeed,
        float learningRate = 0.01f,
        bool includeNone = false,
        double temperature = 1.0,
        double? abstentionThreshold = null)
        : this(runtime, dimensions, options, learningRate, includeNone, temperature, abstentionThreshold, weightSeed)
    {
    }

    SilkVdmLinearChoiceHead(
        SilkRuntime runtime,
        int dimensions,
        IReadOnlyList<string> options,
        float learningRate,
        bool includeNone,
        double temperature,
        double? abstentionThreshold,
        int? weightSeed)
    {
        ArgumentNullException.ThrowIfNull(runtime);
        if (dimensions <= 0) throw new ArgumentOutOfRangeException(nameof(dimensions));
        ArgumentNullException.ThrowIfNull(options);
        VdmChoicePolicy.ValidateTemperature(temperature, nameof(temperature));
        if (abstentionThreshold.HasValue)
            VdmChoicePolicy.ValidateAbstentionThreshold(abstentionThreshold.Value, nameof(abstentionThreshold));
        VdmChoicePolicy.ValidateLearningRate(learningRate, nameof(learningRate));

        var storedOptions = VdmChoicePolicy.CopyLinearOptions(options, includeNone);

        this.runtime = runtime;
        Dimensions = dimensions;
        Options = storedOptions;
        this.learningRate = learningRate;
        this.temperature = temperature;
        this.abstentionThreshold = abstentionThreshold;

        int weightCount = dimensions * Options.Count;
        try
        {
            weightBuf = runtime.Allocate(weightCount);
            biasBuf = runtime.Allocate(Options.Count);
            weightMoment = runtime.Allocate(weightCount);
            weightMomentSq = runtime.Allocate(weightCount);
            biasMoment = runtime.Allocate(Options.Count);
            biasMomentSq = runtime.Allocate(Options.Count);
            ZeroMoments();

            var cpuWeight = new float[weightCount];
            var cpuBias = new float[Options.Count];
            using (var seedHead = weightSeed is int seed
                ? new VdmLinearChoiceHead(dimensions, Options, seed, learningRate, includeNone: false, temperature, abstentionThreshold)
                : new VdmLinearChoiceHead(dimensions, Options, learningRate, includeNone: false, temperature, abstentionThreshold))
            {
                seedHead.CopyParametersTo(cpuWeight, cpuBias);
            }
            UploadCpuLayout(cpuWeight, cpuBias);
        }
        catch
        {
            ReleaseAllocated();
            throw;
        }
    }

    /// <summary>Gets the stable head id reported on decision metadata.</summary>
    public string HeadId => "silk-linear";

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
    /// </summary>
    public string? ThresholdAbstentionChoice { get; init; }

    /// <summary>
    /// Gets a value indicating whether a temperature calibration transform has been fitted and applied.
    /// This is not ECE certification.
    /// </summary>
    public bool IsCalibrated => isCalibrated;

    /// <summary>
    /// Replaces device weights from the CPU <c>Linear</c> layout (<c>[out, in]</c> row-major) and resets Adam moments.
    /// </summary>
    public void SetWeightsCpuLayout(ReadOnlySpan<float> weight, ReadOnlySpan<float> bias)
    {
        ThrowIfDisposed();
        if (weight.Length != Dimensions * Options.Count)
            throw new ArgumentException("Weight length does not match the head.", nameof(weight));
        if (bias.Length != Options.Count)
            throw new ArgumentException("Bias length does not match the head.", nameof(bias));
        UploadCpuLayout(weight, bias);
        ZeroMoments();
        adamStep = 0;
    }

    /// <summary>Copies device weights back to the CPU <c>[out, in]</c> layout.</summary>
    public void CopyParametersTo(Span<float> weight, Span<float> bias)
    {
        ThrowIfDisposed();
        if (weight.Length != Dimensions * Options.Count)
            throw new ArgumentException("Weight destination length does not match the head.", nameof(weight));
        if (bias.Length != Options.Count)
            throw new ArgumentException("Bias destination length does not match the head.", nameof(bias));

        var gpu = runtime.Download(weightBuf, weight.Length);
        for (int o = 0; o < Options.Count; o++)
        {
            for (int i = 0; i < Dimensions; i++)
                weight[o * Dimensions + i] = gpu[i * Options.Count + o];
        }
        runtime.Download(biasBuf, bias.Length).CopyTo(bias);
    }

    /// <summary>Computes logits for an embedding. The linear map runs on the device.</summary>
    public float[] ForwardLogits(ReadOnlyMemory<float> embedding)
    {
        ThrowIfDisposed();
        if (embedding.Length != Dimensions)
            throw new ArgumentException($"Embedding dimension {embedding.Length} does not match head dimension {Dimensions}.");
        VdmChoicePolicy.ValidateFinite(embedding.Span, nameof(embedding));
        var logits = ForwardBatch(embedding.Span, 1);
        VdmChoicePolicy.RequireFiniteLogits(logits);
        return logits;
    }

    /// <summary>Predicts a choice from an embedding.</summary>
    public VdmChoiceDecision Predict(ReadOnlyMemory<float> embedding)
    {
        var logits = ForwardLogits(embedding);
        var probs = VdmChoicePolicy.Softmax(logits, temperature);
        int best = VdmChoicePolicy.ArgMax(probs);
        var probabilities = new Dictionary<string, double>(StringComparer.Ordinal);
        for (int i = 0; i < Options.Count; i++)
            probabilities[Options[i]] = probs[i];

        string bestOption = Options[best];
        double confidence = probs[best];
        double noneProbability = 0.0;
        int noneIndex = -1;
        for (int i = 0; i < Options.Count; i++)
        {
            if (VdmChoicePolicy.IsNone(Options[i]))
            {
                noneProbability = probs[i];
                noneIndex = i;
            }
        }

        bool belowThreshold = AbstentionThreshold.HasValue && confidence < AbstentionThreshold.Value;
        bool abstained = VdmChoicePolicy.IsNone(bestOption) || belowThreshold;
        string choice = belowThreshold
            ? (noneIndex >= 0 ? Options[noneIndex] : (ThresholdAbstentionChoice ?? bestOption))
            : bestOption;

        return new VdmChoiceDecision(
            Choice: choice,
            Confidence: confidence,
            Probabilities: probabilities,
            NoneProbability: noneProbability,
            Abstained: abstained,
            Calibrated: isCalibrated,
            AbstentionThreshold: AbstentionThreshold);
    }

    /// <inheritdoc />
    public ValueTask<VdmChoiceDecision?> DecideAsync(VdmChoiceContext context, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(context);
        cancellationToken.ThrowIfCancellationRequested();
        ThrowIfDisposed();

        if (!context.Options.All(option => Options.Contains(option.Id, StringComparer.Ordinal)))
        {
            context.ReportNotApplicable(VdmDecisionMetadata.FallbackReasonOptionsMismatch);
            return ValueTask.FromResult<VdmChoiceDecision?>(null);
        }

        VdmChoicePolicy.ValidateFinite(context.StateEmbedding.Span, nameof(context));
        return ValueTask.FromResult<VdmChoiceDecision?>(Predict(context.StateEmbedding));
    }

    /// <summary>
    /// Trains with one Adam step per example, in example order. Moments persist across calls.
    /// </summary>
    public TrainingSummary Train(IReadOnlyList<LabeledExample> examples, int epochs = 200)
    {
        var prepared = PrepareExamples(examples);
        return TrainPerExample(prepared, epochs);
    }

    /// <summary>
    /// Trains with an explicit mini-batch size. <c>batchSize</c> of 1 is the per-example trajectory.
    /// A larger batch does not shuffle and does not reproduce those weights.
    /// </summary>
    public TrainingSummary Train(IReadOnlyList<LabeledExample> examples, int epochs, int batchSize)
    {
        if (batchSize <= 0)
            throw new ArgumentOutOfRangeException(nameof(batchSize), batchSize, "Batch size must be positive.");

        var prepared = PrepareExamples(examples);
        if (batchSize == 1)
            return TrainPerExample(prepared, epochs);
        return TrainMiniBatch(prepared, epochs, batchSize);
    }

    /// <summary>
    /// Fits a post-hoc temperature on labeled examples. The solve is the shared host bisection.
    /// </summary>
    public VdmTemperatureCalibration CalibrateTemperature(IReadOnlyList<LabeledExample> examples, bool apply = true)
    {
        ThrowIfDisposed();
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
            VdmChoicePolicy.ValidateFinite(example.Embedding.Span, nameof(examples));

            int label = IndexOfOption(example.Option);
            if (label < 0)
                throw new ArgumentException($"Unknown option '{example.Option}'.", nameof(examples));

            ForwardLogits(example.Embedding).AsSpan().CopyTo(logits.AsSpan(i * columns, columns));
            labels[i] = label;
            distinctLabels.Add(label);
        }
        if (distinctLabels.Count < 2)
            throw new ArgumentException("Temperature calibration requires at least two distinct target labels.", nameof(examples));

        var fit = VdmTemperatureFit.Solve(logits, columns, labels);
        if (apply)
        {
            temperature = fit.Temperature;
            isCalibrated = true;
        }

        return new VdmTemperatureCalibration(
            Temperature: fit.Temperature,
            ExampleCount: examples.Count,
            NegativeLogLikelihood: fit.NegativeLogLikelihood,
            BaselineNegativeLogLikelihood: fit.BaselineNegativeLogLikelihood,
            Applied: apply);
    }

    /// <summary>
    /// Selects an abstention confidence threshold on held-out examples. Does not change <see cref="IsCalibrated"/>.
    /// </summary>
    public VdmThresholdSelection SelectAbstentionThreshold(
        IReadOnlyList<LabeledExample> examples,
        double? minAccuracy = null,
        double? minCoverage = null,
        bool apply = false)
    {
        ThrowIfDisposed();
        var rows = EvaluateExamples(examples, nameof(examples));
        var best = VdmChoicePolicy.SelectAbstentionThreshold(rows, minAccuracy, minCoverage);
        if (apply && best.Found)
        {
            abstentionThreshold = best.Threshold;
            return best with { Applied = true };
        }

        return best;
    }

    /// <summary>Reports plain held-out calibration diagnostics. Does not change <see cref="IsCalibrated"/>.</summary>
    public VdmCalibrationDiagnostics EvaluateCalibration(IReadOnlyList<LabeledExample> examples, int binCount = 10)
    {
        ThrowIfDisposed();
        if (binCount < 1)
            throw new ArgumentOutOfRangeException(nameof(binCount), binCount, "Bin count must be at least 1.");

        var rows = EvaluateExamples(examples, nameof(examples));
        return VdmChoicePolicy.EvaluateCalibration(rows, abstentionThreshold, binCount);
    }

    /// <inheritdoc />
    public void Dispose()
    {
        if (disposed) return;
        disposed = true;
        ReleaseAllocated();
    }

    TrainingSummary TrainPerExample(Prepared prepared, int epochs)
    {
        ThrowIfDisposed();
        if (epochs < 0)
            throw new ArgumentOutOfRangeException(nameof(epochs));

        float lastLoss = 0f;
        var row = new float[Dimensions];
        var label = new int[1];
        for (int epoch = 0; epoch < epochs; epoch++)
        {
            float epochLoss = 0f;
            for (int i = 0; i < prepared.Labels.Length; i++)
            {
                prepared.Embeddings.AsSpan(i * Dimensions, Dimensions).CopyTo(row);
                label[0] = prepared.Labels[i];
                var logits = ForwardBatch(row, 1);
                VdmChoicePolicy.RequireFiniteLogits(logits);
                BackwardAndStep(logits, label, 1);
                epochLoss += SilkLoss.CrossEntropy(logits, label, 1, Options.Count);
            }
            lastLoss = epochLoss / prepared.Labels.Length;
        }

        return new TrainingSummary(epochs, prepared.Labels.Length, lastLoss);
    }

    TrainingSummary TrainMiniBatch(Prepared prepared, int epochs, int batchSize)
    {
        ThrowIfDisposed();
        if (epochs < 0)
            throw new ArgumentOutOfRangeException(nameof(epochs));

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
                var logits = ForwardBatch(input, n);
                VdmChoicePolicy.RequireFiniteLogits(logits);
                BackwardAndStep(logits, targets, n);
                sum += (double)SilkLoss.CrossEntropy(logits, targets, n, Options.Count) * n;
            }

            lastLoss = (float)(sum / count);
        }

        return new TrainingSummary(epochs, count, lastLoss);
    }

    float[] ForwardBatch(ReadOnlySpan<float> rows, int batch)
    {
        inputBuf = runtime.Ensure(inputBuf, batch * Dimensions);
        logitsBuf = runtime.Ensure(logitsBuf, batch * Options.Count);
        runtime.Upload(inputBuf.Handle, rows);
        SilkLauncher.GemmEpilogue(
            runtime,
            SilkKernels.GemmBias,
            inputBuf.Handle,
            weightBuf,
            logitsBuf.Handle,
            biasBuf,
            batch,
            Dimensions,
            Options.Count);
        return runtime.Download(logitsBuf.Handle, batch * Options.Count);
    }

    void BackwardAndStep(ReadOnlySpan<float> logits, ReadOnlySpan<int> labels, int batch)
    {
        dLogitsBuf = runtime.Ensure(dLogitsBuf, batch * Options.Count);
        dWeightBuf = runtime.Ensure(dWeightBuf, Dimensions * Options.Count);
        dBiasBuf = runtime.Ensure(dBiasBuf, Options.Count);

        var dz = new float[batch * Options.Count];
        SilkLoss.InputGradient(logits, labels, batch, Options.Count, 1f / batch, dz);
        runtime.Upload(dLogitsBuf.Handle, dz);
        SilkLauncher.ColSum(runtime, dLogitsBuf.Handle, dBiasBuf.Handle, batch, Options.Count, 1f);
        SilkLauncher.GemmTn(
            runtime,
            inputBuf.Handle,
            dLogitsBuf.Handle,
            dWeightBuf.Handle,
            Dimensions,
            batch,
            Options.Count);

        adamStep++;
        float bc1 = 1f - MathF.Pow(0.9f, adamStep);
        float bc2 = 1f - MathF.Pow(0.999f, adamStep);
        SilkLauncher.AdamUpdate(
            runtime, weightBuf, dWeightBuf.Handle, weightMoment, weightMomentSq,
            learningRate, bc1, bc2, 1e-8f, 0f, Dimensions * Options.Count);
        SilkLauncher.AdamUpdate(
            runtime, biasBuf, dBiasBuf.Handle, biasMoment, biasMomentSq,
            learningRate, bc1, bc2, 1e-8f, 0f, Options.Count);
    }

    Prepared PrepareExamples(IReadOnlyList<LabeledExample> examples)
    {
        ThrowIfDisposed();
        ArgumentNullException.ThrowIfNull(examples);
        if (examples.Count == 0) throw new ArgumentException("Training requires at least one example.", nameof(examples));

        var embeddings = new float[examples.Count * Dimensions];
        var labels = new int[examples.Count];
        for (int i = 0; i < examples.Count; i++)
        {
            var example = examples[i];
            if (example.Embedding.Length != Dimensions)
                throw new ArgumentException($"Example embedding dimension {example.Embedding.Length} does not match {Dimensions}.", nameof(examples));
            VdmChoicePolicy.ValidateFinite(example.Embedding.Span, nameof(examples));

            int label = IndexOfOption(example.Option);
            if (label < 0)
                throw new ArgumentException($"Unknown option '{example.Option}'.", nameof(examples));

            example.Embedding.Span.CopyTo(embeddings.AsSpan(i * Dimensions, Dimensions));
            labels[i] = label;
        }

        return new Prepared(embeddings, labels);
    }

    VdmChoicePolicy.EvaluatedExample[] EvaluateExamples(IReadOnlyList<LabeledExample> examples, string paramName)
    {
        ArgumentNullException.ThrowIfNull(examples);
        if (examples.Count < 2)
            throw new ArgumentException("At least two examples are required.", paramName);

        var rows = new VdmChoicePolicy.EvaluatedExample[examples.Count];
        var distinctLabels = new HashSet<int>();
        for (int i = 0; i < examples.Count; i++)
        {
            var example = examples[i];
            if (example.Embedding.Length != Dimensions)
                throw new ArgumentException($"Example embedding dimension {example.Embedding.Length} does not match {Dimensions}.", paramName);
            VdmChoicePolicy.ValidateFinite(example.Embedding.Span, paramName);

            int label = IndexOfOption(example.Option);
            if (label < 0)
                throw new ArgumentException($"Unknown option '{example.Option}'.", paramName);

            var probs = VdmChoicePolicy.Softmax(ForwardLogits(example.Embedding), temperature);
            int predicted = VdmChoicePolicy.ArgMax(probs);
            double labelProbability = probs[label];
            double sumSquares = 0.0;
            for (int k = 0; k < probs.Length; k++)
                sumSquares += probs[k] * probs[k];
            rows[i] = new VdmChoicePolicy.EvaluatedExample(
                PredictedIndex: predicted,
                Label: label,
                Confidence: probs[predicted],
                IsNoneWin: VdmChoicePolicy.IsNone(Options[predicted]),
                IsCorrect: predicted == label,
                LabelProbability: labelProbability,
                BrierScore: sumSquares - 2.0 * labelProbability + 1.0);
            distinctLabels.Add(label);
        }

        if (distinctLabels.Count < 2)
            throw new ArgumentException("At least two distinct target labels are required.", paramName);

        return rows;
    }

    void UploadCpuLayout(ReadOnlySpan<float> weight, ReadOnlySpan<float> bias)
    {
        var gpu = new float[weight.Length];
        for (int o = 0; o < Options.Count; o++)
        {
            for (int i = 0; i < Dimensions; i++)
                gpu[i * Options.Count + o] = weight[o * Dimensions + i];
        }
        runtime.Upload(weightBuf, gpu);
        runtime.Upload(biasBuf, bias);
    }

    void ZeroMoments()
    {
        SilkLauncher.Fill(runtime, weightMoment, 0f, Dimensions * Options.Count);
        SilkLauncher.Fill(runtime, weightMomentSq, 0f, Dimensions * Options.Count);
        SilkLauncher.Fill(runtime, biasMoment, 0f, Options.Count);
        SilkLauncher.Fill(runtime, biasMomentSq, 0f, Options.Count);
    }

    void ReleaseAllocated()
    {
        runtime.Release(inputBuf.Handle);
        runtime.Release(logitsBuf.Handle);
        runtime.Release(dLogitsBuf.Handle);
        runtime.Release(dWeightBuf.Handle);
        runtime.Release(dBiasBuf.Handle);
        runtime.Release(weightBuf);
        runtime.Release(biasBuf);
        runtime.Release(weightMoment);
        runtime.Release(weightMomentSq);
        runtime.Release(biasMoment);
        runtime.Release(biasMomentSq);
        inputBuf = SilkRuntime.SilkBuffer.Empty;
        logitsBuf = SilkRuntime.SilkBuffer.Empty;
        dLogitsBuf = SilkRuntime.SilkBuffer.Empty;
        dWeightBuf = SilkRuntime.SilkBuffer.Empty;
        dBiasBuf = SilkRuntime.SilkBuffer.Empty;
    }

    int IndexOfOption(string option)
    {
        for (int i = 0; i < Options.Count; i++)
            if (string.Equals(Options[i], option, StringComparison.Ordinal))
                return i;
        return -1;
    }

    void ThrowIfDisposed()
    {
        if (disposed) throw new ObjectDisposedException(nameof(SilkVdmLinearChoiceHead));
    }

    readonly record struct Prepared(float[] Embeddings, int[] Labels);
}
