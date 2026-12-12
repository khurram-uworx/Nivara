using Nivara.AutoDiff;
using Nivara.AutoDiff.Nn;
using Nivara.AutoDiff.Nn.Functional;
using Nivara.AutoDiff.Optimizer;
using Nivara.AutoDiff.Utilities;

namespace Nivara.AI;

/// <summary>
/// Venn-VDM-like linear choice family: multinomial logistic regression over frozen embedding vectors.
/// Reader is frozen (MEAI); only this head learns. Mirrors Venn's linear family:
/// scores per named option via a linear map, softmax probabilities. Supports an explicit
/// "none/no_match" option (Venn-style abstention path) when included in options.
/// </summary>
public sealed class VdmLinearChoiceHead : IDisposable
{
    readonly Linear<float> linear;
    readonly Adam<float> optimizer;
    readonly CrossEntropyLoss<float> lossFn = new(Reduction.Mean);

    /// <summary>
    /// Initializes a new linear choice head.
    /// </summary>
    public VdmLinearChoiceHead(int dimensions, IReadOnlyList<string> options, float learningRate = 0.01f, bool includeNone = false)
    {
        if (dimensions <= 0) throw new ArgumentOutOfRangeException(nameof(dimensions));
        ArgumentNullException.ThrowIfNull(options);
        var list = options.ToList();
        if (includeNone && !list.Any(o => IsNone(o)))
            list.Add("none");
        if (list.Count < 2) throw new ArgumentException("At least two options are required.", nameof(options));

        Dimensions = dimensions;
        Options = list.ToArray();
        linear = new Linear<float>(dimensions, Options.Count);
        optimizer = new Adam<float>(learningRate);
        optimizer.AddParameterGroup(linear.GetParameters().Values);
    }

    /// <summary>Gets the embedding dimension.</summary>
    public int Dimensions { get; }
    /// <summary>Gets the named options.</summary>
    public IReadOnlyList<string> Options { get; }

    /// <summary>Predicts a Venn-like choice answer (probabilities conditioned on listed options).</summary>
    public VdmChoiceDecision Predict(ReadOnlyMemory<float> embedding)
    {
        var logits = ForwardLogits(embedding);
        var probs = Softmax(logits);
        int best = ArgMax(probs);
        var probabilities = new Dictionary<string, double>(StringComparer.Ordinal);
        for (int i = 0; i < Options.Count; i++)
            probabilities[Options[i]] = probs[i];

        string choice = Options[best];
        double confidence = probs[best];
        double noneProbability = 0.0;
        for (int i = 0; i < Options.Count; i++)
        {
            if (IsNone(Options[i]))
                noneProbability = probs[i];
        }

        return new VdmChoiceDecision(
            Choice: choice,
            Confidence: confidence,
            Probabilities: probabilities,
            NoneProbability: noneProbability,
            Abstained: IsNone(choice),
            Calibrated: false);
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
    /// </summary>
    public TrainingSummary Train(IReadOnlyList<LabeledExample> examples, int epochs = 200)
    {
        ArgumentNullException.ThrowIfNull(examples);
        if (examples.Count == 0) throw new ArgumentException("Training requires at least one example.", nameof(examples));

        float lastLoss = 0f;
        for (int epoch = 0; epoch < epochs; epoch++)
        {
            float epochLoss = 0f;
            foreach (var ex in examples)
            {
                if (ex.Embedding.Length != Dimensions)
                    throw new ArgumentException($"Example embedding dimension {ex.Embedding.Length} does not match {Dimensions}.");

                int label = IndexOfOption(ex.Option);
                if (label < 0)
                    throw new ArgumentException($"Unknown option '{ex.Option}'.", nameof(examples));

                var x = ReverseGradTensor<float>.FromMatrix(ex.Embedding.ToArray(), 1, Dimensions, requiresGrad: false);
                var target = new float[Options.Count];
                target[label] = 1f;
                var y = ReverseGradTensor<float>.FromMatrix(target, 1, Options.Count, requiresGrad: false);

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
            lastLoss = epochLoss / examples.Count;
        }

        return new TrainingSummary(epochs, examples.Count, lastLoss);
    }

    int IndexOfOption(string option)
    {
        for (int i = 0; i < Options.Count; i++)
            if (string.Equals(Options[i], option, StringComparison.Ordinal))
                return i;
        return -1;
    }

    static float[] Softmax(float[] logits)
    {
        double max = logits.Max();
        var exps = new double[logits.Length];
        double sum = 0;
        for (int i = 0; i < logits.Length; i++)
        {
            exps[i] = Math.Exp(logits[i] - max);
            sum += exps[i];
        }
        var probs = new float[logits.Length];
        for (int i = 0; i < logits.Length; i++)
            probs[i] = (float)(exps[i] / sum);
        return probs;
    }

    static int ArgMax(float[] values)
    {
        int best = 0;
        for (int i = 1; i < values.Length; i++)
            if (values[i] > values[best]) best = i;
        return best;
    }

    static bool IsNone(string option)
        => string.Equals(option, "none", StringComparison.OrdinalIgnoreCase)
        || string.Equals(option, "no_match", StringComparison.OrdinalIgnoreCase);

    /// <inheritdoc />
    public void Dispose()
    {
        optimizer.Dispose();
        linear.Dispose();
    }
}

/// <summary>A labeled embedding example for training a VDM choice head.</summary>
public sealed record LabeledExample(ReadOnlyMemory<float> Embedding, string Option);

/// <summary>A choice decision produced by a VDM choice head.</summary>
public sealed record VdmChoiceDecision(
    string Choice,
    double Confidence,
    IReadOnlyDictionary<string, double> Probabilities,
    double NoneProbability,
    bool Abstained,
    bool Calibrated);

/// <summary>Summary of a VDM head training run.</summary>
public sealed record TrainingSummary(int Epochs, int ExampleCount, float FinalLoss);
