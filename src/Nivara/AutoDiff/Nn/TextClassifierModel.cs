using Nivara.AutoDiff.Operations;
using System.Numerics;

namespace Nivara.AutoDiff.Nn;

/// <summary>
/// Simple text classifier composed of embedding, mean pooling, and two linear layers.
/// </summary>
/// <typeparam name="T">The numeric type used for computation.</typeparam>
public sealed class TextClassifierModel<T> : Module<T> where T : struct, IFloatingPointIeee754<T>
{
    readonly Embedding<T> embedding;
    readonly Linear<T> fc1;
    readonly Linear<T> fc2;
    readonly int embeddingDim;
    readonly int maxSeqLen;
    readonly int numClasses;

    /// <summary>Gets the vocabulary size.</summary>
    public int VocabSize => embedding.NumEmbeddings;

    /// <summary>Gets the embedding dimension.</summary>
    public int EmbeddingDim => embeddingDim;

    /// <summary>Gets the maximum supported sequence length.</summary>
    public int MaxSeqLen => maxSeqLen;

    /// <summary>Gets the number of output classes.</summary>
    public int NumClasses => numClasses;

    /// <summary>
    /// Initializes a new text classifier model.
    /// </summary>
    /// <param name="vocabSize">The vocabulary size.</param>
    /// <param name="embeddingDim">The embedding dimension.</param>
    /// <param name="hiddenDim">The hidden layer dimension.</param>
    /// <param name="numClasses">The number of output classes.</param>
    /// <param name="maxSeqLen">The maximum sequence length.</param>
    public TextClassifierModel(int vocabSize, int embeddingDim, int hiddenDim, int numClasses, int maxSeqLen)
    {
        this.embeddingDim = embeddingDim;
        this.maxSeqLen = maxSeqLen;
        this.numClasses = numClasses;

        embedding = new Embedding<T>(vocabSize, embeddingDim);
        fc1 = new Linear<T>(embeddingDim, hiddenDim, bias: true);
        fc2 = new Linear<T>(hiddenDim, numClasses, bias: true);

        RegisterModules(embedding, fc1, fc2);
    }

    /// <summary>
    /// Runs the classifier forward pass over token IDs.
    /// </summary>
    /// <param name="input">The input token ID tensor.</param>
    /// <returns>The class logits tensor.</returns>
    public override ReverseGradTensor<T> Forward(ReverseGradTensor<T> input)
    {
        if (input == null) throw new ArgumentNullException(nameof(input));

        var embedded = embedding.Forward(input);
        var pooled = ReverseGradOperations.MeanPool(embedded, maxSeqLen, embeddingDim);
        var h = fc1.Forward(pooled);
        var hRelu = ReverseGradOperations.Relu(h);
        var logits = fc2.Forward(hRelu);
        return logits;
    }

    /// <inheritdoc />
    public override string ExportToOnnx(IOnnxExportContext<T> context, string inputName) =>
        context.Linear(
            context.Relu(
                context.Linear(
                    context.ReduceMean(
                        context.Embedding(inputName, embedding),
                        new[] { 1 },
                        keepDims: false),
                    fc1)),
            fc2);

    /// <summary>
    /// Loads model weights from raw arrays.
    /// </summary>
    /// <param name="embeddingWeights">Embedding weights in row-major layout.</param>
    /// <param name="fc1WeightsCpuLayout">First linear layer weights in CPU layout.</param>
    /// <param name="fc1Biases">First linear layer biases.</param>
    /// <param name="fc2WeightsCpuLayout">Second linear layer weights in CPU layout.</param>
    /// <param name="fc2Biases">Second linear layer biases.</param>
    public void SetWeights(T[] embeddingWeights, T[] fc1WeightsCpuLayout, T[] fc1Biases, T[] fc2WeightsCpuLayout, T[] fc2Biases)
    {
        var ps = GetParameters().Values.ToArray();
        ps[0].Tensor = ReverseGradTensor<T>.FromMatrix(embeddingWeights, VocabSize, EmbeddingDim, requiresGrad: false);
        ps[1].Tensor = ReverseGradTensor<T>.FromMatrix(fc1WeightsCpuLayout, fc1WeightsCpuLayout.Length / EmbeddingDim, EmbeddingDim, requiresGrad: false);
        ps[2].Tensor = ReverseGradTensor<T>.FromMatrix(fc1Biases, 1, fc1Biases.Length, requiresGrad: false);
        ps[3].Tensor = ReverseGradTensor<T>.FromMatrix(fc2WeightsCpuLayout, numClasses, fc2WeightsCpuLayout.Length / numClasses, requiresGrad: false);
        ps[4].Tensor = ReverseGradTensor<T>.FromMatrix(fc2Biases, 1, fc2Biases.Length, requiresGrad: false);
    }

    /// <summary>
    /// Predicts class labels for the given tokenized input sequences.
    /// </summary>
    /// <param name="tokenIds">The flattened token IDs, with length divisible by <see cref="MaxSeqLen"/>.</param>
    /// <returns>The predicted class index for each input sequence.</returns>
    public int[] Predict(int[] tokenIds)
    {
        ArgumentNullException.ThrowIfNull(tokenIds);

        if (tokenIds.Length % maxSeqLen != 0)
            throw new ArgumentException(
                $"tokenIds length ({tokenIds.Length}) must be divisible by MaxSeqLen ({maxSeqLen}).",
                nameof(tokenIds));

        int batchSize = tokenIds.Length / maxSeqLen;
        var data = new T[tokenIds.Length];
        for (int i = 0; i < tokenIds.Length; i++)
            data[i] = T.CreateChecked(tokenIds[i]);
        var input = ReverseGradTensor<T>.FromMatrix(data, batchSize, maxSeqLen, requiresGrad: false);
        var logits = Forward(input);
        int numClasses = logits.Length / batchSize;
        var result = new int[batchSize];
        for (int b = 0; b < batchSize; b++)
            result[b] = ArgMax(logits, b, numClasses);
        return result;
    }
}
