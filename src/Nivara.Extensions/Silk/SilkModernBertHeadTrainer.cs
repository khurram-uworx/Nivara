namespace Nivara.Silk;

/// <summary>
/// Represents silk modern bert head trainer.
/// </summary>
public sealed class SilkModernBertHeadTrainer : IDisposable
{
    const float Beta1 = 0.9f;
    const float Beta2 = 0.999f;
    const float AdamEpsilon = 1e-8f;

    readonly SilkRuntime runtime;
    readonly SilkModernBertHeadWeights weights;
    readonly int hiddenDim;
    readonly int numClasses;

    readonly nint clsBuf;
    readonly nint hiddenOut;
    readonly nint hiddenAct;
    readonly nint logitsBuf;

    bool disposed;
    int adamStep;

    // cached activations for backward
    float[]? lastCls;
    float[]? lastHiddenPre;
    float[]? lastHiddenAct;
    float[]? lastLogits;

    /// <summary>
    /// Initializes a new instance of the <see cref="SilkModernBertHeadTrainer"/> class.
    /// </summary>
    /// <param name="runtime">The runtime.</param>
    /// <param name="hiddenDim">The hidden dim.</param>
    /// <param name="numClasses">The num classes.</param>
    public SilkModernBertHeadTrainer(SilkRuntime runtime, int hiddenDim, int numClasses)
    {
        ArgumentNullException.ThrowIfNull(runtime);
        if (hiddenDim <= 0) throw new ArgumentOutOfRangeException(nameof(hiddenDim));
        if (numClasses <= 0) throw new ArgumentOutOfRangeException(nameof(numClasses));

        this.runtime = runtime;
        this.hiddenDim = hiddenDim;
        this.numClasses = numClasses;
        weights = new SilkModernBertHeadWeights(runtime, hiddenDim, numClasses, trainable: true);

        clsBuf = runtime.Allocate(hiddenDim);
        hiddenOut = runtime.Allocate(hiddenDim);
        hiddenAct = runtime.Allocate(hiddenDim);
        logitsBuf = runtime.Allocate(numClasses);
    }

    /// <summary>Gets device name.</summary>
    public string DeviceName => runtime.DeviceName;

    /// <inheritdoc cref="SilkRuntime.DeviceDescription"/>
    public string DeviceDescription => runtime.DeviceDescription;

    /// <summary>
    /// Runs the forward pass.
    /// </summary>
    /// <param name="clsVector">The cls vector.</param>
    /// <returns>The result.</returns>
    public float[] Forward(float[] clsVector)
    {
        ThrowIfDisposed();
        ArgumentNullException.ThrowIfNull(clsVector);
        if (clsVector.Length != hiddenDim) throw new ArgumentException("clsVector length mismatch.");

        runtime.Upload(clsBuf, clsVector);
        SilkLauncher.GemmEpilogue(runtime, SilkKernels.GemmBias, clsBuf, weights.HiddenW, hiddenOut, weights.HiddenB, 1, hiddenDim, hiddenDim);
        runtime.Upload(hiddenOut, runtime.Download(hiddenOut, hiddenDim)); // noop safety
        // in-place gelu into hiddenAct
        SilkLauncher.Gelu(runtime, hiddenOut, hiddenAct, hiddenDim);
        SilkLauncher.GemmEpilogue(runtime, SilkKernels.GemmBias, hiddenAct, weights.ClassW, logitsBuf, weights.ClassB, 1, hiddenDim, numClasses);

        lastCls = (float[])clsVector.Clone();
        lastHiddenPre = runtime.Download(hiddenOut, hiddenDim);
        lastHiddenAct = runtime.Download(hiddenAct, hiddenDim);
        lastLogits = runtime.Download(logitsBuf, numClasses);
        return (float[])lastLogits.Clone();
    }

    /// <summary>
    /// Executes backward.
    /// </summary>
    /// <param name="dLogits">The d logits.</param>
    public void Backward(ReadOnlySpan<float> dLogits)
    {
        ThrowIfDisposed();
        if (dLogits.Length != numClasses) throw new ArgumentException("dLogits length mismatch.");
        if (lastCls is null || lastHiddenPre is null || lastHiddenAct is null) throw new InvalidOperationException("Call Forward first.");

        // Device weight buffers are [K,N]=[in,out] row-major (GemmEpilogue layout).
        var hiddenW = runtime.Download(weights.HiddenW, hiddenDim * hiddenDim);
        var classW = runtime.Download(weights.ClassW, numClasses * hiddenDim);

        ZeroGradients();

        // dHiddenAct[k] = sum_n ClassW[k,n] * dLogits[n]
        var dHiddenAct = new float[hiddenDim];
        for (int k = 0; k < hiddenDim; k++)
        {
            float s = 0f;
            for (int n = 0; n < numClasses; n++) s += classW[k * numClasses + n] * dLogits[n];
            dHiddenAct[k] = s;
        }

        // gelu backward: dHiddenPre = dHiddenAct * gelu'(hiddenPre)
        // NOTE: relu-like GELU derivative approximation; CPU GeluExact parity gap tracked in #1583.
        var dHiddenPre = new float[hiddenDim];
        for (int h = 0; h < hiddenDim; h++)
        {
            float x = lastHiddenPre[h];
            float g = x > 0 ? 1f : 0f;
            dHiddenPre[h] = dHiddenAct[h] * g;
        }

        // accumulate classifier grads [K,N]=[hiddenDim,numClasses]
        var classGradW = new float[numClasses * hiddenDim];
        var classGradB = (float[])dLogits.ToArray();
        for (int k = 0; k < hiddenDim; k++)
            for (int n = 0; n < numClasses; n++)
                classGradW[k * numClasses + n] += dLogits[n] * lastHiddenAct[k];

        // accumulate hidden grads [K,N]=[hiddenDim,hiddenDim]
        var hiddenGradW = new float[hiddenDim * hiddenDim];
        var hiddenGradB = new float[hiddenDim];
        for (int n = 0; n < hiddenDim; n++)
        {
            hiddenGradB[n] += dHiddenPre[n];
            for (int k = 0; k < hiddenDim; k++)
                hiddenGradW[k * hiddenDim + n] += dHiddenPre[n] * lastCls[k];
        }

        runtime.Upload(weights.ClassGradW, classGradW);
        runtime.Upload(weights.ClassGradB, classGradB);
        runtime.Upload(weights.HiddenGradW, hiddenGradW);
        runtime.Upload(weights.HiddenGradB, hiddenGradB);
    }

    /// <summary>
    /// Executes adam update.
    /// </summary>
    /// <param name="learningRate">The learning rate.</param>
    /// <param name="weightDecay">The weight decay.</param>
    public void AdamUpdate(float learningRate, float weightDecay)
    {
        ThrowIfDisposed();
        adamStep++;
        float c1 = 1f - MathF.Pow(Beta1, adamStep);
        float c2 = 1f - MathF.Pow(Beta2, adamStep);
        foreach (var p in weights.Parameters.Where(p => p.Trainable))
        {
            SilkLauncher.AdamUpdate(runtime, p.Weight, p.Gradient, p.FirstMoment, p.SecondMoment,
                learningRate, c1, c2, AdamEpsilon, weightDecay, p.Count);
        }
    }

    /// <summary>
    /// Executes zero gradients.
    /// </summary>
    public void ZeroGradients()
    {
        ThrowIfDisposed();
        foreach (var p in weights.Parameters.Where(p => p.Trainable))
        {
            if (p.Gradient != nint.Zero)
                SilkLauncher.Fill(runtime, p.Gradient, 0f, p.Count);
        }
    }

    /// <summary>
    /// Executes export checkpoint.
    /// </summary>
    /// <param name="Data">The data.</param>
    /// <param name="Shape">The shape.</param>
    public Dictionary<string, (float[] Data, int[] Shape)> ExportCheckpoint() => weights.Export();

    /// <summary>
    /// Releases resources used by this instance.
    /// </summary>
    public void Dispose()
    {
        if (disposed) return;
        disposed = true;
        runtime.Release(clsBuf);
        runtime.Release(hiddenOut);
        runtime.Release(hiddenAct);
        runtime.Release(logitsBuf);
        weights.Dispose();
    }

    void ThrowIfDisposed() => ObjectDisposedException.ThrowIf(disposed, this);
}
