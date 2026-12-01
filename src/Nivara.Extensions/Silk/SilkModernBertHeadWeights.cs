namespace Nivara.Silk;

/// <summary>F32 weights for the ModernBERT classification head on the Silk (OpenCL) device.</summary>
public sealed class SilkModernBertHeadWeights : IDisposable
{
    /// <summary>The hidden dim.</summary>
    public readonly int HiddenDim;
    /// <summary>The num classes.</summary>
    public readonly int NumClasses;

    /// <summary>The hidden w.</summary>
    public readonly nint HiddenW;
    /// <summary>The hidden b.</summary>
    public readonly nint HiddenB;
    /// <summary>The hidden grad w.</summary>
    public readonly nint HiddenGradW;
    /// <summary>The hidden grad b.</summary>
    public readonly nint HiddenGradB;
    /// <summary>The hidden m1 w.</summary>
    public readonly nint HiddenM1W;
    /// <summary>The hidden m1 b.</summary>
    public readonly nint HiddenM1B;
    /// <summary>The hidden m2 w.</summary>
    public readonly nint HiddenM2W;
    /// <summary>The hidden m2 b.</summary>
    public readonly nint HiddenM2B;

    /// <summary>The class w.</summary>
    public readonly nint ClassW;
    /// <summary>The class b.</summary>
    public readonly nint ClassB;
    /// <summary>The class grad w.</summary>
    public readonly nint ClassGradW;
    /// <summary>The class grad b.</summary>
    public readonly nint ClassGradB;
    /// <summary>The class m1 w.</summary>
    public readonly nint ClassM1W;
    /// <summary>The class m1 b.</summary>
    public readonly nint ClassM1B;
    /// <summary>The class m2 w.</summary>
    public readonly nint ClassM2W;
    /// <summary>The class m2 b.</summary>
    public readonly nint ClassM2B;

    readonly SilkRuntime runtime;
    readonly List<nint> owned = [];
    bool disposed;

    /// <summary>
    /// Executes narrow matrix.
    /// </summary>
    /// <summary>
    /// Executes trainable.
    /// </summary>
    /// <summary>
    /// Executes count.
    /// </summary>
    /// <summary>
    /// Executes second moment.
    /// </summary>
    /// <summary>
    /// Executes first moment.
    /// </summary>
    /// <summary>
    /// Executes gradient.
    /// </summary>
    /// <summary>
    /// Executes weight.
    /// </summary>
    /// <summary>
    /// Initializes a new instance of the <see cref="Param"/> class.
    /// </summary>
    /// <summary>
    /// Represents param.
    /// </summary>
    public sealed record Param(nint Weight, nint Gradient, nint FirstMoment, nint SecondMoment, int Count, bool Trainable, bool NarrowMatrix);

    /// <summary>Gets parameters.</summary>
    public List<Param> Parameters { get; } = [];

    /// <summary>
    /// Initializes a new instance of the <see cref="SilkModernBertHeadWeights"/> class.
    /// </summary>
    /// <param name="runtime">The runtime.</param>
    /// <param name="hiddenDim">The hidden dim.</param>
    /// <param name="numClasses">The num classes.</param>
    /// <param name="trainable">The trainable.</param>
    public SilkModernBertHeadWeights(SilkRuntime runtime, int hiddenDim, int numClasses, bool trainable = true)
    {
        ArgumentNullException.ThrowIfNull(runtime);
        if (hiddenDim <= 0) throw new ArgumentOutOfRangeException(nameof(hiddenDim));
        if (numClasses <= 0) throw new ArgumentOutOfRangeException(nameof(numClasses));

        this.runtime = runtime;
        HiddenDim = hiddenDim;
        NumClasses = numClasses;

        int h2 = hiddenDim * hiddenDim;
        int hc = numClasses * hiddenDim;

        HiddenW = Alloc(h2); HiddenB = Alloc(hiddenDim);
        HiddenGradW = Alloc(h2); HiddenGradB = Alloc(hiddenDim);
        HiddenM1W = Alloc(h2); HiddenM1B = Alloc(hiddenDim);
        HiddenM2W = Alloc(h2); HiddenM2B = Alloc(hiddenDim);

        ClassW = Alloc(hc); ClassB = Alloc(numClasses);
        ClassGradW = Alloc(hc); ClassGradB = Alloc(numClasses);
        ClassM1W = Alloc(hc); ClassM1B = Alloc(numClasses);
        ClassM2W = Alloc(hc); ClassM2B = Alloc(numClasses);

        var rng = new Random(7);
        Init(HiddenW, h2, rng);
        Init(HiddenB, hiddenDim, rng);
        Init(ClassW, hc, rng);
        Init(ClassB, numClasses, rng);

        if (trainable)
        {
            Parameters.Add(new Param(HiddenW, HiddenGradW, HiddenM1W, HiddenM2W, h2, true, false));
            Parameters.Add(new Param(HiddenB, HiddenGradB, HiddenM1B, HiddenM2B, hiddenDim, true, false));
            Parameters.Add(new Param(ClassW, ClassGradW, ClassM1W, ClassM2W, hc, true, false));
            Parameters.Add(new Param(ClassB, ClassGradB, ClassM1B, ClassM2B, numClasses, true, false));
        }
    }

    void Init(nint buf, int count, Random rng)
    {
        var data = new float[count];
        for (int i = 0; i < count; i++) data[i] = (float)(rng.NextDouble() * 2 - 1) * 0.01f;
        runtime.Upload(buf, data);
    }

    nint Alloc(int count)
    {
        nint b = runtime.Allocate(count);
        owned.Add(b);
        return b;
    }

    /// <summary>
    /// Executes export.
    /// </summary>
    /// <param name="Data">The data.</param>
    /// <param name="Shape">The shape.</param>
    public Dictionary<string, (float[] Data, int[] Shape)> Export()
    {
        var dict = new Dictionary<string, (float[] Data, int[] Shape)>();
        // Device Gemm layout is [K,N]=[in,out]; export checkpoints as [N,K]=[out,in] for LoadLinear compatibility.
        var hwDev = runtime.Download(HiddenW, HiddenDim * HiddenDim);
        var hw = new float[HiddenDim * HiddenDim];
        for (int k = 0; k < HiddenDim; k++)
            for (int n = 0; n < HiddenDim; n++)
                hw[n * HiddenDim + k] = hwDev[k * HiddenDim + n];
        dict["head.hidden.weight"] = (hw, new[] { HiddenDim, HiddenDim });

        dict["head.hidden.bias"] = (runtime.Download(HiddenB, HiddenDim), new[] { HiddenDim });

        var cwDev = runtime.Download(ClassW, NumClasses * HiddenDim);
        var cw = new float[NumClasses * HiddenDim];
        for (int k = 0; k < HiddenDim; k++)
            for (int n = 0; n < NumClasses; n++)
                cw[n * HiddenDim + k] = cwDev[k * NumClasses + n];
        dict["head.classifier.weight"] = (cw, new[] { NumClasses, HiddenDim });

        dict["head.classifier.bias"] = (runtime.Download(ClassB, NumClasses), new[] { NumClasses });
        return dict;
    }

    /// <summary>
    /// Releases resources used by this instance.
    /// </summary>
    public void Dispose()
    {
        if (disposed) return;
        disposed = true;
        foreach (nint b in owned) runtime.Release(b);
        owned.Clear();
    }
}
