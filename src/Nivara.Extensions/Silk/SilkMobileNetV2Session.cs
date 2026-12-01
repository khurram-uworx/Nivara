using System.Numerics;

namespace Nivara.Silk;

/// <summary>
/// Session-owning public entrypoint for MobileNetV2 Silk/OpenCL inference.
/// Creates and owns a <see cref="SilkRuntime"/> for the lifetime of the session.
/// For advanced composition where callers manage a shared <see cref="SilkRuntime"/>,
/// use <see cref="SilkMobileNetV2GpuRunner"/> directly.
/// </summary>
public sealed class SilkMobileNetV2Session : IDisposable
{
    readonly SilkRuntime runtime;
    readonly SilkMobileNetV2GpuRunner runner;

    bool disposed;

    /// <summary>
    /// Initializes a new instance of the <see cref="SilkMobileNetV2Session"/> class.
    /// </summary>
    /// <param name="tensors">The tensors.</param>
    /// <param name="numClasses">The num classes.</param>
    public SilkMobileNetV2Session(Dictionary<string, (float[] Data, int[] Shape)> tensors, int numClasses = 1001)
    {
        runtime = new SilkRuntime();
        try { runner = new SilkMobileNetV2GpuRunner(runtime, tensors, numClasses); }
        catch { runtime.Dispose(); throw; }
    }

    /// <summary>
    /// Initializes a new instance of the <see cref="SilkMobileNetV2Session"/> class.
    /// </summary>
    /// <param name="tensors">The tensors.</param>
    /// <param name="numClasses">The num classes.</param>
    public SilkMobileNetV2Session(Dictionary<string, (BFloat16[] Data, int[] Shape)> tensors, int numClasses = 1001)
    {
        runtime = new SilkRuntime();
        try { runner = new SilkMobileNetV2GpuRunner(runtime, tensors, numClasses); }
        catch { runtime.Dispose(); throw; }
    }

    /// <summary>
    /// Initializes a new instance of the <see cref="SilkMobileNetV2Session"/> class.
    /// </summary>
    /// <param name="tensors">The tensors.</param>
    /// <param name="numClasses">The num classes.</param>
    public SilkMobileNetV2Session(Dictionary<string, (Half[] Data, int[] Shape)> tensors, int numClasses = 1001)
    {
        runtime = new SilkRuntime();
        try { runner = new SilkMobileNetV2GpuRunner(runtime, tensors, numClasses); }
        catch { runtime.Dispose(); throw; }
    }

    /// <summary>
    /// Opens a MobileNetV2 Silk session that owns its runtime.
    /// </summary>
    /// <param name="tensors">The tensors.</param>
    /// <param name="numClasses">The num classes.</param>
    /// <returns>The result.</returns>
    public static SilkMobileNetV2Session Open(Dictionary<string, (float[] Data, int[] Shape)> tensors, int numClasses = 1001)
        => new(tensors, numClasses);

    /// <summary>
    /// Opens a MobileNetV2 Silk session that owns its runtime.
    /// </summary>
    /// <param name="tensors">The tensors.</param>
    /// <param name="numClasses">The num classes.</param>
    /// <returns>The result.</returns>
    public static SilkMobileNetV2Session Open(Dictionary<string, (BFloat16[] Data, int[] Shape)> tensors, int numClasses = 1001)
        => new(tensors, numClasses);

    /// <summary>
    /// Opens a MobileNetV2 Silk session that owns its runtime.
    /// </summary>
    /// <param name="tensors">The tensors.</param>
    /// <param name="numClasses">The num classes.</param>
    /// <returns>The result.</returns>
    public static SilkMobileNetV2Session Open(Dictionary<string, (Half[] Data, int[] Shape)> tensors, int numClasses = 1001)
        => new(tensors, numClasses);

    /// <summary>Gets device name.</summary>
    public string DeviceName => runtime.DeviceName;

    /// <inheritdoc cref="SilkRuntime.DeviceDescription"/>
    public string DeviceDescription => runtime.DeviceDescription;

    /// <summary>
    /// Runs the forward pass.
    /// </summary>
    /// <param name="inputNchw">The input NCHW tensor.</param>
    /// <returns>The result.</returns>
    public float[] Forward(float[] inputNchw) => runner.Forward(inputNchw);

    /// <summary>
    /// Releases resources used by this instance.
    /// </summary>
    public void Dispose()
    {
        if (disposed) return;
        disposed = true;
        runner.Dispose();
        runtime.Dispose();
    }
}
