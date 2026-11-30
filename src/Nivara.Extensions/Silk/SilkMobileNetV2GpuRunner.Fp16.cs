namespace Nivara.Silk;

public sealed partial class SilkMobileNetV2GpuRunner
{
    /// <summary>Initializes a new instance for Half (fp16) weights.</summary>
    public SilkMobileNetV2GpuRunner(
        SilkRuntime runtime,
        Dictionary<string, (Half[] Data, int[] Shape)> tensors,
        int numClasses = 1001)
        : this(runtime, ToUshort(tensors), numClasses, isBf16: false, isFp16: true)
    {
    }

    internal static Dictionary<string, (ushort[] Data, int[] Shape)> ToUshort(
        Dictionary<string, (Half[] Data, int[] Shape)> tensors)
    {
        var result = new Dictionary<string, (ushort[] Data, int[] Shape)>(tensors.Count);
        foreach (var kv in tensors)
        {
            var src = kv.Value.Data;
            var arr = new ushort[src.Length];
            System.Runtime.InteropServices.MemoryMarshal.Cast<Half, ushort>(src.AsSpan()).CopyTo(arr.AsSpan());
            result[kv.Key] = (arr, kv.Value.Shape);
        }
        return result;
    }
}
