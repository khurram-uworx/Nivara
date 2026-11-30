using System.Numerics;

namespace Nivara.Silk;

public sealed partial class SilkMobileNetV2GpuRunner
{
    /// <summary>Initializes a new instance for BFloat16 weights.</summary>
    public SilkMobileNetV2GpuRunner(
        SilkRuntime runtime,
        Dictionary<string, (BFloat16[] Data, int[] Shape)> tensors,
        int numClasses = 1001)
        : this(runtime, ToUshort(tensors), numClasses, isBf16: true, isFp16: false)
    {
    }

    internal static Dictionary<string, (ushort[] Data, int[] Shape)> ToUshort(
        Dictionary<string, (BFloat16[] Data, int[] Shape)> tensors)
    {
        var result = new Dictionary<string, (ushort[] Data, int[] Shape)>(tensors.Count);
        foreach (var kv in tensors)
        {
            var src = kv.Value.Data;
            var arr = new ushort[src.Length];
            System.Runtime.InteropServices.MemoryMarshal.Cast<BFloat16, ushort>(src.AsSpan()).CopyTo(arr.AsSpan());
            result[kv.Key] = (arr, kv.Value.Shape);
        }
        return result;
    }
}
