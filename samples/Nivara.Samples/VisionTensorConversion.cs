using System.Numerics;

namespace Nivara.Samples;

/// <summary>
/// Shared narrow-weight conversion for the CPU vision reference models and the Silk vision runners.
/// Both the sample CLI and the GPU-gated parity tests must ingest the same rounded weights.
/// </summary>
internal static class VisionTensorConversion
{
    public static Dictionary<string, (BFloat16[] Data, int[] Shape)> ToBFloat16(
        Dictionary<string, (float[] Data, int[] Shape)> src)
    {
        var result = new Dictionary<string, (BFloat16[] Data, int[] Shape)>(src.Count);
        foreach (var (key, value) in src)
        {
            var data = new BFloat16[value.Data.Length];
            for (int i = 0; i < data.Length; i++)
                data[i] = (BFloat16)value.Data[i];
            result[key] = (data, value.Shape);
        }

        return result;
    }

    public static Dictionary<string, (Half[] Data, int[] Shape)> ToHalf(
        Dictionary<string, (float[] Data, int[] Shape)> src)
    {
        var result = new Dictionary<string, (Half[] Data, int[] Shape)>(src.Count);
        foreach (var (key, value) in src)
        {
            var data = new Half[value.Data.Length];
            for (int i = 0; i < data.Length; i++)
                data[i] = (Half)value.Data[i];
            result[key] = (data, value.Shape);
        }

        return result;
    }
}
