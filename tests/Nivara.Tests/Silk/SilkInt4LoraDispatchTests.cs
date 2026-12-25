using NUnit.Framework;

namespace Nivara.Tests.Silk;

/// <summary>
/// Pins the two call-site fixes that a numeric test cannot see while INT4 and INT8
/// block sizes are both 32, and that CI cannot see because the GPU parity is category-excluded.
/// </summary>
public sealed class SilkInt4LoraDispatchTests
{
    [Test]
    public void SmolLmGemmWithLora_PassesInt4Weights()
    {
        string source = File.ReadAllText(Runner("SilkSmolLMGpuRunner.cs"));
        Assert.That(source, Does.Contain("bf16Weights, int8Weights, int4Weights);"));
    }

    [Test]
    public void LoraActiveRope_UsesFormatBlockCount()
    {
        Assert.Multiple(() =>
        {
            foreach (string file in new[] { "SilkQwenGpuRunner.cs", "SilkSmolLMGpuRunner.cs" })
            {
                string source = File.ReadAllText(Runner(file));
                Assert.That(source, Does.Contain("int baseNumBlocks = QuantNumBlocks(aCols);"), file);
                Assert.That(source, Does.Contain("int4Weights ? SilkInt4Quantizer.BlockSize : SilkInt8Quantizer.BlockSize"), file);
            }
        });
    }

    static string Runner(string file)
    {
        string? dir = AppContext.BaseDirectory;
        for (int i = 0; i < 8 && dir is not null; i++)
        {
            string candidate = Path.Combine(dir, "src", "Nivara.Extensions", "Silk", file);
            if (File.Exists(candidate)) return candidate;
            dir = Path.GetDirectoryName(dir);
        }

        Assert.Fail($"Could not locate {file} from {AppContext.BaseDirectory}");
        return file;
    }
}
