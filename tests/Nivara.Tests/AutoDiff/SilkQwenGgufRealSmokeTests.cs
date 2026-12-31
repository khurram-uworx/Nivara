using Nivara.AI;
using Nivara.Silk;
using NUnit.Framework;

namespace Nivara.Tests.AutoDiff;

/// <summary>
/// Real local GGUF smoke witnesses for the generalized Silk raw-load path (#2138).
/// These tests are ignored when the referenced artifact or OpenCL/Silk runtime is unavailable.
/// <para>
/// Witness source/path convention:
/// - Qwen2.5-0.5B-Instruct GGUF files from https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF
///   (same model family as the locked Q4_K_M ollama smoke used by #1843 / #2133-era Silk GGUF tests).
/// - Resolution order: NIVARA_TEST_QWEN25_GGUF_DIR/&lt;file&gt;, then D:\models\Qwen2.5-0.5B-Instruct-GGUF\&lt;file&gt;,
///   then HF cache snapshots under %USERPROFILE%\.cache\huggingface\hub\models--Qwen--Qwen2.5-0.5B-Instruct-GGUF\snapshots\*\&lt;file&gt;.
/// - Recommended download (investigation/local witness): <c>hf download Qwen/Qwen2.5-0.5B-Instruct-GGUF &lt;file&gt; --local-dir D:\models\Qwen2.5-0.5B-Instruct-GGUF</c>
/// </para>
/// </summary>
[TestFixture]
public sealed class SilkQwenGgufRealSmokeTests
{
    static readonly int[] Qwen25Prompt =
    [
        151643, 151644, 8948, 198, 2610, 525, 264, 10950, 17847, 13, 151645, 198,
        151644, 872, 198, 3838, 374, 279, 6722, 315, 9625, 30, 151645, 198,
        151644, 77091, 198
    ];

    [Test]
    [Category("Gpu")]
    public void OpenGguf_RealQwen25F16_PrefillAndDecode_WhenArtifactPresent()
    {
        string? ggufPath = ResolveWitnessPath("qwen2.5-0.5b-instruct-fp16.gguf");
        if (ggufPath is null)
            Assert.Ignore(WitnessMissingMessage("qwen2.5-0.5b-instruct-fp16.gguf"));

        AssertRealSmoke(ggufPath);
    }

    [Test]
    [Category("Gpu")]
    public void OpenGguf_RealQwen25Q8_0_PrefillAndDecode_WhenArtifactPresent()
    {
        string? ggufPath = ResolveWitnessPath("qwen2.5-0.5b-instruct-q8_0.gguf");
        if (ggufPath is null)
            Assert.Ignore(WitnessMissingMessage("qwen2.5-0.5b-instruct-q8_0.gguf"));

        AssertRealSmoke(ggufPath);
    }

    [Test]
    [Category("Gpu")]
    public void OpenGguf_RealQwen25Q4_0_PrefillAndDecode_WhenArtifactPresent()
    {
        string? ggufPath = ResolveWitnessPath("qwen2.5-0.5b-instruct-q4_0.gguf");
        if (ggufPath is null)
            Assert.Ignore(WitnessMissingMessage("qwen2.5-0.5b-instruct-q4_0.gguf"));

        AssertRealSmoke(ggufPath);
    }

    [Test]
    [Category("Gpu")]
    public void OpenGguf_RealQwen25Q5_0_PrefillAndDecode_WhenArtifactPresent()
    {
        string? ggufPath = ResolveWitnessPath("qwen2.5-0.5b-instruct-q5_0.gguf");
        if (ggufPath is null)
            Assert.Ignore(WitnessMissingMessage("qwen2.5-0.5b-instruct-q5_0.gguf"));

        AssertRealSmoke(ggufPath);
    }

    [Test]
    [Category("Gpu")]
    public void OpenGguf_RealQwen25Q6_K_PrefillAndDecode_WhenArtifactPresent()
    {
        string? ggufPath = ResolveWitnessPath("qwen2.5-0.5b-instruct-q6_k.gguf");
        if (ggufPath is null)
            Assert.Ignore(WitnessMissingMessage("qwen2.5-0.5b-instruct-q6_k.gguf"));

        AssertRealSmoke(ggufPath);
    }

    static void AssertRealSmoke(string ggufPath)
    {
        var config = LoadSilkConfig(ggufPath);

        try
        {
            using var probe = new SilkRuntime(enableQueueProfiling: false);
        }
        catch (Exception ex)
        {
            Assert.Ignore($"OpenCL/Silk runtime unavailable: {ex.Message}");
            return;
        }

        using var session = SilkQwenSession.OpenGguf(config, ggufPath, enableQueueProfiling: false);
        int first = session.ForwardPrefillArgmax(Qwen25Prompt);
        Assert.That(first, Is.GreaterThanOrEqualTo(0).And.LessThan(config.VocabSize));

        int second = session.ForwardCachedArgmax(first, Qwen25Prompt.Length);
        Assert.That(second, Is.GreaterThanOrEqualTo(0).And.LessThan(config.VocabSize));
    }

    static QwenSilkConfig LoadSilkConfig(string ggufPath)
    {
        var (ggufConfig, _) = GgufQwenModelReader.LoadRawMapped(ggufPath);
        return new QwenSilkConfig
        {
            VocabSize = ggufConfig.VocabSize,
            HiddenSize = ggufConfig.HiddenSize,
            IntermediateSize = ggufConfig.IntermediateSize,
            NumAttentionHeads = ggufConfig.NumAttentionHeads,
            NumKeyValueHeads = ggufConfig.NumKeyValueHeads,
            NumHiddenLayers = ggufConfig.NumHiddenLayers,
            MaxPositionEmbeddings = Math.Min(ggufConfig.MaxPositionEmbeddings, 512),
            RmsNormEps = ggufConfig.RmsNormEps,
            RopeTheta = ggufConfig.RopeTheta
        };
    }

    internal static string? ResolveWitnessPath(string fileName)
    {
        string? dir = Environment.GetEnvironmentVariable("NIVARA_TEST_QWEN25_GGUF_DIR");
        if (!string.IsNullOrWhiteSpace(dir))
        {
            string envPath = Path.Combine(dir, fileName);
            if (File.Exists(envPath))
                return envPath;
        }

        string localModelsPath = Path.Combine(@"D:\models", "Qwen2.5-0.5B-Instruct-GGUF", fileName);
        if (File.Exists(localModelsPath))
            return localModelsPath;

        string hfHub = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".cache", "huggingface", "hub", "models--Qwen--Qwen2.5-0.5B-Instruct-GGUF", "snapshots");
        if (Directory.Exists(hfHub))
        {
            foreach (string snapshot in Directory.EnumerateDirectories(hfHub))
            {
                string candidate = Path.Combine(snapshot, fileName);
                if (File.Exists(candidate))
                    return candidate;
            }
        }

        return null;
    }

    internal static string WitnessMissingMessage(string fileName)
        => $"Real GGUF witness '{fileName}' not present. Set NIVARA_TEST_QWEN25_GGUF_DIR or download: hf download Qwen/Qwen2.5-0.5B-Instruct-GGUF {fileName} --local-dir D:\\models\\Qwen2.5-0.5B-Instruct-GGUF";
}
