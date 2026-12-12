using Nivara.AI;
using Nivara.Silk;
using NUnit.Framework;
using System.Security.Cryptography;

namespace Nivara.Tests.Gpu;

/// <summary>
/// Real-checkpoint CPU (reference) ↔ Silk parity gate for EmbeddingGemma-2-270m text embeddings (#1703).
///
/// <para>
/// This test is <b>automated and GPU-gated</b>, but requires a local checkpoint under
/// <c>samples/data/embeddinggemma2</c> and an OpenCL-capable GPU. It
/// <see cref="Assert.Ignore(string?)">ignores</see> cleanly when prerequisites are missing, so
/// CI/CD/Release Readiness do not run it as a release claim. It is an evidence probe, not blanket
/// device-independent certification.
/// </para>
///
/// <para>
/// Tolerance is a device/driver-sensitive summation-order bound: <c>max(|cpu-silk| / (1+|cpu|)) &lt;= 1e-3</c>
/// for L2-normalized pooled embeddings. Tighten only with captured evidence.
/// </para>
/// </summary>
[TestFixture]
[Category("Gpu")]
public sealed class SilkEmbeddingGemma2RealCheckpointParityTests
{
    const string ModelId = "google/embeddinggemma-2";
    const int ExpectedEmbeddingDim = 768;
    const int MaxSeqLen = 512;
    const double MaxScaledResidual = 1e-3;
    const double MinCosine = 0.999; // conservative floor; local smoke reported cosine matrix identical to 4dp

    static readonly string[] Sentences =
    [
        "I cannot sign in to my account password reset",
        "charged twice on my invoice payment",
        "package not delivered tracking stuck",
        "I was billed twice and need a refund",
    ];

    static string RepoRoot => Path.GetFullPath(Path.Combine(
        TestContext.CurrentContext.TestDirectory, "..", "..", "..", "..", ".."));

    static string DataDir => Path.Combine(RepoRoot, "samples", "data", "embeddinggemma2");

    static void RequireOpenCl()
    {
        try { using var probe = new SilkRuntime(); }
        catch { Assert.Ignore("No OpenCL GPU available; skipping EmbeddingGemma2 real-checkpoint Silk parity test."); }
    }

    static string RequireFile(string path)
    {
        if (!File.Exists(path))
            Assert.Ignore($"EmbeddingGemma2 checkpoint file absent: {path}. Real-checkpoint parity tests are local-checkpoint gates.");
        return path;
    }

    static string ReadPinnedRevision(string modelDir)
    {
        var revisionPath = Path.Combine(modelDir, "revision.txt");
        if (File.Exists(revisionPath))
        {
            var value = File.ReadAllText(revisionPath).Trim();
            if (!string.IsNullOrWhiteSpace(value))
                return value;
        }

        return "local-snapshot";
    }

    static string Sha256Hex(string path)
    {
        using var stream = File.OpenRead(path);
        var hash = SHA256.HashData(stream);
        return Convert.ToHexString(hash).ToLowerInvariant();
    }

    static void AssertAllFinite(ReadOnlySpan<float> values, string context)
    {
        for (int i = 0; i < values.Length; i++)
        {
            Assert.That(float.IsFinite(values[i]), Is.True,
                $"{context}: non-finite value at index {i}: {values[i]}");
        }
    }

    static void AssertScaledClose(ReadOnlySpan<float> actual, ReadOnlySpan<float> expected, string context)
    {
        Assert.That(actual.Length, Is.EqualTo(expected.Length), $"{context}: length");
        double maxScaled = 0;
        float maxAbs = 0;
        int worst = -1;
        for (int i = 0; i < expected.Length; i++)
        {
            float diff = MathF.Abs(actual[i] - expected[i]);
            if (diff > maxAbs) maxAbs = diff;
            double scaled = diff / (1.0 + Math.Abs(expected[i]));
            if (scaled > maxScaled)
            {
                maxScaled = scaled;
                worst = i;
            }
        }

        Assert.That(maxScaled, Is.LessThanOrEqualTo(MaxScaledResidual),
            $"{context}: max scaled residual {maxScaled:E3} > {MaxScaledResidual:E3} (maxAbs={maxAbs:E3}, worst={worst}, expected={expected[worst >= 0 ? worst : 0]:G9}, actual={actual[worst >= 0 ? worst : 0]:G9})");
    }

    static double Dot(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        double sum = 0;
        for (int i = 0; i < a.Length; i++)
            sum += (double)a[i] * b[i];
        return sum;
    }

    static double L2Norm(ReadOnlySpan<float> v)
    {
        return Math.Sqrt(Dot(v, v));
    }

    static double Cosine(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        double denom = L2Norm(a) * L2Norm(b);
        if (denom <= 0)
            return 0;
        return Dot(a, b) / denom;
    }

    [Test]
    public void EmbeddingGemma2_RealCheckpoint_CpuVsSilk_PooledEmbeddingParity()
    {
        RequireOpenCl();

        string modelDir = DataDir;
        string configPath = RequireFile(Path.Combine(modelDir, "config.json"));
        string modelPath = RequireFile(Path.Combine(modelDir, "model.safetensors"));
        string tokenizerPath = RequireFile(Path.Combine(modelDir, "tokenizer.model"));

        string revision = ReadPinnedRevision(modelDir);
        string modelHash = Sha256Hex(modelPath);
        TestContext.Out.WriteLine($"model_id: {ModelId}");
        TestContext.Out.WriteLine($"revision: {revision}");
        TestContext.Out.WriteLine($"model.safetensors.sha256: {modelHash}");
        TestContext.Out.WriteLine($"max_seq_len: {MaxSeqLen}");

        var tokenizer = EmbeddingGemma2Tokenizer.LoadFromDirectory(modelDir);
        using var cpu = EmbeddingGemma2CpuSession.Open(modelDir, MaxSeqLen, revision);
        using var silk = SilkEmbeddingGemma2Session.Open(modelDir, MaxSeqLen, revision);

        Assert.That(cpu.EmbeddingDimension, Is.EqualTo(ExpectedEmbeddingDim), "CPU embedding dimension");
        Assert.That(silk.EmbeddingDimension, Is.EqualTo(ExpectedEmbeddingDim), "Silk embedding dimension");
        Assert.That(cpu.Profile.ModelId, Is.EqualTo(ModelId), "CPU profile model id");
        Assert.That(silk.Profile.ModelId, Is.EqualTo(ModelId), "Silk profile model id");
        Assert.That(cpu.Profile.Revision, Is.EqualTo(revision), "CPU profile revision pin");
        Assert.That(silk.Profile.Revision, Is.EqualTo(revision), "Silk profile revision pin");

        var cpuEmbeddings = new float[Sentences.Length][];
        var silkEmbeddings = new float[Sentences.Length][];

        for (int i = 0; i < Sentences.Length; i++)
        {
            string sentence = Sentences[i];
            cpuEmbeddings[i] = cpu.Embed(sentence);

            string formatted = silk.Profile.FormatPrompt(sentence);
            var (ids, mask, len) = tokenizer.EncodePadded(formatted, MaxSeqLen);
            silkEmbeddings[i] = silk.Embed(ids, mask, len);

            Assert.That(cpuEmbeddings[i].Length, Is.EqualTo(ExpectedEmbeddingDim), $"CPU dim [{i}]");
            Assert.That(silkEmbeddings[i].Length, Is.EqualTo(ExpectedEmbeddingDim), $"Silk dim [{i}]");
            AssertAllFinite(cpuEmbeddings[i], $"CPU embedding [{i}]");
            AssertAllFinite(silkEmbeddings[i], $"Silk embedding [{i}]");

            double cpuNorm = L2Norm(cpuEmbeddings[i]);
            double silkNorm = L2Norm(silkEmbeddings[i]);
            TestContext.Out.WriteLine($"[{i}] cpu_norm={cpuNorm:F6} silk_norm={silkNorm:F6} cosine={Cosine(cpuEmbeddings[i], silkEmbeddings[i]):F6}");
            Assert.That(cpuNorm, Is.EqualTo(1.0).Within(1e-3), $"CPU norm [{i}]");
            Assert.That(silkNorm, Is.EqualTo(1.0).Within(1e-3), $"Silk norm [{i}]");

            AssertScaledClose(silkEmbeddings[i], cpuEmbeddings[i], $"EmbeddingGemma2 real-checkpoint CPU↔Silk embedding [{i}]");
            Assert.That(Cosine(cpuEmbeddings[i], silkEmbeddings[i]), Is.GreaterThanOrEqualTo(MinCosine), $"CPU↔Silk cosine [{i}]");
        }

        TestContext.Out.WriteLine("CPU cosine matrix:");
        PrintCosineMatrix(cpuEmbeddings);
        TestContext.Out.WriteLine("Silk cosine matrix:");
        PrintCosineMatrix(silkEmbeddings);
    }

    static void PrintCosineMatrix(float[][] embeddings)
    {
        for (int i = 0; i < embeddings.Length; i++)
        {
            var row = new List<string>(embeddings.Length);
            for (int j = 0; j < embeddings.Length; j++)
                row.Add(Cosine(embeddings[i], embeddings[j]).ToString("F4", System.Globalization.CultureInfo.InvariantCulture));
            TestContext.Out.WriteLine(string.Join(" ", row));
        }
    }
}
