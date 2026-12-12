using Nivara.Tests.Docs;
using System.Buffers.Binary;
using System.Security.Cryptography;
using System.Text.Json;

namespace Nivara.Tests.AutoDiff;

/// <summary>
/// Reads the gguf-py reference adapters committed under
/// <c>tests/Nivara.Tests/AutoDiff/Fixtures/Gguf</c>. The manifest is the assertion oracle: it carries
/// the artifact-side input, the exact reference payload bytes, and the reference dequantized values
/// already transposed into Nivara layout, so tests never re-implement the layout rule.
/// </summary>
static class GgufReferenceFixtures
{
    const string FixtureDirectory = "tests/Nivara.Tests/AutoDiff/Fixtures/Gguf";

    internal static ReferenceFixture Load(string stem)
    {
        var directory = Path.Combine(DocSnippetExtractor.RepoRoot, FixtureDirectory);
        var ggufPath = Path.Combine(directory, stem + ".gguf");
        var manifestPath = Path.Combine(directory, stem + ".json");

        using var document = JsonDocument.Parse(File.ReadAllText(manifestPath));
        var root = document.RootElement;
        var slot = root.GetProperty("slot");

        var tensors = root.GetProperty("tensors").EnumerateArray()
            .Select(ToTensor)
            .ToDictionary(t => t.Name, StringComparer.Ordinal);

        var layer = slot.GetProperty("layer").GetInt32();
        var target = slot.GetProperty("target").GetString()!;
        var baseName = $"blk.{layer}.attn_{target}.weight";

        return new ReferenceFixture
        {
            GgufPath = ggufPath,
            GgufSha256 = root.GetProperty("file_sha256").GetString()!,
            Alpha = root.GetProperty("alpha").GetSingle(),
            Architecture = root.GetProperty("architecture").GetString()!,
            Layer = layer,
            Target = target,
            InFeatures = slot.GetProperty("in_features").GetInt32(),
            Rank = slot.GetProperty("rank").GetInt32(),
            OutFeatures = slot.GetProperty("out_features").GetInt32(),
            A = tensors[baseName + ".lora_a"],
            B = tensors[baseName + ".lora_b"],
        };
    }

    static ReferenceTensor ToTensor(JsonElement element) => new()
    {
        Name = element.GetProperty("name").GetString()!,
        Dtype = element.GetProperty("dtype").GetString()!,
        GgmlType = element.GetProperty("ggml_type").GetInt32(),
        Ne = element.GetProperty("ne").EnumerateArray().Select(v => v.GetInt32()).ToArray(),
        NivaraInput = ReadFloats(element.GetProperty("nivara_input_b64")),
        Payload = Convert.FromBase64String(element.GetProperty("payload_b64").GetString()!),
        PayloadSha256 = element.GetProperty("payload_sha256").GetString()!,
        NivaraExpected = ReadFloats(element.GetProperty("nivara_expected_b64")),
    };

    static float[] ReadFloats(JsonElement element)
    {
        var bytes = Convert.FromBase64String(element.GetString()!);
        var values = new float[bytes.Length / sizeof(float)];
        for (int i = 0; i < values.Length; i++)
            values[i] = BinaryPrimitives.ReadSingleLittleEndian(bytes.AsSpan(i * sizeof(float), sizeof(float)));
        return values;
    }

    internal static string Sha256(string path) => Sha256(File.ReadAllBytes(path));

    internal static string Sha256(byte[] bytes) => Convert.ToHexString(SHA256.HashData(bytes)).ToLowerInvariant();

    /// <summary>Bit patterns, so an assertion on these is exact by construction rather than by tolerance.</summary>
    internal static int[] Bits(IEnumerable<float> values) => values.Select(BitConverter.SingleToInt32Bits).ToArray();

    internal sealed class ReferenceFixture
    {
        public required string GgufPath { get; init; }
        public required string GgufSha256 { get; init; }
        public required string Architecture { get; init; }
        public required float Alpha { get; init; }
        public required int Layer { get; init; }
        public required string Target { get; init; }
        public required int InFeatures { get; init; }
        public required int Rank { get; init; }
        public required int OutFeatures { get; init; }
        public required ReferenceTensor A { get; init; }
        public required ReferenceTensor B { get; init; }
    }

    internal sealed class ReferenceTensor
    {
        public required string Name { get; init; }
        public required string Dtype { get; init; }
        public required int GgmlType { get; init; }
        public required int[] Ne { get; init; }
        public required float[] NivaraInput { get; init; }
        public required byte[] Payload { get; init; }
        public required string PayloadSha256 { get; init; }
        public required float[] NivaraExpected { get; init; }
    }
}
