using Nivara.AI;
using Nivara.IO;
using NUnit.Framework;
using System.Text;

namespace Nivara.Tests.AutoDiff;

/// <summary>
/// Pins the Q4_0/Q8_0 GGUF LoRA codecs against third-party reference data. The round-trip tests in
/// <see cref="GgufLoraAdapterIOTests"/> cannot tell a correct implementation from a symmetric mistake
/// (a swapped nibble half that is swapped again on decode round-trips cleanly), so these fixtures come
/// from gguf-py via <c>Fixtures/Gguf/generate_reference_adapter.py</c>.
/// </summary>
/// <remarks>
/// The assertions are bit-exact rather than tolerance-banded on purpose: a block value is one of
/// <c>±8…0</c> (Q4_0) or <c>±127…0</c> (Q8_0) multiplied by an fp16 scale <c>d</c>. The product of a
/// 7-bit integer and an 11-bit significand needs at most 18 significand bits, so it is exactly
/// representable in float32 whatever the evaluation order. A tolerance here would turn a structural
/// defect into a judgement call.
/// </remarks>
[TestFixture]
public class GgufLoraAdapterReferenceInteropTests
{
    static readonly string[] Stems = ["q4_0-adapter", "q8_0-adapter"];

    [Test]
    public void Load_Q4_0ReferenceFixture_MatchesReferenceNivaraLayout() => AssertLoad("q4_0-adapter");

    [Test]
    public void Load_Q8_0ReferenceFixture_MatchesReferenceNivaraLayout() => AssertLoad("q8_0-adapter");

    [Test]
    public void Save_Q4_0_ReproducesGgufPythonPayload() => AssertSave("q4_0-adapter", GgufLoraWeightDType.Q4_0);

    [Test]
    public void Save_Q8_0_ReproducesGgufPythonPayload() => AssertSave("q8_0-adapter", GgufLoraWeightDType.Q8_0);

    [Test]
    public void FixtureFiles_MatchRecordedSha256()
    {
        Assert.Multiple(() =>
        {
            foreach (var stem in Stems)
            {
                var fixture = GgufReferenceFixtures.Load(stem);

                Assert.That(GgufReferenceFixtures.Sha256(fixture.GgufPath), Is.EqualTo(fixture.GgufSha256),
                    $"{stem}.gguf does not match the manifest; regenerate rather than hand-edit the fixture");

                foreach (var tensor in new[] { fixture.A, fixture.B })
                {
                    Assert.That(Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(tensor.Payload)).ToLowerInvariant(),
                        Is.EqualTo(tensor.PayloadSha256), $"{stem}: manifest payload for {tensor.Name} is self-inconsistent");
                }
            }
        });
    }

    static void AssertLoad(string stem)
    {
        var fixture = GgufReferenceFixtures.Load(stem);

        var artifact = GgufLoraAdapterIO.Load(fixture.GgufPath);

        Assert.Multiple(() =>
        {
            Assert.That(artifact.Manifest.BaseModelId, Is.EqualTo("unknown"),
                "a stock llama.cpp adapter carries no nivara.base_model_id, so import must fall back");
            Assert.That(artifact.Manifest.Rank, Is.EqualTo(fixture.Rank));
            Assert.That(artifact.Manifest.Alpha, Is.EqualTo(fixture.Alpha));
            Assert.That(artifact.Manifest.Targets, Is.EqualTo(new[] { fixture.Target }));

            var slot = artifact.Slots.Single();
            Assert.That(slot.Layer, Is.EqualTo(fixture.Layer));
            Assert.That(slot.Target, Is.EqualTo(fixture.Target));
            Assert.That(slot.InFeatures, Is.EqualTo(fixture.InFeatures));
            Assert.That(slot.OutFeatures, Is.EqualTo(fixture.OutFeatures));
            Assert.That(GgufReferenceFixtures.Bits(slot.A), Is.EqualTo(GgufReferenceFixtures.Bits(fixture.A.NivaraExpected)),
                $"lora_a dequantized values differ from the gguf-py reference ({stem}, {fixture.A.Dtype})");
            Assert.That(GgufReferenceFixtures.Bits(slot.B), Is.EqualTo(GgufReferenceFixtures.Bits(fixture.B.NivaraExpected)),
                $"lora_b dequantized values differ from the gguf-py reference ({stem}, {fixture.B.Dtype})");
        });

        LoraAdapterIO.Validate(artifact);
    }

    static void AssertSave(string stem, GgufLoraWeightDType dtype)
    {
        var fixture = GgufReferenceFixtures.Load(stem);
        var artifact = BuildArtifact(fixture);

        var dir = MakeTempDir();
        try
        {
            var path = Path.Combine(dir, "export.gguf");
            GgufLoraAdapterIO.Save(artifact, path, dtype, architecture: fixture.Architecture);

            var payloads = ReadPayloads(path);

            Assert.Multiple(() =>
            {
                AssertPayload(payloads, fixture.A, fixture.A.Ne);
                AssertPayload(payloads, fixture.B, fixture.B.Ne);
            });
        }
        finally
        {
            TryDelete(dir);
        }
    }

    static void AssertPayload(Dictionary<string, WalkedTensor> payloads, GgufReferenceFixtures.ReferenceTensor expected, int[] ne)
    {
        Assert.That(payloads.TryGetValue(expected.Name, out var actual), Is.True, $"exported file has no tensor {expected.Name}");
        Assert.That(actual!.Type, Is.EqualTo(expected.GgmlType), $"{expected.Name} was not encoded as {expected.Dtype}");
        Assert.That(actual.Ne, Is.EqualTo(ne), $"{expected.Name} has the wrong ggml shape");
        Assert.That(actual.Bytes, Is.EqualTo(expected.Payload),
            $"{expected.Name} payload differs from the gguf-py quantizer for {expected.Dtype}");
    }

    static LoraAdapterArtifact BuildArtifact(GgufReferenceFixtures.ReferenceFixture fixture)
    {
        var manifest = new LoraAdapterBundle
        {
            Format = LoraAdapterIO.FormatName,
            Kind = LoraAdapterIO.Kind,
            Version = LoraAdapterIO.Version,
            BaseModelId = "reference/base",
            Rank = fixture.Rank,
            Alpha = fixture.Alpha,
            Targets = [fixture.Target],
            Slots =
            [
                new LoraAdapterSlot
                {
                    Index = 0,
                    Layer = fixture.Layer,
                    Target = fixture.Target,
                    InFeatures = fixture.InFeatures,
                    OutFeatures = fixture.OutFeatures,
                    A = new LoraAdapterTensorEntry { DType = "float32", Shape = [fixture.InFeatures, fixture.Rank] },
                    B = new LoraAdapterTensorEntry { DType = "float32", Shape = [fixture.Rank, fixture.OutFeatures] },
                }
            ]
        };

        var slots = new List<LoraAdapterSlotData>
        {
            new(0, fixture.Layer, fixture.Target, fixture.InFeatures, fixture.OutFeatures, fixture.A.NivaraInput, fixture.B.NivaraInput),
        };

        // Round-trip through the canonical artifact so block references are real, exactly as a caller would.
        var dir = MakeTempDir();
        try
        {
            var path = Path.Combine(dir, "reference.nva");
            LoraAdapterIO.Save(path, manifest.BaseModelId!, manifest.Rank, manifest.Alpha, manifest.Targets, slots);
            return LoraAdapterIO.Load(path);
        }
        finally
        {
            TryDelete(dir);
        }
    }

    /// <summary>
    /// Minimal GGUF v3 reader: enough to find each tensor's payload in a file this test just wrote.
    /// It deliberately re-derives the layout from the bytes rather than trusting the writer's own
    /// bookkeeping, and it throws on anything it does not recognise instead of guessing.
    /// </summary>
    static Dictionary<string, WalkedTensor> ReadPayloads(string path)
    {
        using var stream = File.OpenRead(path);
        using var reader = new BinaryReader(stream, Encoding.UTF8);

        Assert.That(reader.ReadUInt32(), Is.EqualTo(0x46554747u), "expected GGUF magic");
        Assert.That(reader.ReadUInt32(), Is.EqualTo(3u), "expected GGUF v3");
        var tensorCount = checked((int)reader.ReadUInt64());
        var kvCount = checked((int)reader.ReadUInt64());

        ulong alignment = 32;
        for (int i = 0; i < kvCount; i++)
        {
            var key = ReadString(reader);
            var valueType = reader.ReadUInt32();
            if (key == "general.alignment" && valueType == 4)
                alignment = reader.ReadUInt32();
            else
                Skip(reader, valueType);
        }

        var infos = new List<(string Name, uint Type, int[] Ne, ulong Offset)>(tensorCount);
        for (int i = 0; i < tensorCount; i++)
        {
            var name = ReadString(reader);
            var dims = checked((int)reader.ReadUInt32());
            var ne = new int[dims];
            for (int d = 0; d < dims; d++)
                ne[d] = checked((int)reader.ReadUInt64());
            var type = reader.ReadUInt32();
            infos.Add((name, type, ne, reader.ReadUInt64()));
        }

        var dataStart = AlignUp((ulong)stream.Position, alignment);
        var payloads = new Dictionary<string, WalkedTensor>(StringComparer.Ordinal);
        foreach (var info in infos)
        {
            stream.Position = checked((long)(dataStart + info.Offset));
            payloads[info.Name] = new WalkedTensor(info.Type, info.Ne, reader.ReadBytes(PayloadLength(info.Type, info.Ne)));
        }

        return payloads;
    }

    static int PayloadLength(uint type, int[] ne)
    {
        int elements = ne.Aggregate(1, (left, right) => checked(left * right));
        return type switch
        {
            0 => elements * 4,
            1 or 30 => elements * 2,
            2 => elements / 32 * 18,
            8 => elements / 32 * 34,
            _ => throw new InvalidDataException($"unexpected ggml tensor type {type} in exported file"),
        };
    }

    static void Skip(BinaryReader reader, uint valueType)
    {
        switch (valueType)
        {
            case 0 or 1 or 7:
                reader.BaseStream.Position += 1;
                break;
            case 2 or 3:
                reader.BaseStream.Position += 2;
                break;
            case 4 or 5 or 6:
                reader.BaseStream.Position += 4;
                break;
            case 10 or 11 or 12:
                reader.BaseStream.Position += 8;
                break;
            case 8:
                {
                    var length = checked((long)reader.ReadUInt64());
                    reader.BaseStream.Position += length;
                    break;
                }
            case 9:
                {
                    var elementType = reader.ReadUInt32();
                    var count = checked((long)reader.ReadUInt64());
                    for (long i = 0; i < count; i++)
                        Skip(reader, elementType);
                    break;
                }
            default:
                throw new InvalidDataException($"unexpected GGUF metadata value type {valueType}");
        }
    }

    static string ReadString(BinaryReader reader)
    {
        var length = reader.ReadUInt64();
        if (length > 1_000_000)
            throw new InvalidDataException($"implausible GGUF string length {length}");
        return Encoding.UTF8.GetString(reader.ReadBytes(checked((int)length)));
    }

    static ulong AlignUp(ulong value, ulong alignment) => (value + alignment - 1) / alignment * alignment;

    static string MakeTempDir()
    {
        var dir = Path.Combine(Path.GetTempPath(), "nivara-gguf-ref-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        return dir;
    }

    static void TryDelete(string dir)
    {
        try
        {
            if (Directory.Exists(dir))
                Directory.Delete(dir, recursive: true);
        }
        catch (IOException)
        {
        }
        catch (UnauthorizedAccessException)
        {
        }
    }

    sealed record WalkedTensor(uint Type, int[] Ne, byte[] Bytes);
}
