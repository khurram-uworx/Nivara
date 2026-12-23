using Nivara.AI;
using Nivara.IO;
using NUnit.Framework;
using System.Buffers.Binary;
using System.Text;
using System.Text.Json;

namespace Nivara.Tests.AutoDiff;

[TestFixture]
public class LoraAdapterIOAutoLoadTests
{
    [Test]
    public void LoadAuto_CanonicalArtifactFile_LoadsArtifact()
    {
        var dir = MakeTempDir();
        try
        {
            var path = Path.Combine(dir, "adapter.nva");
            SaveMinimalCanonicalArtifact(path);

            var artifact = LoraAdapterIO.LoadAuto(path);

            Assert.That(artifact.Manifest.BaseModelId, Is.EqualTo("base/model"));
            Assert.That(artifact.Manifest.Rank, Is.EqualTo(2));
            Assert.That(artifact.Manifest.Alpha, Is.EqualTo(4f));
            Assert.That(artifact.Slots.Count, Is.EqualTo(1));
        }
        finally { TryDelete(dir); }
    }

    [Test]
    public void LoadAuto_PeftDirectory_LoadsArtifact()
    {
        var dir = MakeTempDir();
        try
        {
            WritePeftAdapter(dir);

            var artifact = LoraAdapterIO.LoadAuto(dir);

            Assert.That(artifact.Manifest.BaseModelId, Is.EqualTo("Qwen/Qwen2.5-0.5B-Instruct"));
            Assert.That(artifact.Manifest.Rank, Is.EqualTo(2));
            Assert.That(artifact.Manifest.Alpha, Is.EqualTo(4f));
            Assert.That(artifact.Manifest.Targets, Is.EqualTo(new[] { "q" }));
            Assert.That(artifact.Slots.Single().A, Is.EqualTo(new float[] { 1, 5, 2, 6, 3, 7, 4, 8 }));
        }
        finally { TryDelete(dir); }
    }

    [Test]
    public void LoadAuto_PeftConfigFile_LoadsArtifact()
    {
        var dir = MakeTempDir();
        try
        {
            WritePeftAdapter(dir);
            var configPath = Path.Combine(dir, "adapter_config.json");

            var artifact = LoraAdapterIO.LoadAuto(configPath);

            Assert.That(artifact.Manifest.Rank, Is.EqualTo(2));
            Assert.That(artifact.Slots.Count, Is.EqualTo(1));
        }
        finally { TryDelete(dir); }
    }

    [Test]
    public void LoadAuto_MissingPath_ThrowsActionableFileNotFound()
    {
        var missing = Path.Combine(Path.GetTempPath(), "nivara-missing-adapter-" + Guid.NewGuid().ToString("N"));

        var ex = Assert.Throws<FileNotFoundException>(() => LoraAdapterIO.LoadAuto(missing));

        Assert.That(ex!.Message, Does.Contain("canonical Nivara adapter artifact"));
        Assert.That(ex.Message, Does.Contain("adapter_config.json"));
        Assert.That(ex.Message, Does.Contain("adapter_model.safetensors"));
    }

    [Test]
    public void LoadAuto_UnknownFile_ThrowsUnsupportedFormatMessage()
    {
        var dir = MakeTempDir();
        try
        {
            var path = Path.Combine(dir, "notes.txt");
            File.WriteAllText(path, "this is not an adapter");

            var ex = Assert.Throws<InvalidOperationException>(() => LoraAdapterIO.LoadAuto(path));

            Assert.That(ex!.Message, Does.Contain("Unsupported LoRA adapter format"));
            Assert.That(ex.Message, Does.Contain("canonical Nivara adapter artifact"));
            Assert.That(ex.Message, Does.Contain("adapter_config.json"));
            Assert.That(ex.Message, Does.Contain(".gguf"));
            Assert.That(ex.Message, Does.Not.Contain("manifest JSON").IgnoreCase);
        }
        finally { TryDelete(dir); }
    }

    [Test]
    public void LoadAuto_RawSafeTensorsWeightsFile_ThrowsActionableUnsupportedFormatMessage()
    {
        var dir = MakeTempDir();
        try
        {
            var path = Path.Combine(dir, "adapter_model.safetensors");
            SafeTensorsWriter.Write(path, new Dictionary<string, (float[] Data, int[] Shape)>
            {
                ["some.tensor"] = (new float[] { 1, 2, 3, 4 }, new[] { 2, 2 }),
            });

            var ex = Assert.Throws<InvalidOperationException>(() => LoraAdapterIO.LoadAuto(path));

            Assert.That(ex!.Message, Does.Contain("Unsupported LoRA adapter format"));
            Assert.That(ex.Message, Does.Contain("not a raw weights file"));
            Assert.That(ex.Message, Does.Contain("PEFT adapter directory"));
        }
        finally { TryDelete(dir); }
    }

    [Test]
    public void LoadAuto_RawBinWeightsFile_ThrowsActionableUnsupportedFormatMessage()
    {
        var dir = MakeTempDir();
        try
        {
            var path = Path.Combine(dir, "adapter_model.bin");
            File.WriteAllBytes(path, [0x00, 0x01, 0x02, 0x03]);

            var ex = Assert.Throws<InvalidOperationException>(() => LoraAdapterIO.LoadAuto(path));

            Assert.That(ex!.Message, Does.Contain("Unsupported LoRA adapter format"));
            Assert.That(ex.Message, Does.Contain("not a raw weights file"));
        }
        finally { TryDelete(dir); }
    }

    [Test]
    public void LoadAuto_CanonicalArtifactWithNonNvaExtension_LoadsArtifact()
    {
        var dir = MakeTempDir();
        try
        {
            var path = Path.Combine(dir, "adapter.bin");
            SaveMinimalCanonicalArtifact(path);

            var artifact = LoraAdapterIO.LoadAuto(path);

            Assert.That(artifact.Manifest.BaseModelId, Is.EqualTo("base/model"));
            Assert.That(artifact.Manifest.Kind, Is.EqualTo(LoraAdapterIO.Kind));
            Assert.That(artifact.Slots.Count, Is.EqualTo(1));
        }
        finally { TryDelete(dir); }
    }

    [Test]
    public void LoadAuto_QuantizedGgufFile_LoadsAdapter()
    {
        var fixture = GgufReferenceFixtures.Load("q4_0-adapter");

        var artifact = LoraAdapterIO.LoadAuto(fixture.GgufPath);

        Assert.Multiple(() =>
        {
            Assert.That(artifact.Manifest.BaseModelId, Is.EqualTo("unknown"));
            Assert.That(artifact.Manifest.Rank, Is.EqualTo(fixture.Rank));
            Assert.That(artifact.Manifest.Alpha, Is.EqualTo(fixture.Alpha));
            Assert.That(GgufReferenceFixtures.Bits(artifact.Slots.Single().A),
                Is.EqualTo(GgufReferenceFixtures.Bits(fixture.A.NivaraExpected)));
            Assert.That(GgufReferenceFixtures.Bits(artifact.Slots.Single().B),
                Is.EqualTo(GgufReferenceFixtures.Bits(fixture.B.NivaraExpected)));
        });
    }

    [Test]
    public void LoadAuto_GgufMagicWithNonGgufExtension_RoutesToGgufLoader()
    {
        var fixture = GgufReferenceFixtures.Load("q8_0-adapter");
        var dir = MakeTempDir();
        try
        {
            var path = Path.Combine(dir, "adapter_model.bin");
            File.Copy(fixture.GgufPath, path);

            var artifact = LoraAdapterIO.LoadAuto(path);

            Assert.Multiple(() =>
            {
                Assert.That(artifact.Manifest.BaseModelId, Is.EqualTo("unknown"));
                Assert.That(GgufReferenceFixtures.Bits(artifact.Slots.Single().B),
                    Is.EqualTo(GgufReferenceFixtures.Bits(fixture.B.NivaraExpected)));
            });
        }
        finally { TryDelete(dir); }
    }

    [Test]
    public void Validate_TargetDeclaredButMissingSlot_Throws()
    {
        var artifact = new LoraAdapterArtifact(
            new LoraAdapterBundle
            {
                Format = LoraAdapterIO.FormatName,
                Kind = LoraAdapterIO.Kind,
                Version = LoraAdapterIO.Version,
                BaseModelId = "base/model",
                Rank = 2,
                Alpha = 4f,
                Targets = ["q", "v"],
                Slots =
                [
                    new LoraAdapterSlot
                    {
                        Index = 0,
                        Layer = 0,
                        Target = "q",
                        InFeatures = 4,
                        OutFeatures = 3,
                        A = new LoraAdapterTensorEntry { DType = "float32", Shape = [4, 2], Block = new LoraAdapterBlockRef { Offset = 0, Length = 32, Encoding = "raw", Compression = "none", Checksum = "00000000" } },
                        B = new LoraAdapterTensorEntry { DType = "float32", Shape = [2, 3], Block = new LoraAdapterBlockRef { Offset = 32, Length = 24, Encoding = "raw", Compression = "none", Checksum = "00000000" } }
                    }
                ]
            },
            [new LoraAdapterSlotData(0, 0, "q", 4, 3, [1, 5, 2, 6, 3, 7, 4, 8], [1, 3, 5, 2, 4, 6])]);

        var ex = Assert.Throws<InvalidOperationException>(() => LoraAdapterIO.Validate(artifact));

        Assert.That(ex!.Message, Does.Contain("Missing slot").IgnoreCase);
        Assert.That(ex.Message, Does.Contain("layer 0"));
        Assert.That(ex.Message, Does.Contain("v"));
    }

    [Test]
    public void Save_TargetDeclaredButMissingSlot_Throws()
    {
        var dir = MakeTempDir();
        try
        {
            var path = Path.Combine(dir, "adapter.nva");
            var ex = Assert.Throws<InvalidOperationException>(() => LoraAdapterIO.Save(
                path,
                baseModelId: "base/model",
                rank: 2,
                alpha: 4f,
                targets: ["q", "v"],
                slots:
                [
                    new LoraAdapterSlotData(0, 0, "q", 4, 3, [1, 5, 2, 6, 3, 7, 4, 8], [1, 3, 5, 2, 4, 6])
                ]));

            Assert.That(ex!.Message, Does.Contain("Missing slot").IgnoreCase);
            Assert.That(ex.Message, Does.Contain("layer 0"));
            Assert.That(ex.Message, Does.Contain("v"));
            Assert.That(File.Exists(path), Is.False);
        }
        finally { TryDelete(dir); }
    }

    [Test]
    public void Save_DuplicateTargets_ThrowsArgumentException()
    {
        var dir = MakeTempDir();
        try
        {
            var path = Path.Combine(dir, "adapter.nva");
            var ex = Assert.Throws<ArgumentException>(() => LoraAdapterIO.Save(
                path,
                baseModelId: "base/model",
                rank: 2,
                alpha: 4f,
                targets: ["v", "q", "v"],
                slots:
                [
                    new LoraAdapterSlotData(0, 0, "q", 4, 3, [1, 5, 2, 6, 3, 7, 4, 8], [1, 3, 5, 2, 4, 6]),
                    new LoraAdapterSlotData(1, 0, "v", 4, 3, [1, 5, 2, 6, 3, 7, 4, 8], [1, 3, 5, 2, 4, 6])
                ]));

            Assert.That(ex!.Message, Does.Contain("Duplicate").IgnoreCase);
            Assert.That(ex.Message, Does.Contain("v"));
            Assert.That(File.Exists(path), Is.False);
        }
        finally { TryDelete(dir); }
    }

    [Test]
    public void Save_OutOfOrderDistinctTargets_Throws()
    {
        var dir = MakeTempDir();
        try
        {
            var path = Path.Combine(dir, "adapter.nva");
            var ex = Assert.Throws<ArgumentException>(() => LoraAdapterIO.Save(
                path,
                baseModelId: "base/model",
                rank: 2,
                alpha: 4f,
                targets: ["v", "q"],
                slots:
                [
                    new LoraAdapterSlotData(0, 0, "q", 4, 3, [1, 5, 2, 6, 3, 7, 4, 8], [1, 3, 5, 2, 4, 6]),
                    new LoraAdapterSlotData(1, 0, "v", 4, 3, [1, 5, 2, 6, 3, 7, 4, 8], [1, 3, 5, 2, 4, 6])
                ]));

            Assert.That(ex!.Message, Does.Contain("canonical order").IgnoreCase);
            Assert.That(ex.Message, Does.Contain("q, v"));
            Assert.That(File.Exists(path), Is.False);
        }
        finally { TryDelete(dir); }
    }

    [Test]
    public void Validate_DuplicateTargets_Throws()
    {
        var artifact = new LoraAdapterArtifact(
            new LoraAdapterBundle
            {
                Format = LoraAdapterIO.FormatName,
                Kind = LoraAdapterIO.Kind,
                Version = LoraAdapterIO.Version,
                BaseModelId = "base/model",
                Rank = 2,
                Alpha = 4f,
                Targets = ["q", "v", "q"],
                Slots =
                [
                    new LoraAdapterSlot
                    {
                        Index = 0,
                        Layer = 0,
                        Target = "q",
                        InFeatures = 4,
                        OutFeatures = 3,
                        A = new LoraAdapterTensorEntry { DType = "float32", Shape = [4, 2], Block = new LoraAdapterBlockRef { Offset = 0, Length = 32, Encoding = "raw", Compression = "none", Checksum = "00000000" } },
                        B = new LoraAdapterTensorEntry { DType = "float32", Shape = [2, 3], Block = new LoraAdapterBlockRef { Offset = 32, Length = 24, Encoding = "raw", Compression = "none", Checksum = "00000000" } }
                    },
                    new LoraAdapterSlot
                    {
                        Index = 1,
                        Layer = 0,
                        Target = "v",
                        InFeatures = 4,
                        OutFeatures = 3,
                        A = new LoraAdapterTensorEntry { DType = "float32", Shape = [4, 2], Block = new LoraAdapterBlockRef { Offset = 56, Length = 32, Encoding = "raw", Compression = "none", Checksum = "00000000" } },
                        B = new LoraAdapterTensorEntry { DType = "float32", Shape = [2, 3], Block = new LoraAdapterBlockRef { Offset = 88, Length = 24, Encoding = "raw", Compression = "none", Checksum = "00000000" } }
                    }
                ]
            },
            [
                new LoraAdapterSlotData(0, 0, "q", 4, 3, [1, 5, 2, 6, 3, 7, 4, 8], [1, 3, 5, 2, 4, 6]),
                new LoraAdapterSlotData(1, 0, "v", 4, 3, [1, 5, 2, 6, 3, 7, 4, 8], [1, 3, 5, 2, 4, 6])
            ]);

        var ex = Assert.Throws<InvalidOperationException>(() => LoraAdapterIO.Validate(artifact));
        Assert.That(ex!.Message, Does.Contain("Duplicate").IgnoreCase);
        Assert.That(ex.Message, Does.Contain("q"));
    }

    [Test]
    public void Validate_OutOfCanonicalOrderTargets_Throws()
    {
        var artifact = new LoraAdapterArtifact(
            new LoraAdapterBundle
            {
                Format = LoraAdapterIO.FormatName,
                Kind = LoraAdapterIO.Kind,
                Version = LoraAdapterIO.Version,
                BaseModelId = "base/model",
                Rank = 2,
                Alpha = 4f,
                Targets = ["v", "q"],
                Slots =
                [
                    new LoraAdapterSlot
                    {
                        Index = 0,
                        Layer = 0,
                        Target = "q",
                        InFeatures = 4,
                        OutFeatures = 3,
                        A = new LoraAdapterTensorEntry { DType = "float32", Shape = [4, 2], Block = new LoraAdapterBlockRef { Offset = 0, Length = 32, Encoding = "raw", Compression = "none", Checksum = "00000000" } },
                        B = new LoraAdapterTensorEntry { DType = "float32", Shape = [2, 3], Block = new LoraAdapterBlockRef { Offset = 32, Length = 24, Encoding = "raw", Compression = "none", Checksum = "00000000" } }
                    },
                    new LoraAdapterSlot
                    {
                        Index = 1,
                        Layer = 0,
                        Target = "v",
                        InFeatures = 4,
                        OutFeatures = 3,
                        A = new LoraAdapterTensorEntry { DType = "float32", Shape = [4, 2], Block = new LoraAdapterBlockRef { Offset = 56, Length = 32, Encoding = "raw", Compression = "none", Checksum = "00000000" } },
                        B = new LoraAdapterTensorEntry { DType = "float32", Shape = [2, 3], Block = new LoraAdapterBlockRef { Offset = 88, Length = 24, Encoding = "raw", Compression = "none", Checksum = "00000000" } }
                    }
                ]
            },
            [
                new LoraAdapterSlotData(0, 0, "q", 4, 3, [1, 5, 2, 6, 3, 7, 4, 8], [1, 3, 5, 2, 4, 6]),
                new LoraAdapterSlotData(1, 0, "v", 4, 3, [1, 5, 2, 6, 3, 7, 4, 8], [1, 3, 5, 2, 4, 6])
            ]);

        var ex = Assert.Throws<InvalidOperationException>(() => LoraAdapterIO.Validate(artifact));
        Assert.That(ex!.Message, Does.Contain("canonical order").IgnoreCase);
        Assert.That(ex.Message, Does.Contain("q, v"));
    }

    [Test]
    public void Load_HandCraftedDuplicateTargets_Throws()
    {
        var dir = MakeTempDir();
        try
        {
            var path = Path.Combine(dir, "dupe.nva");
            SaveMinimalCanonicalArtifact(path);
            WriteManifestTargets(path, ["q", "q"]);

            var ex = Assert.Throws<InvalidOperationException>(() => LoraAdapterIO.Load(path));
            Assert.That(ex!.Message, Does.Contain("Duplicate").IgnoreCase);
            Assert.That(ex.Message, Does.Contain("q"));
        }
        finally { TryDelete(dir); }
    }

    [Test]
    public void Load_HandCraftedOutOfOrderTargets_Throws()
    {
        var dir = MakeTempDir();
        try
        {
            var source = Path.Combine(dir, "source.nva");
            LoraAdapterIO.Save(
                source,
                baseModelId: "base/model",
                rank: 2,
                alpha: 4f,
                targets: ["q", "v"],
                slots:
                [
                    new LoraAdapterSlotData(0, 0, "q", 4, 3, [1, 5, 2, 6, 3, 7, 4, 8], [1, 3, 5, 2, 4, 6]),
                    new LoraAdapterSlotData(1, 0, "v", 4, 3, [1, 5, 2, 6, 3, 7, 4, 8], [1, 3, 5, 2, 4, 6])
                ]);

            var path = Path.Combine(dir, "out-of-order.nva");
            File.Copy(source, path);
            WriteManifestTargets(path, ["v", "q"]);

            var ex = Assert.Throws<InvalidOperationException>(() => LoraAdapterIO.Load(path));
            Assert.That(ex!.Message, Does.Contain("canonical order").IgnoreCase);
        }
        finally { TryDelete(dir); }
    }

    static void WriteManifestTargets(string path, string[] targets)
    {
        var bytes = File.ReadAllBytes(path);
        var manifestLength = (int)BinaryPrimitives.ReadUInt64LittleEndian(bytes.AsSpan(0, 8));
        var manifestJson = Encoding.UTF8.GetString(bytes, 8, manifestLength);
        using var doc = JsonDocument.Parse(manifestJson);
        using var ms = new MemoryStream();
        using (var writer = new Utf8JsonWriter(ms))
        {
            writer.WriteStartObject();
            foreach (var prop in doc.RootElement.EnumerateObject())
            {
                if (prop.NameEquals("targets"))
                {
                    writer.WritePropertyName("targets");
                    writer.WriteStartArray();
                    foreach (var target in targets)
                        writer.WriteStringValue(target);
                    writer.WriteEndArray();
                }
                else
                {
                    prop.WriteTo(writer);
                }
            }
            writer.WriteEndObject();
        }

        var newManifest = ms.ToArray();
        using var output = new MemoryStream();
        output.Write(bytes, 0, 8);
        output.Write(newManifest, 0, newManifest.Length);
        output.Write(bytes, 8 + manifestLength, bytes.Length - 8 - manifestLength);
        var result = output.ToArray();
        BinaryPrimitives.WriteUInt64LittleEndian(result.AsSpan(0, 8), (ulong)newManifest.Length);
        File.WriteAllBytes(path, result);
    }

    static void SaveMinimalCanonicalArtifact(string path)
    {
        LoraAdapterIO.Save(
            path,
            "base/model",
            rank: 2,
            alpha: 4f,
            targets: new[] { "q" },
            slots: new[]
            {
                new LoraAdapterSlotData(0, 0, "q", 4, 3,
                    new float[] { 1, 5, 2, 6, 3, 7, 4, 8 },
                    new float[] { 1, 3, 5, 2, 4, 6 })
            });
    }

    static void WritePeftAdapter(string dir)
    {
        Directory.CreateDirectory(dir);
        File.WriteAllText(Path.Combine(dir, "adapter_config.json"),
            JsonSerializer.Serialize(new
            {
                peft_type = "LORA",
                r = 2,
                lora_alpha = 4,
                bias = "none",
                base_model_name_or_path = "Qwen/Qwen2.5-0.5B-Instruct",
                target_modules = new[] { "q_proj" }
            }));

        SafeTensorsWriter.Write(Path.Combine(dir, "adapter_model.safetensors"), new Dictionary<string, (float[] Data, int[] Shape)>
        {
            ["base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"] = (new float[] { 1, 2, 3, 4, 5, 6, 7, 8 }, new[] { 2, 4 }),
            ["base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight"] = (new float[] { 1, 2, 3, 4, 5, 6 }, new[] { 3, 2 }),
        });
    }

    static string MakeTempDir()
    {
        var dir = Path.Combine(Path.GetTempPath(), "nivara-lora-auto-tests", Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        return dir;
    }

    static void TryDelete(string dir)
    {
        try { if (Directory.Exists(dir)) Directory.Delete(dir, recursive: true); } catch { }
    }
}
