using Nivara.AI;
using Nivara.IO;
using NUnit.Framework;

namespace Nivara.Tests.AutoDiff;

[TestFixture]
public sealed class LoraAdapterProvenanceTests
{
    [Test]
    public void ComputeContentSha256_KnownArtifact_ReturnsPinnedGoldenVector()
    {
        using var ws = new TempWorkspace();
        var artifact = CreateKnownArtifact(ws.PathOf("known.nva"));

        string hash = LoraAdapterProvenance.ComputeContentSha256(artifact);

        Assert.That(hash, Is.EqualTo("b8d514855e4848b42b4c84cf3425a1a406bf64157b1406595afff49a4494bed8"));
        Assert.That(hash, Does.Match("^[0-9a-f]{64}$"));
    }

    [Test]
    public void ComputeContentSha256_MatchesExporterMetadata_BothOverloadsAndLoadedArtifact()
    {
        using var ws = new TempWorkspace();
        var baseTensors = LoraMergeTestKit.CreateBaseTensors<float>();
        var adapterPath = ws.PathOf("adapter.nva");
        var artifact = LoraMergeTestKit.CreateArtifact(adapterPath, ["q", "v"]);
        var artifactOut = ws.PathOf("merged-artifact.safetensors");
        var pathOut = ws.PathOf("merged-path.safetensors");

        using (var model = LoraMergeTestKit.LoadModel<float, float>(baseTensors))
            LoraMergedModelExporter.SaveMergedSafeTensors(model, artifact, baseTensors, artifactOut,
                expectedBaseModelId: "test/base", expectedTargets: ["q", "v"]);

        using (var model = LoraMergeTestKit.LoadModel<float, float>(baseTensors))
            LoraMergedModelExporter.SaveMergedSafeTensors(model, adapterPath, baseTensors, pathOut,
                expectedBaseModelId: "test/base", expectedTargets: ["q", "v"]);

        string expected = LoraAdapterProvenance.ComputeContentSha256(artifact);
        string expectedLoaded = LoraAdapterProvenance.ComputeContentSha256(LoraAdapterIO.Load(adapterPath));

        Assert.That(expectedLoaded, Is.EqualTo(expected));
        Assert.That(SafeTensorsReader.ReadMetadata(artifactOut)["nivara.adapter.content_sha256"], Is.EqualTo(expected));
        Assert.That(SafeTensorsReader.ReadMetadata(pathOut)["nivara.adapter.content_sha256"], Is.EqualTo(expected));
    }

    [Test]
    public void TryVerifyMerged_RealMergedExport_ReturnsTrue()
    {
        using var ws = new TempWorkspace();
        var baseTensors = LoraMergeTestKit.CreateBaseTensors<float>();
        var adapterPath = ws.PathOf("adapter.nva");
        var artifact = LoraMergeTestKit.CreateArtifact(adapterPath, ["q", "v"]);
        var outputPath = ws.PathOf("merged.safetensors");

        using (var model = LoraMergeTestKit.LoadModel<float, float>(baseTensors))
            LoraMergedModelExporter.SaveMergedSafeTensors(model, adapterPath, baseTensors, outputPath,
                expectedBaseModelId: "test/base", expectedTargets: ["q", "v"]);

        var metadata = SafeTensorsReader.ReadMetadata(outputPath);

        bool verified = LoraAdapterProvenance.TryVerifyMerged(metadata, artifact, out var failureReason);

        Assert.That(verified, Is.True);
        Assert.That(failureReason, Is.Null);
    }

    [Test]
    public void TryVerifyMerged_MissingKey_ReturnsFalse()
    {
        using var ws = new TempWorkspace();
        var artifact = CreateKnownArtifact(ws.PathOf("known.nva"));
        var metadata = CreateValidMetadata(artifact);
        metadata.Remove("nivara.adapter.content_sha256");

        bool verified = LoraAdapterProvenance.TryVerifyMerged(metadata, artifact, out var failureReason);

        Assert.That(verified, Is.False);
        Assert.That(failureReason, Does.Contain("nivara.adapter.content_sha256"));
    }

    [Test]
    public void TryVerifyMerged_MissingRequiredMetadataKeys_ReturnsFalse()
    {
        string[] requiredKeys =
        [
            "nivara.provenance.kind",
            "nivara.provenance.version",
            "nivara.base_model_id",
            "nivara.adapter.format",
            "nivara.adapter.kind",
            "nivara.adapter.version",
            "nivara.adapter.rank",
            "nivara.adapter.alpha",
            "nivara.adapter.targets",
            "nivara.adapter.content_sha256",
        ];

        using var ws = new TempWorkspace();
        var artifact = CreateKnownArtifact(ws.PathOf("known.nva"));

        foreach (string key in requiredKeys)
        {
            var metadata = CreateValidMetadata(artifact);
            metadata.Remove(key);

            bool verified = LoraAdapterProvenance.TryVerifyMerged(metadata, artifact, out var failureReason);

            Assert.That(verified, Is.False, key);
            Assert.That(failureReason, Does.Contain(key), key);
        }
    }

    [Test]
    public void ComputeContentSha256_KnownArtifactDifferentShape_ReturnsPinnedGoldenVector()
    {
        using var ws = new TempWorkspace();
        var path = ws.PathOf("other.nva");
        LoraAdapterIO.Save(path, "test/other", rank: 1, alpha: 3f, targets: ["q", "k", "v"],
        [
            new LoraAdapterSlotData(0, 0, "q", 2, 3, [0.5f, -0.25f], [0.125f, -0.5f, 0.75f]),
            new LoraAdapterSlotData(1, 0, "k", 2, 3, [1.0f, 2.0f], [3.0f, 4.0f, 5.0f]),
            new LoraAdapterSlotData(2, 0, "v", 2, 3, [-1.5f, 0.25f], [0.0f, 1.0f, -2.0f]),
        ]);
        var artifact = LoraAdapterIO.Load(path);

        string hash = LoraAdapterProvenance.ComputeContentSha256(artifact);

        Assert.That(hash, Is.EqualTo("d5077dbd51b78e3e484c27ce17948904f7797c764772039710d2eea864e51c6a"));
        Assert.That(hash, Does.Match("^[0-9a-f]{64}$"));
    }

    [Test]
    public void TryVerifyMerged_WrongHash_ReturnsFalse()
    {
        using var ws = new TempWorkspace();
        var artifact = CreateKnownArtifact(ws.PathOf("known.nva"));
        var metadata = CreateValidMetadata(artifact);
        metadata["nivara.adapter.content_sha256"] = new string('0', 64);

        bool verified = LoraAdapterProvenance.TryVerifyMerged(metadata, artifact, out var failureReason);

        Assert.That(verified, Is.False);
        Assert.That(failureReason, Does.Contain("hash mismatch").IgnoreCase);
    }

    [Test]
    public void TryVerifyMerged_MalformedHash_ReturnsFalse()
    {
        using var ws = new TempWorkspace();
        var artifact = CreateKnownArtifact(ws.PathOf("known.nva"));
        var metadata = CreateValidMetadata(artifact);
        metadata["nivara.adapter.content_sha256"] = "NOT-A-HASH";

        bool verified = LoraAdapterProvenance.TryVerifyMerged(metadata, artifact, out var failureReason);

        Assert.That(verified, Is.False);
        Assert.That(failureReason, Does.Contain("malformed").IgnoreCase);
    }

    [Test]
    public void TryVerifyMerged_WrongKind_ReturnsFalse()
    {
        using var ws = new TempWorkspace();
        var artifact = CreateKnownArtifact(ws.PathOf("known.nva"));
        var metadata = CreateValidMetadata(artifact);
        metadata["nivara.provenance.kind"] = "checkpoint";

        bool verified = LoraAdapterProvenance.TryVerifyMerged(metadata, artifact, out var failureReason);

        Assert.That(verified, Is.False);
        Assert.That(failureReason, Does.Contain("kind mismatch").IgnoreCase);
    }

    [Test]
    public void TryVerifyMerged_WrongVersion_ReturnsFalse()
    {
        using var ws = new TempWorkspace();
        var artifact = CreateKnownArtifact(ws.PathOf("known.nva"));
        var metadata = CreateValidMetadata(artifact);
        metadata["nivara.provenance.version"] = "2";

        bool verified = LoraAdapterProvenance.TryVerifyMerged(metadata, artifact, out var failureReason);

        Assert.That(verified, Is.False);
        Assert.That(failureReason, Does.Contain("version mismatch").IgnoreCase);
    }

    [Test]
    public void TryVerifyMerged_WrongBaseModelId_ReturnsFalse()
    {
        using var ws = new TempWorkspace();
        var artifact = CreateKnownArtifact(ws.PathOf("known.nva"));
        var metadata = CreateValidMetadata(artifact);
        metadata["nivara.base_model_id"] = "other/base";

        bool verified = LoraAdapterProvenance.TryVerifyMerged(metadata, artifact, out var failureReason);

        Assert.That(verified, Is.False);
        Assert.That(failureReason, Does.Contain("base model id mismatch").IgnoreCase);
    }

    [Test]
    public void TryVerifyMerged_NullArguments_ThrowArgumentNullException()
    {
        using var ws = new TempWorkspace();
        var artifact = CreateKnownArtifact(ws.PathOf("known.nva"));
        var metadata = CreateValidMetadata(artifact);

        Assert.Throws<ArgumentNullException>(() => LoraAdapterProvenance.TryVerifyMerged(null!, artifact, out _));
        Assert.Throws<ArgumentNullException>(() => LoraAdapterProvenance.TryVerifyMerged(metadata, null!, out _));
    }

    static LoraAdapterArtifact CreateKnownArtifact(string path)
    {
        LoraAdapterIO.Save(path, "test/base", rank: 2, alpha: 5f, targets: ["q", "v"],
        [
            new LoraAdapterSlotData(0, 0, "q", 4, 4,
                [0.01f, 0.02f, 0.03f, 0.04f, 0.05f, 0.06f, 0.07f, 0.08f],
                [0.02f, 0.04f, 0.06f, 0.08f, 0.10f, 0.12f, 0.14f, 0.16f]),
            new LoraAdapterSlotData(1, 0, "v", 4, 4,
                [0.01f, 0.02f, 0.03f, 0.04f, 0.05f, 0.06f, 0.07f, 0.08f],
                [0.02f, 0.04f, 0.06f, 0.08f, 0.10f, 0.12f, 0.14f, 0.16f]),
        ]);
        return LoraAdapterIO.Load(path);
    }

    static Dictionary<string, string> CreateValidMetadata(LoraAdapterArtifact artifact)
    {
        var manifest = artifact.Manifest;
        var targets = LoraAdapterIO.NormalizeTargets(manifest.Targets ?? []);
        return new Dictionary<string, string>(StringComparer.Ordinal)
        {
            ["nivara.provenance.kind"] = "lora_merged",
            ["nivara.provenance.version"] = "1",
            ["nivara.base_model_id"] = manifest.BaseModelId!,
            ["nivara.adapter.format"] = manifest.Format!,
            ["nivara.adapter.kind"] = manifest.Kind!,
            ["nivara.adapter.version"] = manifest.Version.ToString(System.Globalization.CultureInfo.InvariantCulture),
            ["nivara.adapter.rank"] = manifest.Rank.ToString(System.Globalization.CultureInfo.InvariantCulture),
            ["nivara.adapter.alpha"] = manifest.Alpha.ToString("R", System.Globalization.CultureInfo.InvariantCulture),
            ["nivara.adapter.targets"] = System.Text.Json.JsonSerializer.Serialize(targets),
            ["nivara.adapter.content_sha256"] = LoraAdapterProvenance.ComputeContentSha256(artifact),
        };
    }

    sealed class TempWorkspace : IDisposable
    {
        public TempWorkspace()
        {
            Root = Path.Combine(Path.GetTempPath(), "nivara-lora-provenance-tests", Guid.NewGuid().ToString("N"));
            Directory.CreateDirectory(Root);
        }

        public string Root { get; }

        public string PathOf(string name) => Path.Combine(Root, name);

        public void Dispose()
        {
            try { if (Directory.Exists(Root)) Directory.Delete(Root, recursive: true); } catch { }
        }
    }
}
