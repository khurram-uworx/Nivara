using Nivara.AI;
using Nivara.Silk;
using NUnit.Framework;

namespace Nivara.Tests.Silk;

[TestFixture]
public sealed class SilkLoraAdapterLoaderTests
{
    static LoraAdapterArtifact MakeArtifact(int rank = 2, float alpha = 4f, string targets = "q,v", int hidden = 8, int qDim = 8, int kvDim = 8, int intermediate = 16, int layers = 1)
    {
        var targetFlags = SilkLoraAdapterLoader.ParseTargets(targets);
        var slots = SilkLoraAdapterLoader.BuildExpectedSlots(targetFlags, layers, hidden, qDim, kvDim, intermediate);
        var manifestSlots = new List<LoraAdapterSlot>(slots.Count);
        var data = new List<LoraAdapterSlotData>(slots.Count);
        for (int i = 0; i < slots.Count; i++)
        {
            var s = slots[i];
            var a = new float[s.InFeatures * rank];
            var b = new float[rank * s.OutFeatures];
            for (int j = 0; j < a.Length; j++) a[j] = 0.01f * (j + 1);
            for (int j = 0; j < b.Length; j++) b[j] = 0.02f * (j + 1);
            var target = s.Target.ToString().ToLowerInvariant();
            manifestSlots.Add(new LoraAdapterSlot
            {
                Index = i,
                Layer = s.Layer,
                Target = target,
                InFeatures = s.InFeatures,
                OutFeatures = s.OutFeatures,
                A = new LoraAdapterTensorEntry { DType = "float32", Shape = [s.InFeatures, rank], Block = new LoraAdapterBlockRef { Offset = 0, Length = (ulong)(a.Length * sizeof(float)), Encoding = "float32", Compression = "none", Checksum = "deadbeef" } },
                B = new LoraAdapterTensorEntry { DType = "float32", Shape = [rank, s.OutFeatures], Block = new LoraAdapterBlockRef { Offset = 0, Length = (ulong)(b.Length * sizeof(float)), Encoding = "float32", Compression = "none", Checksum = "deadbeef" } },
            });
            data.Add(new LoraAdapterSlotData(i, s.Layer, target, s.InFeatures, s.OutFeatures, a, b));
        }

        return new LoraAdapterArtifact(new LoraAdapterBundle
        {
            Format = "nivara",
            Kind = "lora_adapter",
            Version = 1,
            BaseModelId = "test",
            Template = "qwen",
            Rank = rank,
            Alpha = alpha,
            Targets = targets.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries).Select(t => t.Trim().ToLowerInvariant()).ToArray(),
            TrainableParams = data.Sum(d => d.A.Length + d.B.Length),
            Slots = manifestSlots,
        }, data);
    }

    [Test]
    public void ValidateAndParse_ValidBundle_ReturnsAdapters()
    {
        var artifact = MakeArtifact();
        var slots = SilkLoraAdapterLoader.BuildExpectedSlots(SilkLlamaLoRATarget.Q | SilkLlamaLoRATarget.V, 1, 8, 8, 8, 16);
        var parsed = SilkLoraAdapterLoader.ValidateAndParse(artifact, slots);

        Assert.That(parsed, Has.Length.EqualTo(2));
        Assert.That(parsed[0].A, Has.Length.EqualTo(8 * 2));
        Assert.That(parsed[0].B, Has.Length.EqualTo(2 * 8));
    }

    [Test]
    public void ValidateAndParse_PartialFfnTarget_ReturnsAdapters()
    {
        var artifact = MakeArtifact(targets: "gate", hidden: 8, qDim: 8, kvDim: 8, intermediate: 16, layers: 1);
        var slots = SilkLoraAdapterLoader.BuildExpectedSlots(SilkLlamaLoRATarget.Gate, 1, 8, 8, 8, 16);
        var parsed = SilkLoraAdapterLoader.ValidateAndParse(artifact, slots);

        Assert.That(parsed, Has.Length.EqualTo(1));
        Assert.That(parsed[0].A, Has.Length.EqualTo(8 * 2));
        Assert.That(parsed[0].B, Has.Length.EqualTo(2 * 16));
    }

    [Test]
    public void ValidateAndParse_RankMismatch_Throws()
    {
        var artifact = MakeArtifact(rank: 2);
        artifact.Manifest.Rank = 4; // mismatch: data/shape expect rank 2
        var wrongSlots = SilkLoraAdapterLoader.BuildExpectedSlots(SilkLlamaLoRATarget.Q | SilkLlamaLoRATarget.V, 1, 8, 8, 8, 16);

        var ex = Assert.Throws<InvalidOperationException>(() => SilkLoraAdapterLoader.ValidateAndParse(artifact, wrongSlots));
        Assert.That(ex!.Message, Does.Contain("shape mismatch").IgnoreCase.Or.Contain("data length mismatch").IgnoreCase.Or.Contain("rank").IgnoreCase);
    }

    [Test]
    public void ValidateAndParse_CountMismatch_Throws()
    {
        var artifact = MakeArtifact();
        var truncated = artifact with { Slots = artifact.Slots.Take(1).ToList() };

        var slots = SilkLoraAdapterLoader.BuildExpectedSlots(SilkLlamaLoRATarget.Q | SilkLlamaLoRATarget.V, 1, 8, 8, 8, 16);
        var ex = Assert.Throws<InvalidOperationException>(() => SilkLoraAdapterLoader.ValidateAndParse(truncated, slots));
        Assert.That(ex!.Message, Does.Contain("count mismatch").IgnoreCase);
    }

    [Test]
    public void ValidateAndParse_ShapeMismatch_Throws()
    {
        var artifact = MakeArtifact();
        var slots = artifact.Slots.ToList();
        slots[0] = slots[0] with { InFeatures = 999 };
        artifact = artifact with { Slots = slots };

        var expected = SilkLoraAdapterLoader.BuildExpectedSlots(SilkLlamaLoRATarget.Q | SilkLlamaLoRATarget.V, 1, 8, 8, 8, 16);
        var ex = Assert.Throws<InvalidOperationException>(() => SilkLoraAdapterLoader.ValidateAndParse(artifact, expected));
        Assert.That(ex!.Message, Does.Contain("mismatch").IgnoreCase);
    }

    [Test]
    public void ValidateAndParse_DataLengthMismatch_Throws()
    {
        var artifact = MakeArtifact();
        var slots = artifact.Slots.ToList();
        slots[0] = slots[0] with { A = new float[4] };
        artifact = artifact with { Slots = slots };

        var expected = SilkLoraAdapterLoader.BuildExpectedSlots(SilkLlamaLoRATarget.Q | SilkLlamaLoRATarget.V, 1, 8, 8, 8, 16);
        var ex = Assert.Throws<InvalidOperationException>(() => SilkLoraAdapterLoader.ValidateAndParse(artifact, expected));
        Assert.That(ex!.Message, Does.Contain("data length mismatch").IgnoreCase);
    }

    [Test]
    public void ParseTargets_SupportsCommonForms()
    {
        var targets = SilkLoraAdapterLoader.ParseTargets("Q, V, FFN");
        Assert.That(targets.HasFlag(SilkLlamaLoRATarget.Q), Is.True);
        Assert.That(targets.HasFlag(SilkLlamaLoRATarget.V), Is.True);
        Assert.That(targets.HasFlag(SilkLlamaLoRATarget.Gate), Is.True);
        Assert.That(targets.HasFlag(SilkLlamaLoRATarget.Up), Is.True);
        Assert.That(targets.HasFlag(SilkLlamaLoRATarget.Down), Is.True);
    }

    [Test]
    public void ParseTargets_Unknown_Throws()
    {
        var ex = Assert.Throws<ArgumentException>(() => SilkLoraAdapterLoader.ParseTargets("Q,banana"));
        Assert.That(ex!.Message, Does.Contain("Unknown LoRA target").IgnoreCase);
    }

    [Test]
    public void ValidateAndParse_InvalidAlpha_Throws()
    {
        var artifact = MakeArtifact();
        artifact.Manifest.Alpha = 0f;
        var slots = SilkLoraAdapterLoader.BuildExpectedSlots(SilkLlamaLoRATarget.Q | SilkLlamaLoRATarget.V, 1, 8, 8, 8, 16);
        var ex = Assert.Throws<InvalidOperationException>(() => SilkLoraAdapterLoader.ValidateAndParse(artifact, slots));
        Assert.That(ex!.Message, Does.Contain("alpha").IgnoreCase);
    }
}
