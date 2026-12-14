using Nivara.AI;
using Nivara.AutoDiff.Nn;
using Nivara.IO;
using NUnit.Framework;

namespace Nivara.Tests.AutoDiff;

[TestFixture]
public sealed class LoraMergedModelExporterTests
{
    [Test]
    public void SaveMergedSafeTensors_MergesAdapterAndWritesReadableSafeTensors()
    {
        var model = new LlamaForCausalLM<float>(vocabSize: 8, hiddenSize: 4, numHiddenLayers: 1, numHeads: 2, numKeyValueHeads: 2, intermediateSize: 6, maxPositionEmbeddings: 8);
        var template = CreateTemplate(vocab: 8, hidden: 4, intermediate: 6, layers: 1);
        var before = model.ExportToTensorDict(CloneTemplate(template));

        var dir = Path.Combine(Path.GetTempPath(), "nivara-lora-merge-tests", Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        var adapterPath = Path.Combine(dir, "adapter.nva");
        LoraAdapterIO.Save(adapterPath, "test/base", rank: 2, alpha: 2f, targets: ["q", "v"],
        [
            new LoraAdapterSlotData(0, 0, "q", 4, 4, MakeA(), MakeB()),
            new LoraAdapterSlotData(1, 0, "v", 4, 4, MakeA(), MakeB())
        ]);
        var artifact = LoraAdapterIO.Load(adapterPath);

        var outPath = Path.Combine(dir, "merged.safetensors");
        try
        {
            LoraMergedModelExporter.SaveMergedSafeTensors(model, artifact, template, outPath);

            Assert.That(File.Exists(outPath), Is.True);

            var loaded = SafeTensorsReader.Read<float>(outPath);
            Assert.That(loaded.Keys, Is.EquivalentTo(template.Keys));
            Assert.That(loaded["model.layers.0.self_attn.q_proj.weight"].Shape, Is.EqualTo(new[] { 4, 4 }));

            Assert.That(loaded["model.layers.0.self_attn.q_proj.weight"].Data, Is.Not.EqualTo(before["model.layers.0.self_attn.q_proj.weight"].Data));
            Assert.That(loaded["model.layers.0.self_attn.v_proj.weight"].Data, Is.Not.EqualTo(before["model.layers.0.self_attn.v_proj.weight"].Data));
            Assert.That(loaded["model.layers.0.self_attn.k_proj.weight"].Data, Is.EqualTo(before["model.layers.0.self_attn.k_proj.weight"].Data));
        }
        finally
        {
            try { if (Directory.Exists(dir)) Directory.Delete(dir, recursive: true); } catch { }
        }
    }

    static Dictionary<string, (float[] Data, int[] Shape)> CreateTemplate(int vocab, int hidden, int intermediate, int layers)
    {
        var t = new Dictionary<string, (float[] Data, int[] Shape)>(StringComparer.Ordinal)
        {
            ["model.embed_tokens.weight"] = (new float[vocab * hidden], [vocab, hidden]),
            ["model.norm.weight"] = (new float[hidden], [hidden]),
        };

        for (int i = 0; i < layers; i++)
        {
            string p = $"model.layers.{i}";
            t[$"{p}.self_attn.q_proj.weight"] = (new float[hidden * hidden], [hidden, hidden]);
            t[$"{p}.self_attn.k_proj.weight"] = (new float[hidden * hidden], [hidden, hidden]);
            t[$"{p}.self_attn.v_proj.weight"] = (new float[hidden * hidden], [hidden, hidden]);
            t[$"{p}.self_attn.o_proj.weight"] = (new float[hidden * hidden], [hidden, hidden]);
            t[$"{p}.mlp.gate_proj.weight"] = (new float[intermediate * hidden], [intermediate, hidden]);
            t[$"{p}.mlp.up_proj.weight"] = (new float[intermediate * hidden], [intermediate, hidden]);
            t[$"{p}.mlp.down_proj.weight"] = (new float[hidden * intermediate], [hidden, intermediate]);
            t[$"{p}.input_layernorm.weight"] = (new float[hidden], [hidden]);
            t[$"{p}.post_attention_layernorm.weight"] = (new float[hidden], [hidden]);
        }

        return t;
    }

    static Dictionary<string, (float[] Data, int[] Shape)> CloneTemplate(Dictionary<string, (float[] Data, int[] Shape)> src)
    {
        var dst = new Dictionary<string, (float[] Data, int[] Shape)>(src.Count, StringComparer.Ordinal);
        foreach (var (k, v) in src)
            dst[k] = ((float[])v.Data.Clone(), (int[])v.Shape.Clone());
        return dst;
    }

    static float[] MakeA()
    {
        var a = new float[8];
        for (int i = 0; i < a.Length; i++) a[i] = 0.01f * (i + 1);
        return a;
    }

    static float[] MakeB()
    {
        var b = new float[8];
        for (int i = 0; i < b.Length; i++) b[i] = 0.02f * (i + 1);
        return b;
    }
}
