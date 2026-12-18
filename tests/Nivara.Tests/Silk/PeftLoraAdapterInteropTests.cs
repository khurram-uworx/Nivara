using Nivara.AI;
using Nivara.IO;
using Nivara.Silk;
using NUnit.Framework;
using System.Text.Json;

namespace Nivara.Tests.Silk;

[TestFixture]
public class PeftLoraAdapterInteropTests
{
    [Test]
    public void Load_PeftArtifact_ValidatesAgainstSilkExpectedSlots_Qv()
    {
        var dir = MakeTempDir();
        try
        {
            WriteConfig(dir, new { peft_type = "LORA", r = 2, lora_alpha = 4, target_modules = new[] { "q_proj", "v_proj" } });
            var tensors = new Dictionary<string, (float[] Data, int[] Shape)>();
            AddLayer(tensors, layer: 0, target: "q", module: "self_attn.q_proj", inF: 16, outF: 16, rank: 2, seed: 1);
            AddLayer(tensors, layer: 0, target: "v", module: "self_attn.v_proj", inF: 16, outF: 8, rank: 2, seed: 11);
            AddLayer(tensors, layer: 1, target: "q", module: "self_attn.q_proj", inF: 16, outF: 16, rank: 2, seed: 21);
            AddLayer(tensors, layer: 1, target: "v", module: "self_attn.v_proj", inF: 16, outF: 8, rank: 2, seed: 31);
            SafeTensorsWriter.Write(Path.Combine(dir, "adapter_model.safetensors"), tensors);

            var artifact = PeftLoraAdapterIO.Load(dir);

            var targets = SilkLoraAdapterLoader.ParseTargets(artifact.Manifest.Targets);
            Assert.That(targets, Is.EqualTo(SilkLlamaLoRATarget.Q | SilkLlamaLoRATarget.V));

            var expected = SilkLoraAdapterLoader.BuildExpectedSlots(targets, numLayers: 2, hiddenDim: 16, qDim: 16, kvDim: 8, intermediateDim: 32);
            var parsed = SilkLoraAdapterLoader.ValidateAndParse(artifact, expected);

            Assert.That(parsed.Length, Is.EqualTo(4));
            Assert.That(expected.Select(s => (s.Layer, s.Target.ToString(), s.InFeatures, s.OutFeatures)).ToArray(),
                Is.EqualTo(new[]
                {
                    (0, "Q", 16, 16),
                    (0, "V", 16, 8),
                    (1, "Q", 16, 16),
                    (1, "V", 16, 8),
                }));
        }
        finally
        {
            TryDelete(dir);
        }
    }

    [Test]
    public void Load_PeftArtifact_ValidatesAgainstSilkExpectedSlots_FfnTargets()
    {
        var dir = MakeTempDir();
        try
        {
            WriteConfig(dir, new { peft_type = "LORA", r = 4, lora_alpha = 8, target_modules = new[] { "gate_proj", "up_proj", "down_proj" } });
            var tensors = new Dictionary<string, (float[] Data, int[] Shape)>();
            AddLayer(tensors, layer: 0, target: "gate", module: "mlp.gate_proj", inF: 8, outF: 16, rank: 4, seed: 1);
            AddLayer(tensors, layer: 0, target: "up", module: "mlp.up_proj", inF: 8, outF: 16, rank: 4, seed: 2);
            AddLayer(tensors, layer: 0, target: "down", module: "mlp.down_proj", inF: 16, outF: 8, rank: 4, seed: 3);
            SafeTensorsWriter.Write(Path.Combine(dir, "adapter_model.safetensors"), tensors);

            var artifact = PeftLoraAdapterIO.Load(dir);
            var targets = SilkLoraAdapterLoader.ParseTargets(artifact.Manifest.Targets);
            Assert.That(targets, Is.EqualTo(SilkLlamaLoRATarget.FFN));

            var expected = SilkLoraAdapterLoader.BuildExpectedSlots(targets, numLayers: 1, hiddenDim: 8, qDim: 8, kvDim: 8, intermediateDim: 16);
            var parsed = SilkLoraAdapterLoader.ValidateAndParse(artifact, expected);

            Assert.That(parsed.Length, Is.EqualTo(3));
            Assert.That(expected.Select(s => s.Target).ToArray(),
                Is.EqualTo(new[] { SilkLlamaLoRATarget.Gate, SilkLlamaLoRATarget.Up, SilkLlamaLoRATarget.Down }));
        }
        finally
        {
            TryDelete(dir);
        }
    }

    [Test]
    public void Load_PeftArtifact_ValidatesAgainstSilkExpectedSlots_PartialFfnTargets()
    {
        var dir = MakeTempDir();
        try
        {
            WriteConfig(dir, new { peft_type = "LORA", r = 4, lora_alpha = 8, target_modules = new[] { "gate_proj" } });
            var tensors = new Dictionary<string, (float[] Data, int[] Shape)>();
            AddLayer(tensors, layer: 0, target: "gate", module: "mlp.gate_proj", inF: 8, outF: 16, rank: 4, seed: 1);
            SafeTensorsWriter.Write(Path.Combine(dir, "adapter_model.safetensors"), tensors);

            var artifact = PeftLoraAdapterIO.Load(dir);
            var targets = SilkLoraAdapterLoader.ParseTargets(artifact.Manifest.Targets);
            Assert.That(targets, Is.EqualTo(SilkLlamaLoRATarget.Gate));

            var expected = SilkLoraAdapterLoader.BuildExpectedSlots(targets, numLayers: 1, hiddenDim: 8, qDim: 8, kvDim: 8, intermediateDim: 16);
            var parsed = SilkLoraAdapterLoader.ValidateAndParse(artifact, expected);

            Assert.That(parsed.Length, Is.EqualTo(1));
            Assert.That(expected.Select(s => (s.Layer, s.Target, s.InFeatures, s.OutFeatures)).ToArray(),
                Is.EqualTo(new[]
                {
                    (0, SilkLlamaLoRATarget.Gate, 8, 16),
                }));
        }
        finally
        {
            TryDelete(dir);
        }
    }

    [Test]
    public void Load_PeftArtifact_ValidatesAgainstSilkExpectedSlots_MixedPartialFfnTargets()
    {
        var dir = MakeTempDir();
        try
        {
            WriteConfig(dir, new { peft_type = "LORA", r = 4, lora_alpha = 8, target_modules = new[] { "q_proj", "down_proj" } });
            var tensors = new Dictionary<string, (float[] Data, int[] Shape)>();
            AddLayer(tensors, layer: 0, target: "q", module: "self_attn.q_proj", inF: 8, outF: 8, rank: 4, seed: 1);
            AddLayer(tensors, layer: 0, target: "down", module: "mlp.down_proj", inF: 16, outF: 8, rank: 4, seed: 3);
            SafeTensorsWriter.Write(Path.Combine(dir, "adapter_model.safetensors"), tensors);

            var artifact = PeftLoraAdapterIO.Load(dir);
            var targets = SilkLoraAdapterLoader.ParseTargets(artifact.Manifest.Targets);
            Assert.That(targets, Is.EqualTo(SilkLlamaLoRATarget.Q | SilkLlamaLoRATarget.Down));

            var expected = SilkLoraAdapterLoader.BuildExpectedSlots(targets, numLayers: 1, hiddenDim: 8, qDim: 8, kvDim: 8, intermediateDim: 16);
            var parsed = SilkLoraAdapterLoader.ValidateAndParse(artifact, expected);

            Assert.That(parsed.Length, Is.EqualTo(2));
            Assert.That(expected.Select(s => (s.Layer, s.Target, s.InFeatures, s.OutFeatures)).ToArray(),
                Is.EqualTo(new[]
                {
                    (0, SilkLlamaLoRATarget.Q, 8, 8),
                    (0, SilkLlamaLoRATarget.Down, 16, 8),
                }));
        }
        finally
        {
            TryDelete(dir);
        }
    }

    static void AddLayer(Dictionary<string, (float[] Data, int[] Shape)> tensors, int layer, string target, string module, int inF, int outF, int rank, int seed)
    {
        // PEFT shapes: A [r,in], B [out,r]
        var a = new float[rank * inF];
        var b = new float[outF * rank];
        for (int i = 0; i < a.Length; i++) a[i] = (seed + i) * 0.01f;
        for (int i = 0; i < b.Length; i++) b[i] = (seed + 100 + i) * 0.01f;
        tensors[$"base_model.model.model.layers.{layer}.{module}.lora_A.weight"] = (a, new[] { rank, inF });
        tensors[$"base_model.model.model.layers.{layer}.{module}.lora_B.weight"] = (b, new[] { outF, rank });
    }

    static void WriteConfig(string dir, object config)
    {
        Directory.CreateDirectory(dir);
        File.WriteAllText(Path.Combine(dir, "adapter_config.json"),
            JsonSerializer.Serialize(config, new JsonSerializerOptions { WriteIndented = true }));
    }

    static string MakeTempDir()
    {
        var dir = Path.Combine(Path.GetTempPath(), "nivara-peft-silk-tests", Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        return dir;
    }

    static void TryDelete(string dir)
    {
        try { if (Directory.Exists(dir)) Directory.Delete(dir, recursive: true); } catch { }
    }
}
