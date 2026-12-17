using Nivara.AI;
using Nivara.AutoDiff;
using Nivara.AutoDiff.Nn;
using Nivara.Samples;
using NUnit.Framework;
using System.Numerics;

namespace Nivara.Tests.AutoDiff;

/// <summary>
/// Deterministic fixtures shared by the LoRA merge/export parity tests. Every weight and adapter
/// value is generated from a local LCG so a failure can be reproduced exactly; the base weights
/// are non-zero and differ per projection and layer, so a merge applied to the wrong projection
/// changes the logits.
/// </summary>
internal static class LoraMergeTestKit
{
    public const int Vocab = 16;
    public const int Hidden = 8;
    public const int Layers = 2;
    public const int Heads = 2;
    public const int KvHeads = 1;
    public const int Intermediate = 12;
    public const int KvWidth = Hidden / Heads * KvHeads;
    public const int Rank = 2;
    public const float Alpha = 5f;
    public const float Scale = Alpha / Rank;

    public static readonly int[] Prompt = [3, 7, 11, 5];

    public static LlamaConfig Config => new()
    {
        VocabSize = Vocab,
        HiddenSize = Hidden,
        NumHiddenLayers = Layers,
        NumAttentionHeads = Heads,
        NumKeyValueHeads = KvHeads,
        IntermediateSize = Intermediate,
        MaxPositionEmbeddings = 16,
        RmsNormEps = 1e-5f,
        RopeTheta = 10000f,
        TieWordEmbeddings = true,
        AttentionBias = false,
    };

    public static Dictionary<string, (T[] Data, int[] Shape)> CreateBaseTensors<T>()
        where T : struct, IFloatingPointIeee754<T>
    {
        uint state = 0x1357_9BDFu;
        float Next()
        {
            state = unchecked(state * 1664525u + 1013904223u);
            return state / (float)uint.MaxValue - 0.5f;
        }

        T[] Matrix(int rows, int cols, float scale)
        {
            var data = new T[rows * cols];
            for (int i = 0; i < data.Length; i++)
                data[i] = T.CreateChecked(Next() * scale);
            return data;
        }

        T[] Vector(int length, float center, float spread)
        {
            var data = new T[length];
            for (int i = 0; i < data.Length; i++)
                data[i] = T.CreateChecked(center + Next() * spread);
            return data;
        }

        var tensors = new Dictionary<string, (T[] Data, int[] Shape)>(StringComparer.Ordinal)
        {
            ["model.embed_tokens.weight"] = (Matrix(Vocab, Hidden, 0.4f), [Vocab, Hidden]),
            ["model.norm.weight"] = (Vector(Hidden, 1f, 0.1f), [Hidden]),
        };

        for (int i = 0; i < Layers; i++)
        {
            string p = $"model.layers.{i}";
            tensors[$"{p}.self_attn.q_proj.weight"] = (Matrix(Hidden, Hidden, 0.2f), [Hidden, Hidden]);
            tensors[$"{p}.self_attn.k_proj.weight"] = (Matrix(KvWidth, Hidden, 0.2f), [KvWidth, Hidden]);
            tensors[$"{p}.self_attn.v_proj.weight"] = (Matrix(KvWidth, Hidden, 0.2f), [KvWidth, Hidden]);
            tensors[$"{p}.self_attn.o_proj.weight"] = (Matrix(Hidden, Hidden, 0.2f), [Hidden, Hidden]);
            tensors[$"{p}.mlp.gate_proj.weight"] = (Matrix(Intermediate, Hidden, 0.2f), [Intermediate, Hidden]);
            tensors[$"{p}.mlp.up_proj.weight"] = (Matrix(Intermediate, Hidden, 0.2f), [Intermediate, Hidden]);
            tensors[$"{p}.mlp.down_proj.weight"] = (Matrix(Hidden, Intermediate, 0.2f), [Hidden, Intermediate]);
            tensors[$"{p}.input_layernorm.weight"] = (Vector(Hidden, 1f, 0.1f), [Hidden]);
            tensors[$"{p}.post_attention_layernorm.weight"] = (Vector(Hidden, 1f, 0.1f), [Hidden]);
        }

        return tensors;
    }

    public static LoraAdapterArtifact CreateArtifact(
        string path,
        IReadOnlyList<string> targets,
        string baseModelId = "test/base")
    {
        LoraAdapterIO.Save(path, baseModelId, Rank, Alpha, targets, CreateSlots(targets));
        return LoraAdapterIO.Load(path);
    }

    public static LoraAdapterSlotData[] CreateSlots(IReadOnlyList<string> targets)
    {
        var slots = new List<LoraAdapterSlotData>();
        int index = 0;
        for (int layer = 0; layer < Layers; layer++)
        {
            foreach (string target in targets)
            {
                var (inFeatures, outFeatures) = ShapeOf(target);
                int seed = TargetSeed(target);
                slots.Add(new LoraAdapterSlotData(
                    index++, layer, target, inFeatures, outFeatures,
                    MakeMatrix(inFeatures, Rank, layer, seed, 0.2f),
                    MakeMatrix(Rank, outFeatures, layer, seed + 11, 0.2f)));
            }
        }

        return [.. slots];
    }

    public static (int In, int Out) ShapeOf(string target) => target switch
    {
        "q" or "o" => (Hidden, Hidden),
        "k" or "v" => (Hidden, KvWidth),
        "gate" or "up" => (Hidden, Intermediate),
        "down" => (Intermediate, Hidden),
        _ => throw new ArgumentOutOfRangeException(nameof(target), target, "Unknown LoRA target."),
    };

    public static string WeightKey(int layer, string target)
        => target is "gate" or "up" or "down"
            ? $"model.layers.{layer}.mlp.{target}_proj.weight"
            : $"model.layers.{layer}.self_attn.{target}_proj.weight";

    public static LlamaForCausalLM<TModel, TWeight> LoadModel<TModel, TWeight>(
        Dictionary<string, (TWeight[] Data, int[] Shape)> tensors)
        where TModel : struct, IFloatingPointIeee754<TModel>
        where TWeight : struct, IFloatingPointIeee754<TWeight>
        => LlamaLoader.Load<TModel, TWeight>(Config, tensors, requiresGrad: false);

    public static float[] ExpectedMergedWeight(
        float[] baseWeight,
        int outFeatures,
        int inFeatures,
        float[] a,
        float[] b)
    {
        var expected = (float[])baseWeight.Clone();
        for (int j = 0; j < outFeatures; j++)
        {
            for (int i = 0; i < inFeatures; i++)
            {
                float sum = 0f;
                for (int k = 0; k < Rank; k++)
                    sum += a[i * Rank + k] * b[k * outFeatures + j];
                expected[j * inFeatures + i] += Scale * sum;
            }
        }

        return expected;
    }

    public static float[] ToFloat<T>(T[] data)
        where T : struct, IFloatingPointIeee754<T>
    {
        var result = new float[data.Length];
        for (int i = 0; i < data.Length; i++)
            result[i] = float.CreateChecked(data[i]);
        return result;
    }

    public static void AssertWeightsClose<T>(
        T[] actual,
        float[] expected,
        float tolerance,
        string because)
        where T : struct, IFloatingPointIeee754<T>
    {
        Assert.That(actual.Length, Is.EqualTo(expected.Length), because);
        for (int i = 0; i < actual.Length; i++)
            Assert.That(float.CreateChecked(actual[i]), Is.EqualTo(expected[i]).Within(tolerance),
                $"{because}: element {i} (actual={float.CreateChecked(actual[i]):R}, expected={expected[i]:R})");
    }

    public static void AssertLogitsClose(
        ReverseGradTensor<float> expected,
        ReverseGradTensor<float> actual,
        float absTolerance,
        float relTolerance,
        string because)
    {
        Assert.That(expected.Data.TryGetSpan(out var e), Is.True);
        Assert.That(actual.Data.TryGetSpan(out var a), Is.True);
        Assert.That(a.Length, Is.EqualTo(e.Length), because);

        float maxAbs = 0f;
        float maxDiff = 0f;
        int worst = 0;
        for (int i = 0; i < e.Length; i++)
        {
            maxAbs = Math.Max(maxAbs, Math.Abs(e[i]));
            float diff = Math.Abs(e[i] - a[i]);
            if (diff > maxDiff)
            {
                maxDiff = diff;
                worst = i;
            }
        }

        float bound = absTolerance + relTolerance * Math.Max(1f, maxAbs);
        Assert.That(maxDiff, Is.LessThanOrEqualTo(bound),
            $"{because}: max |delta|={maxDiff:R} at {worst} exceeds bound {bound:R} " +
            $"(expected={e[worst]:R}, actual={a[worst]:R}).");
    }

    static float[] MakeMatrix(int rows, int cols, int layer, int seed, float scale)
    {
        uint state = unchecked((uint)(0x9E37_79B9 + layer * 0x9E37 + seed * 0x85EB));
        var data = new float[rows * cols];
        for (int i = 0; i < data.Length; i++)
        {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            data[i] = (state / (float)uint.MaxValue - 0.5f) * scale;
        }

        return data;
    }

    static int TargetSeed(string target) => target switch
    {
        "q" => 1,
        "k" => 2,
        "v" => 3,
        "o" => 4,
        "gate" => 5,
        "up" => 6,
        "down" => 7,
        _ => throw new ArgumentOutOfRangeException(nameof(target), target, "Unknown LoRA target."),
    };
}
