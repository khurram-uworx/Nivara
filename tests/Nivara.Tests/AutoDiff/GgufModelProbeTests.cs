using Nivara.AI;
using NUnit.Framework;

namespace Nivara.Tests.AutoDiff;

[TestFixture]
public class GgufModelProbeTests
{
    [Test]
    public void ProbeGguf_SupportedQwen2_ReturnsNormalizedSpec()
    {
        var dir = CreateTempDir();
        try
        {
            var path = Path.Combine(dir, "qwen2.gguf");
            WriteMinimalGguf(path, architecture: "qwen2", includeOutputWeight: false, includeBias: true);

            var spec = GgufModelProbe.ProbeGguf(path);

            Assert.That(spec.SourceKind, Is.EqualTo(LocalModelSourceKind.Gguf));
            Assert.That(spec.SourcePath, Is.EqualTo(path));
            Assert.That(spec.Architecture, Is.EqualTo("qwen2"));
            Assert.That(spec.HiddenSize, Is.EqualTo(8));
            Assert.That(spec.NumHiddenLayers, Is.EqualTo(1));
            Assert.That(spec.NumAttentionHeads, Is.EqualTo(2));
            Assert.That(spec.NumKeyValueHeads, Is.EqualTo(2));
            Assert.That(spec.IntermediateSize, Is.EqualTo(16));
            Assert.That(spec.VocabSize, Is.EqualTo(16));
            Assert.That(spec.MaxPositionEmbeddings, Is.EqualTo(32));
            Assert.That(spec.RmsNormEps, Is.EqualTo(1e-6f).Within(1e-9f));
            Assert.That(spec.RopeTheta, Is.EqualTo(10000f).Within(1f));
            Assert.That(spec.TieWordEmbeddings, Is.True);
            Assert.That(spec.AttentionBias, Is.True);
            Assert.That(spec.TokenizerHint, Does.Contain("gguf-tokenizer"));
            Assert.That(spec.TensorNames, Does.Contain("model.embed_tokens.weight"));
            Assert.That(spec.DetectedCapabilities, Does.Contain("llama-family-baseline"));
            Assert.That(spec.DetectedCapabilities, Does.Contain("rmsnorm"));
            Assert.That(spec.DetectedCapabilities, Does.Contain("rope"));
            Assert.That(spec.DetectedCapabilities, Does.Contain("gqa"));
            Assert.That(spec.DetectedCapabilities, Does.Contain("swiglu"));
        }
        finally
        {
            DeleteTempDir(dir);
        }
    }

    [Test]
    public void ProbeGguf_SupportedLlama_ReturnsNormalizedSpec()
    {
        var dir = CreateTempDir();
        try
        {
            var path = Path.Combine(dir, "llama.gguf");
            WriteMinimalGguf(path, architecture: "llama", includeOutputWeight: true, includeBias: false);

            var spec = GgufModelProbe.ProbeGguf(path);

            Assert.That(spec.Architecture, Is.EqualTo("llama"));
            Assert.That(spec.TieWordEmbeddings, Is.False);
            Assert.That(spec.AttentionBias, Is.False);
            Assert.That(spec.TensorNames, Does.Contain("lm_head.weight"));
        }
        finally
        {
            DeleteTempDir(dir);
        }
    }

    [Test]
    public void ProbeGguf_UnsupportedArchitecture_FailsLoudlyWithCapability()
    {
        var dir = CreateTempDir();
        try
        {
            var path = Path.Combine(dir, "super.gguf");
            WriteMinimalGguf(path, architecture: "superintelligence", includeOutputWeight: false, includeBias: false);

            var ex = Assert.Throws<NotSupportedException>(() => GgufModelProbe.ProbeGguf(path));

            Assert.That(ex!.Message, Does.Contain("unsupported GGUF architecture 'superintelligence'"));
            Assert.That(ex.Message, Does.Contain("Llama-family"));
            Assert.That(ex.Message, Does.Contain(path));
        }
        finally
        {
            DeleteTempDir(dir);
        }
    }

    [Test]
    public void ProbeGguf_UnsupportedTensorType_FailsLoudlyWithTypeAndTensor()
    {
        var dir = CreateTempDir();
        try
        {
            var path = Path.Combine(dir, "badtype.gguf");
            WriteMinimalGguf(path, architecture: "qwen2", includeOutputWeight: false, includeBias: false, outputTensorType: (GgmlType)39);

            var ex = Assert.Throws<NotSupportedException>(() => GgufModelProbe.ProbeGguf(path));

            Assert.That(ex!.Message, Does.Contain("unsupported GGUF tensor type"));
            Assert.That(ex.Message, Does.Contain("output_norm.weight").Or.Contain("output_norm.weight"));
            Assert.That(ex.Message, Does.Contain("39"));
        }
        finally
        {
            DeleteTempDir(dir);
        }
    }

    [Test]
    public void ProbeGguf_UnsupportedTensorName_FailsLoudlyWithCapability()
    {
        var dir = CreateTempDir();
        try
        {
            var path = Path.Combine(dir, "qknorm.gguf");
            WriteMinimalGguf(path, architecture: "qwen2", includeOutputWeight: false, includeBias: false, extraTensorName: "blk.0.attn_q_norm.weight");

            var ex = Assert.Throws<NotSupportedException>(() => GgufModelProbe.ProbeGguf(path));

            Assert.That(ex!.Message, Does.Contain("blk.0.attn_q_norm.weight"));
            Assert.That(ex.Message, Does.Contain("q/k norm").IgnoreCase);
        }
        finally
        {
            DeleteTempDir(dir);
        }
    }

    [Test]
    public void ProbeGguf_UnsupportedMetadataFeature_FailsLoudly()
    {
        var dir = CreateTempDir();
        try
        {
            var path = Path.Combine(dir, "softcap.gguf");
            WriteMinimalGguf(path, architecture: "llama", includeOutputWeight: false, includeBias: false, extraMetadataKey: "llama.attn_logit_softcapping", extraMetadataFloat: 50f);

            var ex = Assert.Throws<NotSupportedException>(() => GgufModelProbe.ProbeGguf(path));

            Assert.That(ex!.Message, Does.Contain("llama.attn_logit_softcapping"));
            Assert.That(ex.Message, Does.Contain("softcapping").IgnoreCase);
        }
        finally
        {
            DeleteTempDir(dir);
        }
    }

    [Test]
    public void ProbeGguf_MissingRequiredMetadata_FailsLoudly()
    {
        var dir = CreateTempDir();
        try
        {
            var path = Path.Combine(dir, "missing.gguf");
            WriteMinimalGguf(path, architecture: "qwen2", includeOutputWeight: false, includeBias: false, omitMetadataKey: "qwen2.rope.freq_base");

            var ex = Assert.Throws<NotSupportedException>(() => GgufModelProbe.ProbeGguf(path));

            Assert.That(ex!.Message, Does.Contain("qwen2.rope.freq_base"));
            Assert.That(ex.Message, Does.Contain("missing required GGUF metadata field").IgnoreCase);
        }
        finally
        {
            DeleteTempDir(dir);
        }
    }

    [Test]
    public void ProbeGguf_RopeScalingMetadata_FailsLoudly()
    {
        var dir = CreateTempDir();
        try
        {
            var path = Path.Combine(dir, "ropescaling.gguf");
            WriteMinimalGguf(path, architecture: "qwen2", includeOutputWeight: false, includeBias: false, extraMetadataKey: "qwen2.rope.scaling.type", extraMetadataString: "yarn");

            var ex = Assert.Throws<NotSupportedException>(() => GgufModelProbe.ProbeGguf(path));

            Assert.That(ex!.Message, Does.Contain("rope.scaling.type"));
            Assert.That(ex.Message, Does.Contain("RoPE scaling").IgnoreCase);
        }
        finally
        {
            DeleteTempDir(dir);
        }
    }

    [Test]
    public void ProbeGguf_UniformSlidingWindow_AcceptsAndReportsCapability()
    {
        var dir = CreateTempDir();
        try
        {
            // Witness-shaped: llama/qwen2-family GGUF with uniform sliding window metadata (Mistral-style key).
            var path = Path.Combine(dir, "sliding.gguf");
            WriteMinimalGguf(path, architecture: "llama", includeOutputWeight: false, includeBias: false,
                extraMetadataKey: "llama.attention.sliding_window", extraMetadataUInt: 4096);

            var spec = GgufModelProbe.ProbeGguf(path);

            Assert.That(spec.Architecture, Is.EqualTo("llama"));
            Assert.That(spec.SlidingWindow, Is.EqualTo(4096));
            Assert.That(spec.DetectedCapabilities, Does.Contain("sliding-window=4096"));
        }
        finally
        {
            DeleteTempDir(dir);
        }
    }

    [Test]
    public void ProbeGguf_AlternatingSlidingWindowPattern_FailsLoudly()
    {
        var dir = CreateTempDir();
        try
        {
            var path = Path.Combine(dir, "sliding-pattern.gguf");
            WriteMinimalGguf(path, architecture: "qwen2", includeOutputWeight: false, includeBias: false,
                extraMetadataKey: "qwen2.attention.sliding_window_pattern", extraMetadataString: "alternating");

            var ex = Assert.Throws<NotSupportedException>(() => GgufModelProbe.ProbeGguf(path));

            Assert.That(ex!.Message, Does.Contain("sliding_window_pattern"));
            Assert.That(ex.Message, Does.Contain("alternating").IgnoreCase);
        }
        finally
        {
            DeleteTempDir(dir);
        }
    }

    [Test]
    public void ProbeGguf_InvalidSlidingWindow_FailsLoudly()
    {
        var dir = CreateTempDir();
        try
        {
            var path = Path.Combine(dir, "sliding-bad.gguf");
            WriteMinimalGguf(path, architecture: "llama", includeOutputWeight: false, includeBias: false,
                extraMetadataKey: "llama.attention.sliding_window", extraMetadataUInt: 0);

            var ex = Assert.Throws<NotSupportedException>(() => GgufModelProbe.ProbeGguf(path));

            Assert.That(ex!.Message, Does.Contain("sliding_window"));
            Assert.That(ex.Message, Does.Contain("positive integer").IgnoreCase);
        }
        finally
        {
            DeleteTempDir(dir);
        }
    }

    [Test]
    public void Probe_SourceDetection_UnsupportedFileExtension_FailsLoudly()
    {
        var dir = CreateTempDir();
        try
        {
            var path = Path.Combine(dir, "model.bin");
            File.WriteAllText(path, "not a gguf");

            var ex = Assert.Throws<NotSupportedException>(() => GgufModelProbe.Probe(path));

            Assert.That(ex!.Message, Does.Contain(path));
            Assert.That(ex.Message, Does.Contain(".gguf").IgnoreCase);
        }
        finally
        {
            DeleteTempDir(dir);
        }
    }

    [Test]
    public void Probe_MissingSource_FailsLoudly()
    {
        var ex = Assert.Throws<FileNotFoundException>(() => GgufModelProbe.Probe("nope/missing-model.gguf"));

        Assert.That(ex!.Message, Does.Contain("missing-model.gguf"));
    }

    [Test]
    public void ProbeHfDirectory_SupportedQwen2_ReturnsNormalizedSpec()
    {
        var dir = CreateTempDir();
        try
        {
            WriteHfDir(dir, modelType: "qwen2", architectures: "Qwen2ForCausalLM", attentionBias: true);

            var spec = GgufModelProbe.Probe(dir);

            Assert.That(spec.SourceKind, Is.EqualTo(LocalModelSourceKind.HfDirectory));
            Assert.That(spec.Architecture, Is.EqualTo("qwen2"));
            Assert.That(spec.HiddenSize, Is.EqualTo(8));
            Assert.That(spec.AttentionBias, Is.True);
            Assert.That(spec.TokenizerHint, Is.EqualTo("hf-tokenizer-json"));
        }
        finally
        {
            DeleteTempDir(dir);
        }
    }

    [Test]
    public void ProbeHfDirectory_UnsupportedModelType_FailsLoudly()
    {
        var dir = CreateTempDir();
        try
        {
            WriteHfDir(dir, modelType: "superintelligence", architectures: "SuperForCausalLM", attentionBias: false);

            var ex = Assert.Throws<NotSupportedException>(() => GgufModelProbe.Probe(dir));

            Assert.That(ex!.Message, Does.Contain("unsupported HF model_type 'superintelligence'"));
        }
        finally
        {
            DeleteTempDir(dir);
        }
    }

    [Test]
    public void ProbeHfDirectory_MissingTokenizer_FailsLoudly()
    {
        var dir = CreateTempDir();
        try
        {
            File.WriteAllText(Path.Combine(dir, "config.json"), """{"model_type":"qwen2","architectures":["Qwen2ForCausalLM"],"hidden_size":8,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":2,"intermediate_size":16,"vocab_size":16,"max_position_embeddings":32,"rms_norm_eps":1e-6}""");
            File.WriteAllBytes(Path.Combine(dir, "model.safetensors"), [0]);

            var ex = Assert.Throws<FileNotFoundException>(() => GgufModelProbe.Probe(dir));

            Assert.That(ex!.Message, Does.Contain("tokenizer"));
        }
        finally
        {
            DeleteTempDir(dir);
        }
    }

    [Test]
    public void ProbeHfDirectory_UnsupportedTensorName_FailsLoudly()
    {
        var dir = CreateTempDir();
        try
        {
            WriteHfDir(dir, modelType: "qwen2", architectures: "Qwen2ForCausalLM", attentionBias: true,
                extraTensorName: "model.layers.0.self_attn.q_norm.weight");

            var ex = Assert.Throws<NotSupportedException>(() => GgufModelProbe.Probe(dir));

            Assert.That(ex!.Message, Does.Contain("model.layers.0.self_attn.q_norm.weight"));
            Assert.That(ex.Message, Does.Contain("q/k norm").IgnoreCase);
        }
        finally
        {
            DeleteTempDir(dir);
        }
    }

    [Test]
    public void ProbeHfDirectory_InactiveSlidingWindow_AcceptsBaseline()
    {
        var dir = CreateTempDir();
        try
        {
            WriteHfDir(dir, modelType: "qwen2", architectures: "Qwen2ForCausalLM", attentionBias: false,
                extraConfigFields: "\"sliding_window\":32768,\"use_sliding_window\":false,\"max_window_layers\":21");

            var spec = GgufModelProbe.Probe(dir);

            Assert.That(spec.Architecture, Is.EqualTo("qwen2"));
            Assert.That(spec.SourceKind, Is.EqualTo(LocalModelSourceKind.HfDirectory));
            Assert.That(spec.SlidingWindow, Is.EqualTo(0));
        }
        finally
        {
            DeleteTempDir(dir);
        }
    }

    [Test]
    public void ProbeHfDirectory_MistralStyleSlidingWindow_AcceptsBaseline()
    {
        var dir = CreateTempDir();
        try
        {
            WriteHfDir(dir, modelType: "llama", architectures: "LlamaForCausalLM", attentionBias: false,
                extraConfigFields: "\"sliding_window\":4096");

            var spec = GgufModelProbe.Probe(dir);

            Assert.That(spec.Architecture, Is.EqualTo("llama"));
            Assert.That(spec.SlidingWindow, Is.EqualTo(4096));
            Assert.That(spec.DetectedCapabilities, Does.Contain("sliding-window=4096"));
        }
        finally
        {
            DeleteTempDir(dir);
        }
    }

    [Test]
    public void ProbeHfDirectory_MistralArchitecture_UniformSlidingWindow_AcceptsBaseline()
    {
        var dir = CreateTempDir();
        try
        {
            // Real witness shape: mistralai/Mistral-7B-Instruct-v0.1 config.json
            // model_type=mistral, MistralForCausalLM, sliding_window=4096, no use_sliding_window.
            WriteHfDir(dir, modelType: "mistral", architectures: "MistralForCausalLM", attentionBias: false,
                extraConfigFields: "\"sliding_window\":4096");

            var spec = GgufModelProbe.Probe(dir);

            Assert.That(spec.Architecture, Is.EqualTo("mistral"));
            Assert.That(spec.SlidingWindow, Is.EqualTo(4096));
            Assert.That(spec.DetectedCapabilities, Does.Contain("sliding-window=4096"));
            Assert.That(spec.DetectedCapabilities, Does.Contain("llama-family-baseline"));
        }
        finally
        {
            DeleteTempDir(dir);
        }
    }

    [Test]
    public void ProbeHfDirectory_ActiveUniformSlidingWindow_AcceptsBaseline()
    {
        var dir = CreateTempDir();
        try
        {
            WriteHfDir(dir, modelType: "qwen2", architectures: "Qwen2ForCausalLM", attentionBias: false,
                extraConfigFields: "\"sliding_window\":32768,\"use_sliding_window\":true");

            var spec = GgufModelProbe.Probe(dir);

            Assert.That(spec.Architecture, Is.EqualTo("qwen2"));
            Assert.That(spec.SlidingWindow, Is.EqualTo(32768));
            Assert.That(spec.DetectedCapabilities, Does.Contain("sliding-window=32768"));
        }
        finally
        {
            DeleteTempDir(dir);
        }
    }

    [Test]
    public void ProbeHfDirectory_AlternatingSlidingWindowPattern_FailsLoudly()
    {
        var dir = CreateTempDir();
        try
        {
            WriteHfDir(dir, modelType: "qwen2", architectures: "Qwen2ForCausalLM", attentionBias: false,
                extraConfigFields: "\"sliding_window\":32768,\"use_sliding_window\":true,\"max_window_layers\":0");

            var ex = Assert.Throws<NotSupportedException>(() => GgufModelProbe.Probe(dir));

            Assert.That(ex!.Message, Does.Contain("max_window_layers").IgnoreCase);
            Assert.That(ex.Message, Does.Contain("alternating").IgnoreCase);
        }
        finally
        {
            DeleteTempDir(dir);
        }
    }

    static string CreateTempDir()
    {
        var dir = Path.Combine(Path.GetTempPath(), $"nivara-gguf-probe-{Guid.NewGuid():N}");
        Directory.CreateDirectory(dir);
        return dir;
    }

    static void DeleteTempDir(string dir)
    {
        try { if (Directory.Exists(dir)) Directory.Delete(dir, recursive: true); } catch { }
    }

    static void WriteHfDir(string dir, string modelType, string architectures, bool attentionBias, string? extraTensorName = null, string? extraConfigFields = null)
    {
        string extra = string.IsNullOrWhiteSpace(extraConfigFields) ? "" : "," + extraConfigFields;
        File.WriteAllText(Path.Combine(dir, "config.json"),
            $$"""{"model_type":"{{modelType}}","architectures":["{{architectures}}"],"hidden_size":8,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":2,"intermediate_size":16,"vocab_size":16,"max_position_embeddings":32,"rms_norm_eps":1e-6,"rope_theta":10000.0,"tie_word_embeddings":true,"attention_bias":{{(attentionBias ? "true" : "false")}}{{extra}}}""");
        WriteMinimalSafeTensors(Path.Combine(dir, "model.safetensors"), includeBias: attentionBias, extraTensorName: extraTensorName);
        File.WriteAllText(Path.Combine(dir, "tokenizer.json"), "{}");
    }

    static void WriteMinimalSafeTensors(string path, bool includeBias, string? extraTensorName = null)
    {
        var tensorNames = new List<string>
        {
            "model.embed_tokens.weight",
            "model.layers.0.input_layernorm.weight",
            "model.layers.0.post_attention_layernorm.weight",
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.self_attn.k_proj.weight",
            "model.layers.0.self_attn.v_proj.weight",
            "model.layers.0.self_attn.o_proj.weight",
            "model.layers.0.mlp.gate_proj.weight",
            "model.layers.0.mlp.up_proj.weight",
            "model.layers.0.mlp.down_proj.weight",
            "model.norm.weight"
        };
        if (includeBias)
        {
            tensorNames.Add("model.layers.0.self_attn.q_proj.bias");
            tensorNames.Add("model.layers.0.self_attn.k_proj.bias");
            tensorNames.Add("model.layers.0.self_attn.v_proj.bias");
        }
        if (extraTensorName is not null)
            tensorNames.Add(extraTensorName);

        // Minimal one-element F32 tensors.
        var entries = new List<string>();
        int offset = 0;
        foreach (var name in tensorNames)
        {
            int next = offset + 4;
            entries.Add($"\"{name}\":{{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[{offset},{next}]}}");
            offset = next;
        }

        string header = "{" + string.Join(",", entries) + "}";
        var headerBytes = System.Text.Encoding.UTF8.GetBytes(header);
        using var stream = File.Create(path);
        using var writer = new BinaryWriter(stream);
        writer.Write((ulong)headerBytes.Length);
        writer.Write(headerBytes);
        for (int i = 0; i < tensorNames.Count; i++)
            writer.Write(0f);
    }


    [Test]
    public void ProbeGguf_EmbeddedGpt2BpeTokenizerCapability_Supported()
    {
        var dir = CreateTempDir();
        try
        {
            var path = Path.Combine(dir, "qwen2.gguf");
            WriteSupportedGpt2BpeGguf(path);

            var spec = GgufModelProbe.ProbeGguf(path);

            Assert.That(spec.EmbeddedTokenizer.Kind, Is.EqualTo(GgufEmbeddedTokenizerKind.Gpt2Bpe));
            Assert.That(spec.EmbeddedTokenizer.IsSupported, Is.True);
            Assert.That(spec.EmbeddedTokenizer.Model, Is.EqualTo("gpt2"));
            Assert.That(spec.EmbeddedTokenizer.Pre, Is.EqualTo("qwen2"));
            Assert.That(spec.EmbeddedTokenizer.Reason, Does.Contain("supported").IgnoreCase);
            Assert.That(spec.DetectedCapabilities, Does.Contain("embedded-tokenizer-supported"));
        }
        finally
        {
            DeleteTempDir(dir);
        }
    }

    [Test]
    public void ProbeGguf_EmbeddedTokenizerCapability_MissingMerges_FailsCapability()
    {
        var dir = CreateTempDir();
        try
        {
            var path = Path.Combine(dir, "missing-merges.gguf");
            var (tokens, _, tokenTypes) = MinimalTokenizerMetadata();
            WriteMinimalGguf(path, architecture: "qwen2", includeOutputWeight: false, includeBias: true,
                tokenizerModel: "gpt2", tokenizerTokens: tokens, tokenizerMerges: null, tokenizerTokenTypes: tokenTypes,
                tokenizerPre: "qwen2", bosTokenId: 1, eosTokenId: 2);

            var spec = GgufModelProbe.ProbeGguf(path);

            Assert.That(spec.EmbeddedTokenizer.IsSupported, Is.False);
            Assert.That(spec.EmbeddedTokenizer.Reason, Does.Contain("merges").IgnoreCase);
        }
        finally
        {
            DeleteTempDir(dir);
        }
    }

    [Test]
    public void ProbeGguf_EmbeddedTokenizerCapability_LlamaMissingScores_FailsCapability()
    {
        var dir = CreateTempDir();
        try
        {
            var path = Path.Combine(dir, "llama-missing-scores.gguf");
            var (tokens, _, tokenTypes) = MinimalTokenizerMetadata();
            WriteMinimalGguf(path, architecture: "qwen2", includeOutputWeight: false, includeBias: true,
                tokenizerModel: "llama", tokenizerTokens: tokens, tokenizerMerges: null, tokenizerTokenTypes: tokenTypes,
                tokenizerPre: "default", bosTokenId: 1, eosTokenId: 2);

            var spec = GgufModelProbe.ProbeGguf(path);

            Assert.That(spec.EmbeddedTokenizer.IsSupported, Is.False);
            Assert.That(spec.EmbeddedTokenizer.Model, Is.EqualTo("llama"));
            Assert.That(spec.EmbeddedTokenizer.Kind, Is.EqualTo(GgufEmbeddedTokenizerKind.LlamaSentencePiece));
            Assert.That(spec.EmbeddedTokenizer.Reason, Does.Contain("scores").IgnoreCase);
        }
        finally
        {
            DeleteTempDir(dir);
        }
    }

    [Test]
    public void ProbeGguf_EmbeddedTokenizerCapability_UnknownPre_FailsCapability()
    {
        var dir = CreateTempDir();
        try
        {
            var path = Path.Combine(dir, "unknown-pre.gguf");
            var (tokens, merges, tokenTypes) = MinimalTokenizerMetadata();
            WriteMinimalGguf(path, architecture: "qwen2", includeOutputWeight: false, includeBias: true,
                tokenizerModel: "gpt2", tokenizerTokens: tokens, tokenizerMerges: merges, tokenizerTokenTypes: tokenTypes,
                tokenizerPre: "unknown-pre", bosTokenId: 1, eosTokenId: 2);

            var spec = GgufModelProbe.ProbeGguf(path);

            Assert.That(spec.EmbeddedTokenizer.IsSupported, Is.False);
            Assert.That(spec.EmbeddedTokenizer.Reason, Does.Contain("pretokenizer").IgnoreCase);
            Assert.That(spec.EmbeddedTokenizer.Reason, Does.Contain("unknown-pre"));
        }
        finally
        {
            DeleteTempDir(dir);
        }
    }

    [Test]
    public void ProbeGguf_EmbeddedTokenizerCapability_LlamaSupported_Succeeds()
    {
        var dir = CreateTempDir();
        try
        {
            var path = Path.Combine(dir, "llama-supported.gguf");
            var (tokens, _, tokenTypes) = MinimalTokenizerMetadata();
            var scores = tokens.Select(_ => -1.0f).ToArray();
            WriteMinimalGguf(path, architecture: "qwen2", includeOutputWeight: false, includeBias: true,
                tokenizerModel: "llama", tokenizerTokens: tokens, tokenizerMerges: null, tokenizerTokenTypes: tokenTypes,
                tokenizerPre: null, bosTokenId: 1, eosTokenId: 2, tokenizerScores: scores);

            var spec = GgufModelProbe.ProbeGguf(path);

            Assert.That(spec.EmbeddedTokenizer.IsSupported, Is.True);
            Assert.That(spec.EmbeddedTokenizer.Kind, Is.EqualTo(GgufEmbeddedTokenizerKind.LlamaSentencePiece));
            Assert.That(spec.EmbeddedTokenizer.Model, Is.EqualTo("llama"));
            Assert.That(spec.EmbeddedTokenizer.Reason, Does.Contain("llama").IgnoreCase);
        }
        finally
        {
            DeleteTempDir(dir);
        }
    }

    [Test]
    public void ProbeGguf_EmbeddedTokenizerCapability_LlamaWithMerges_FailsAsAmbiguous()
    {
        var dir = CreateTempDir();
        try
        {
            var path = Path.Combine(dir, "llama-merges.gguf");
            var (tokens, merges, tokenTypes) = MinimalTokenizerMetadata();
            var scores = tokens.Select(_ => -1.0f).ToArray();
            WriteMinimalGguf(path, architecture: "qwen2", includeOutputWeight: false, includeBias: true,
                tokenizerModel: "llama", tokenizerTokens: tokens, tokenizerMerges: merges, tokenizerTokenTypes: tokenTypes,
                tokenizerPre: null, bosTokenId: 1, eosTokenId: 2, tokenizerScores: scores);

            var spec = GgufModelProbe.ProbeGguf(path);

            Assert.That(spec.EmbeddedTokenizer.IsSupported, Is.False);
            Assert.That(spec.EmbeddedTokenizer.Reason, Does.Contain("ambiguous").IgnoreCase);
        }
        finally
        {
            DeleteTempDir(dir);
        }
    }

    [Test]
    public void ProbeGguf_EmbeddedTokenizerCapability_MissingTokenType_FailsCapability()
    {
        var dir = CreateTempDir();
        try
        {
            var path = Path.Combine(dir, "missing-tokentype.gguf");
            var (tokens, merges, _) = MinimalTokenizerMetadata();
            WriteMinimalGguf(path, architecture: "qwen2", includeOutputWeight: false, includeBias: true,
                tokenizerModel: "gpt2", tokenizerTokens: tokens, tokenizerMerges: merges, tokenizerTokenTypes: null,
                tokenizerPre: "qwen2", bosTokenId: 1, eosTokenId: 2);

            var spec = GgufModelProbe.ProbeGguf(path);

            Assert.That(spec.EmbeddedTokenizer.IsSupported, Is.False);
            Assert.That(spec.EmbeddedTokenizer.Reason, Does.Contain("token_type").IgnoreCase);
        }
        finally
        {
            DeleteTempDir(dir);
        }
    }

    static (string[] Tokens, string[] Merges, int[] TokenTypes) MinimalTokenizerMetadata()
    {
        // Minimal GPT-2-like BPE vocab sufficient for tokenizer building tests.
        // Includes ChatML special tokens used by Qwen/Llama chat templates.
        var tokens = new[]
        {
            "!", "\"", "#", "$", "%", "&", "'", "(", ")", "*", "+", ",", "-", ".", "/",
            "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
            ":", ";", "<", "=", ">", "?", "@",
            "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M",
            "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z",
            "[", "]", "_",
            "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m",
            "n", "o", "p", "q", "r", "s", "t", "u", "v", "w", "x", "y", "z",
            "\u0120t", "\u0120a", "\u0120the", "in", "er",
            "<|endoftext|>", "<|im_start|>", "<|im_end|>"
        };
        var merges = new[] { "\u0120 t", "\u0120 a", "i n", "e r", "\u0120t h" };
        var tokenTypes = new int[tokens.Length];
        for (int i = 0; i < tokenTypes.Length; i++) tokenTypes[i] = 1; // normal
        tokenTypes[^3] = 3; // <|endoftext|> control
        tokenTypes[^2] = 3; // <|im_start|>
        tokenTypes[^1] = 3; // <|im_end|>
        return (tokens, merges, tokenTypes);
    }

    [Test]
    public void ProbeGguf_SupportedNonQ4KTensorTypes_AcceptsF16Baseline()
    {
        string path = Path.Combine(Path.GetTempPath(), $"nivara-gguf-f16-{Guid.NewGuid():N}.gguf");
        try
        {
            WriteMinimalGguf(path, architecture: "qwen2", includeOutputWeight: true, includeBias: true, tensorType: GgmlType.F16);
            var spec = GgufModelProbe.ProbeGguf(path);

            Assert.That(spec.Architecture, Is.EqualTo("qwen2"));
            Assert.That(spec.SourceKind, Is.EqualTo(LocalModelSourceKind.Gguf));
            Assert.That(spec.TensorNames, Does.Contain("model.layers.0.self_attn.q_proj.weight"));
        }
        finally
        {
            if (File.Exists(path)) File.Delete(path);
        }
    }

    static void WriteSupportedGpt2BpeGguf(string path)
    {
        var (tokens, merges, tokenTypes) = MinimalTokenizerMetadata();
        int bos = Array.IndexOf(tokens, "<|endoftext|>");
        int eos = Array.IndexOf(tokens, "<|im_end|>");
        WriteMinimalGguf(path, architecture: "qwen2", includeOutputWeight: false, includeBias: true,
            tokenizerModel: "gpt2", tokenizerTokens: tokens, tokenizerMerges: merges, tokenizerTokenTypes: tokenTypes,
            tokenizerPre: "qwen2", bosTokenId: bos, eosTokenId: eos, unkTokenId: bos, padTokenId: bos,
            chatTemplate: "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}");
    }
    static void WriteMinimalGguf(
        string path,
        string architecture,
        bool includeOutputWeight,
        bool includeBias,
        GgmlType outputTensorType = GgmlType.F32,
        string? extraTensorName = null,
        string? extraMetadataKey = null,
        float? extraMetadataFloat = null,
        string? extraMetadataString = null,
        string? omitMetadataKey = null,
        string? tokenizerModel = "gpt2",
        string[]? tokenizerTokens = null,
        string[]? tokenizerMerges = null,
        int[]? tokenizerTokenTypes = null,
        string? tokenizerPre = null,
        int? bosTokenId = null,
        int? eosTokenId = null,
        int? unkTokenId = null,
        int? padTokenId = null,
        string? chatTemplate = null,
        GgmlType? tensorType = null,
        uint? extraMetadataUInt = null,
        float[]? tokenizerScores = null)
    {
        using var stream = File.Create(path);
        using var writer = new BinaryWriter(stream, System.Text.Encoding.UTF8, leaveOpen: false);
        writer.Write(0x46554747u);
        writer.Write(3u);

        var tensorNames = new List<string>
        {
            "token_embd.weight",
            "blk.0.attn_norm.weight",
            "blk.0.ffn_norm.weight",
            "blk.0.attn_q.weight",
            "blk.0.attn_k.weight",
            "blk.0.attn_v.weight",
            "blk.0.attn_output.weight",
            "blk.0.ffn_gate.weight",
            "blk.0.ffn_up.weight",
            "blk.0.ffn_down.weight",
            "output_norm.weight"
        };
        if (includeBias)
        {
            tensorNames.Add("blk.0.attn_q.bias");
            tensorNames.Add("blk.0.attn_k.bias");
            tensorNames.Add("blk.0.attn_v.bias");
        }
        if (includeOutputWeight)
            tensorNames.Add("output.weight");
        if (extraTensorName is not null)
            tensorNames.Add(extraTensorName);

        var metadata = new List<(string Key, Action Write)>();
        void AddString(string k, string v) => metadata.Add((k, () => { WString(writer, k); writer.Write((uint)GgufValueType.String); WString(writer, v); }));
        void AddU32(string k, uint v) => metadata.Add((k, () => { WString(writer, k); writer.Write((uint)GgufValueType.Uint32); writer.Write(v); }));
        void AddF32(string k, float v) => metadata.Add((k, () => { WString(writer, k); writer.Write((uint)GgufValueType.Float32); writer.Write(v); }));
        void AddStringArray(string k, string[] values) => metadata.Add((k, () =>
        {
            WString(writer, k);
            writer.Write((uint)GgufValueType.Array);
            writer.Write((uint)GgufValueType.String);
            writer.Write((ulong)values.Length);
            foreach (var v in values) WString(writer, v);
        }
        ));
        void AddIntArray(string k, int[] values) => metadata.Add((k, () =>
        {
            WString(writer, k);
            writer.Write((uint)GgufValueType.Array);
            writer.Write((uint)GgufValueType.Int32);
            writer.Write((ulong)values.Length);
            foreach (var v in values) writer.Write(v);
        }
        ));
        void AddFloatArray(string k, float[] values) => metadata.Add((k, () =>
        {
            WString(writer, k);
            writer.Write((uint)GgufValueType.Array);
            writer.Write((uint)GgufValueType.Float32);
            writer.Write((ulong)values.Length);
            foreach (var v in values) writer.Write(v);
        }
        ));

        AddString("general.architecture", architecture);
        AddU32($"{architecture}.embedding_length", 8);
        AddU32($"{architecture}.block_count", 1);
        AddU32($"{architecture}.attention.head_count", 2);
        AddU32($"{architecture}.attention.head_count_kv", 2);
        AddU32($"{architecture}.feed_forward_length", 16);
        AddU32($"{architecture}.context_length", 32);
        AddF32($"{architecture}.attention.layer_norm_rms_epsilon", 1e-6f);
        AddF32($"{architecture}.rope.freq_base", 10000f);
        if (tokenizerModel is not null)
            AddString("tokenizer.ggml.model", tokenizerModel);
        if (tokenizerPre is not null)
            AddString("tokenizer.ggml.pre", tokenizerPre);
        if (tokenizerTokens is not null)
            AddStringArray("tokenizer.ggml.tokens", tokenizerTokens);
        if (tokenizerScores is not null)
            AddFloatArray("tokenizer.ggml.scores", tokenizerScores);
        if (tokenizerMerges is not null)
            AddStringArray("tokenizer.ggml.merges", tokenizerMerges);
        if (tokenizerTokenTypes is not null)
            AddIntArray("tokenizer.ggml.token_type", tokenizerTokenTypes);
        if (bosTokenId is not null) AddU32("tokenizer.ggml.bos_token_id", (uint)bosTokenId.Value);
        if (eosTokenId is not null) AddU32("tokenizer.ggml.eos_token_id", (uint)eosTokenId.Value);
        if (unkTokenId is not null) AddU32("tokenizer.ggml.unknown_token_id", (uint)unkTokenId.Value);
        if (padTokenId is not null) AddU32("tokenizer.ggml.padding_token_id", (uint)padTokenId.Value);
        if (chatTemplate is not null) AddString("tokenizer.chat_template", chatTemplate);
        if (extraMetadataKey is not null && extraMetadataFloat is not null)
            AddF32(extraMetadataKey, extraMetadataFloat.Value);
        if (extraMetadataKey is not null && extraMetadataString is not null)
            AddString(extraMetadataKey, extraMetadataString);
        if (extraMetadataKey is not null && extraMetadataUInt is not null)
            AddU32(extraMetadataKey, extraMetadataUInt.Value);

        if (omitMetadataKey is not null)
            metadata = metadata.Where(m => !string.Equals(m.Key, omitMetadataKey, StringComparison.Ordinal)).ToList();

        writer.Write((ulong)tensorNames.Count);
        writer.Write((ulong)metadata.Count);
        foreach (var (_, write) in metadata)
            write();

        var tensorBytes = new List<byte[]>();
        ulong offset = 0;
        foreach (var name in tensorNames)
        {
            var (dims, bytes, type) = TensorSpec(name, outputTensorType, tensorType);
            WString(writer, name);
            writer.Write((uint)dims.Length);
            foreach (var d in dims) writer.Write(d);
            writer.Write((uint)type);
            writer.Write(offset);
            tensorBytes.Add(bytes);
            offset += (ulong)bytes.Length;
        }

        var dataStart = GgufReader.AlignUp((ulong)stream.Position, 32);
        while ((ulong)stream.Position < dataStart) writer.Write((byte)0);
        foreach (var bytes in tensorBytes)
            writer.Write(bytes);
    }

    static (ulong[] Dims, byte[] Bytes, GgmlType Type) TensorSpec(string name, GgmlType outputTensorType, GgmlType? tensorType = null)
    {
        if (tensorType.HasValue)
        {
            var (dims, count) = TensorShape(name);
            return (dims, BytesForType(count, tensorType.Value), tensorType.Value);
        }

        if (string.Equals(name, "token_embd.weight", StringComparison.Ordinal))
            return ([8ul, 16ul], BytesF32(16 * 8), GgmlType.F32);
        if (string.Equals(name, "output_norm.weight", StringComparison.Ordinal))
            return ([8ul], BytesF32(8), outputTensorType == GgmlType.F32 ? GgmlType.F32 : outputTensorType);
        if (string.Equals(name, "output.weight", StringComparison.Ordinal))
            return ([8ul, 16ul], BytesF32(16 * 8), GgmlType.F32);
        if (name.EndsWith("attn_norm.weight", StringComparison.Ordinal) || name.EndsWith("ffn_norm.weight", StringComparison.Ordinal))
            return ([8ul], BytesF32(8), GgmlType.F32);
        if (name.EndsWith("attn_q.weight", StringComparison.Ordinal) || name.EndsWith("attn_k.weight", StringComparison.Ordinal)
            || name.EndsWith("attn_v.weight", StringComparison.Ordinal) || name.EndsWith("attn_output.weight", StringComparison.Ordinal))
            return ([8ul, 8ul], BytesF32(8 * 8), GgmlType.F32);
        if (name.EndsWith("attn_q.bias", StringComparison.Ordinal) || name.EndsWith("attn_k.bias", StringComparison.Ordinal) || name.EndsWith("attn_v.bias", StringComparison.Ordinal))
            return ([8ul], BytesF32(8), GgmlType.F32);
        if (name.EndsWith("ffn_gate.weight", StringComparison.Ordinal) || name.EndsWith("ffn_up.weight", StringComparison.Ordinal))
            return ([8ul, 16ul], BytesF32(16 * 8), GgmlType.F32);
        if (name.EndsWith("ffn_down.weight", StringComparison.Ordinal))
            return ([16ul, 8ul], BytesF32(16 * 8), GgmlType.F32);

        // Unknown extra tensor: give it a valid F32 payload so type check passes and name check fails.
        return ([8ul], BytesF32(8), GgmlType.F32);
    }

    static (ulong[] Dims, int Count) TensorShape(string name)
    {
        if (string.Equals(name, "token_embd.weight", StringComparison.Ordinal) || string.Equals(name, "output.weight", StringComparison.Ordinal))
            return ([8ul, 16ul], 16 * 8);
        if (string.Equals(name, "output_norm.weight", StringComparison.Ordinal)
            || name.EndsWith("attn_norm.weight", StringComparison.Ordinal)
            || name.EndsWith("ffn_norm.weight", StringComparison.Ordinal)
            || name.EndsWith("attn_q.bias", StringComparison.Ordinal)
            || name.EndsWith("attn_k.bias", StringComparison.Ordinal)
            || name.EndsWith("attn_v.bias", StringComparison.Ordinal))
            return ([8ul], 8);
        if (name.EndsWith("attn_q.weight", StringComparison.Ordinal) || name.EndsWith("attn_k.weight", StringComparison.Ordinal)
            || name.EndsWith("attn_v.weight", StringComparison.Ordinal) || name.EndsWith("attn_output.weight", StringComparison.Ordinal))
            return ([8ul, 8ul], 8 * 8);
        if (name.EndsWith("ffn_gate.weight", StringComparison.Ordinal) || name.EndsWith("ffn_up.weight", StringComparison.Ordinal))
            return ([8ul, 16ul], 16 * 8);
        if (name.EndsWith("ffn_down.weight", StringComparison.Ordinal))
            return ([16ul, 8ul], 16 * 8);
        return ([8ul], 8);
    }

    static byte[] BytesForType(int count, GgmlType type)
    {
        return type switch
        {
            GgmlType.F32 => BytesF32(count),
            GgmlType.F16 => BytesF16(count),
            GgmlType.BF16 => BytesBF16(count),
            GgmlType.Q8_0 => BytesQ8_0(count),
            GgmlType.Q5_0 => BytesQ5_0(count),
            GgmlType.Q4_0 => BytesQ4_0(count),
            GgmlType.Q4_K => BytesQ4_K(count),
            GgmlType.Q6_K => BytesQ6_K(count),
            _ => BytesF32(count)
        };
    }

    static void WString(BinaryWriter writer, string value)
    {
        var bytes = System.Text.Encoding.UTF8.GetBytes(value);
        writer.Write((ulong)bytes.Length);
        writer.Write(bytes);
    }

    static byte[] BytesF32(int count)
    {
        var bytes = new byte[count * 4];
        for (int i = 0; i < count; i++)
            BitConverter.GetBytes((float)i).CopyTo(bytes, i * 4);
        return bytes;
    }

    static byte[] BytesF16(int count)
    {
        var bytes = new byte[count * 2];
        for (int i = 0; i < count; i++)
            BitConverter.GetBytes((Half)(float)(i % 8)).CopyTo(bytes, i * 2);
        return bytes;
    }

    static byte[] BytesBF16(int count)
    {
        var bytes = new byte[count * 2];
        for (int i = 0; i < count; i++)
        {
            ushort bits = (ushort)(BitConverter.SingleToUInt32Bits((float)(i % 8)) >> 16);
            BitConverter.GetBytes(bits).CopyTo(bytes, i * 2);
        }
        return bytes;
    }

    static byte[] BytesQ8_0(int count)
    {
        const int block = 32;
        int blocks = count / block;
        var bytes = new byte[blocks * 34];
        for (int b = 0; b < blocks; b++)
        {
            // scale = 1.0f as f16
            BitConverter.GetBytes((Half)1.0f).CopyTo(bytes, b * 34);
            for (int j = 0; j < block; j++)
                bytes[b * 34 + 2 + j] = (byte)(sbyte)(j % 8);
        }
        return bytes;
    }

    static byte[] BytesQ5_0(int count)
    {
        const int block = 32;
        int blocks = count / block;
        var bytes = new byte[blocks * 22];
        for (int b = 0; b < blocks; b++)
        {
            BitConverter.GetBytes((Half)1.0f).CopyTo(bytes, b * 22);
            // qh = 0, qs = zeros
        }
        return bytes;
    }

    static byte[] BytesQ4_0(int count)
    {
        const int block = 32;
        int blocks = count / block;
        var bytes = new byte[blocks * 18];
        for (int b = 0; b < blocks; b++)
        {
            BitConverter.GetBytes((Half)1.0f).CopyTo(bytes, b * 18);
            for (int j = 0; j < 16; j++)
                bytes[b * 18 + 2 + j] = 0x88; // 0,0 nibbles => -8,-8 scaled
        }
        return bytes;
    }

    static byte[] BytesQ4_K(int count)
    {
        const int block = 256;
        int blocks = count / block;
        var bytes = new byte[blocks * 144];
        for (int b = 0; b < blocks; b++)
        {
            int off = b * 144;
            BitConverter.GetBytes((Half)1.0f).CopyTo(bytes, off); // d
            BitConverter.GetBytes((Half)0.0f).CopyTo(bytes, off + 2); // dmin
            // scales/mins: set simple valid values
            for (int i = 0; i < 12; i++) bytes[off + 4 + i] = 1;
            // qs left as zeros
        }
        return bytes;
    }

    static byte[] BytesQ6_K(int count)
    {
        const int block = 256;
        int blocks = count / block;
        var bytes = new byte[blocks * 210];
        for (int b = 0; b < blocks; b++)
        {
            int off = b * 210;
            // ql/qh/scales zeros, d=1.0f
            BitConverter.GetBytes((Half)1.0f).CopyTo(bytes, off + 208);
            for (int i = 0; i < 16; i++) bytes[off + 192 + i] = 1;
        }
        return bytes;
    }
}
