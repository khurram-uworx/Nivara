using Nivara.AI;
using Nivara.Silk;
using NUnit.Framework;

namespace Nivara.Tests.AI;

public sealed class LocalSilkChatLoaderTests
{
    static readonly string RepoRoot = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", ".."));
    static readonly string QwenHfDir = Path.Combine(RepoRoot, "samples", "data", "qwen2.5-0.5b-instruct");
    static readonly string QwenGgufPath = @"C:\Users\khurram\.cache\huggingface\hub\models--Qwen--Qwen2.5-0.5B-Instruct-GGUF\snapshots\9217f5db79a29953eb74d5343926648285ec7e67\qwen2.5-0.5b-instruct-q4_k_m.gguf";
    static readonly string NegativeGgufPath = @"C:\Users\khurram\.cache\huggingface\hub\models--plasmova--Superintelligence-1-GGUF\snapshots\4d083ae48965e014b7b140615ef62cb32f1201ad\Superintelligence-1-Q4_K_M.gguf";
    static readonly string MistralGgufPath = @"D:\models\TheBloke--Mistral-7B-Instruct-v0.1-GGUF\mistral-7b-instruct-v0.1.Q4_K_M.gguf";

    static bool HasQwenHfTokenizerFiles()
        => Directory.Exists(QwenHfDir)
            && File.Exists(Path.Combine(QwenHfDir, "vocab.json"))
            && File.Exists(Path.Combine(QwenHfDir, "merges.txt"));

    static bool HasQwenHfModelDir()
        => HasQwenHfTokenizerFiles()
            && File.Exists(Path.Combine(QwenHfDir, "config.json"))
            && File.Exists(Path.Combine(QwenHfDir, "model.safetensors"));

    [Test]
    public void Resolve_AutoQwen2_ReturnsQwenAndValidatesTokens()
    {
        var spec = MakeSpec("qwen2");
        var tokenizer = LoadQwenTokenizerOrIgnore();

        var kind = LocalChatTemplateResolver.Resolve(spec, "auto", "<|im_start|>system\n{{content}}<|im_end|>", tokenizer);

        Assert.That(kind, Is.EqualTo(LocalChatTemplateKind.Qwen));
    }

    [Test]
    public void Resolve_AutoLlama_ReturnsLlama()
    {
        var spec = MakeSpec("llama");
        var tokenizer = LoadQwenTokenizerOrIgnore(); // has ChatML tokens

        var kind = LocalChatTemplateResolver.Resolve(spec, "auto", "<|im_start|>{% for m in messages %}{{m}}{% endfor %}<|im_end|>", tokenizer);

        Assert.That(kind, Is.EqualTo(LocalChatTemplateKind.Llama));
    }

    [Test]
    public void Resolve_ExplicitOverride_UnknownValue_FailsLoudly()
    {
        var spec = MakeSpec("qwen2");
        var tokenizer = LoadQwenTokenizerOrIgnore();

        var ex = Assert.Throws<NotSupportedException>(() =>
            LocalChatTemplateResolver.Resolve(spec, "gemma", "<|im_start|>x<|im_end|>", tokenizer));

        Assert.That(ex!.Message, Does.Contain("Unsupported chat template 'gemma'"));
    }

    [Test]
    public void Resolve_AutoWithNonChatMlTemplate_FailsLoudly()
    {
        var spec = MakeSpec("llama");
        var tokenizer = LoadQwenTokenizerOrIgnore();

        var ex = Assert.Throws<NotSupportedException>(() =>
            LocalChatTemplateResolver.Resolve(spec, "auto", "[INST] {{ prompt }} [/INST]", tokenizer));

        Assert.That(ex!.Message, Does.Contain("auto-detect").IgnoreCase.Or.Contain("not supported").IgnoreCase);
    }

    [Test]
    public void Resolve_GemmaTemplateMarkers_FailLoudly()
    {
        var spec = MakeSpec("qwen2");
        var tokenizer = LoadQwenTokenizerOrIgnore();

        var ex = Assert.Throws<NotSupportedException>(() =>
            LocalChatTemplateResolver.Resolve(spec, "qwen", "<start_of_turn>user\nhi<end_of_turn>", tokenizer));

        Assert.That(ex!.Message, Does.Contain("Gemma").IgnoreCase);
    }

    [Test]
    public void Probe_NegativeWitnessSuperintelligence_FailsWithCapabilityDiagnostics()
    {
        if (!File.Exists(NegativeGgufPath))
            Assert.Ignore($"Negative GGUF witness not present: {NegativeGgufPath}");

        var ex = Assert.Throws<NotSupportedException>(() => GgufModelProbe.Probe(NegativeGgufPath));

        Assert.That(ex!.Message, Does.Contain("superintelligence").IgnoreCase);
        Assert.That(ex.Message, Does.Contain("Capability gate failures").IgnoreCase);
    }

    [Test]
    public void Probe_Qwen25GgufWitness_ReturnsSupportedSpec()
    {
        if (!File.Exists(QwenGgufPath))
            Assert.Ignore($"Qwen GGUF witness not present: {QwenGgufPath}");

        var spec = GgufModelProbe.Probe(QwenGgufPath);

        Assert.That(spec.Architecture, Is.EqualTo("qwen2"));
        Assert.That(spec.SourceKind, Is.EqualTo(LocalModelSourceKind.Gguf));
        Assert.That(spec.HiddenSize, Is.EqualTo(896));
        Assert.That(spec.NumHiddenLayers, Is.EqualTo(24));
        Assert.That(spec.NumAttentionHeads, Is.EqualTo(14));
        Assert.That(spec.NumKeyValueHeads, Is.EqualTo(2));
        Assert.That(spec.VocabSize, Is.EqualTo(151936));
    }

    [Test]
    public void Probe_Qwen25HfDir_AcceptsInactiveSlidingWindow()
    {
        if (!HasQwenHfModelDir())
            Assert.Ignore($"Qwen HF model dir not present: {QwenHfDir}");

        var spec = GgufModelProbe.Probe(QwenHfDir);

        Assert.That(spec.Architecture, Is.EqualTo("qwen2"));
        Assert.That(spec.SourceKind, Is.EqualTo(LocalModelSourceKind.HfDirectory));
        Assert.That(spec.MaxPositionEmbeddings, Is.EqualTo(32768));
    }

    [Test]
    public void Load_GgufWithoutTokenizerPath_MissingEmbeddedTokenizerMetadata_FailsLoudly()
    {
        var dir = Path.Combine(Path.GetTempPath(), "nivara-loader-test-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        try
        {
            var path = Path.Combine(dir, "model.gguf");
            WriteMinimalGgufMissingTokenizerMetadata(path);

            var ex = Assert.Throws<NotSupportedException>(() => LocalSilkChatLoader.Load(new LocalSilkChatLoadOptions
            {
                ModelPath = path,
                TokenizerPath = null
            }));

            Assert.That(ex!.Message, Does.Contain("embedded tokenizer").IgnoreCase);
            Assert.That(ex.Message, Does.Contain("--tokenizer").IgnoreCase);
        }
        finally
        {
            try { Directory.Delete(dir, recursive: true); } catch { }
        }
    }

    [Test]
    public void Load_GgufWithMissingTokenizerFiles_FailsLoudly()
    {
        if (!File.Exists(QwenGgufPath))
            Assert.Ignore($"Qwen GGUF witness not present: {QwenGgufPath}");

        string dir = Path.Combine(Path.GetTempPath(), "nivara-loader-test-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        try
        {
            // tokenizer.json exists but is not a valid BPE tokenizer.json; vocab/merges are also missing.
            File.WriteAllText(Path.Combine(dir, "tokenizer.json"), "{}");

            var ex = Assert.Throws<InvalidOperationException>(() => LocalSilkChatLoader.Load(new LocalSilkChatLoadOptions
            {
                ModelPath = QwenGgufPath,
                TokenizerPath = dir
            }));

            Assert.That(ex!.Message, Does.Contain("tokenizer.json").IgnoreCase);
        }
        finally
        {
            try { Directory.Delete(dir, recursive: true); } catch { }
        }
    }

    [Test]
    public void Load_RequireSilkFalse_FailsLoudly()
    {
        if (!HasQwenHfModelDir())
            Assert.Ignore($"Qwen HF model dir not present: {QwenHfDir}");

        var ex = Assert.Throws<NotSupportedException>(() => LocalSilkChatLoader.Load(new LocalSilkChatLoadOptions
        {
            ModelPath = QwenHfDir,
            RequireSilk = false
        }));

        Assert.That(ex!.Message, Does.Contain("Silk-only").IgnoreCase);
        Assert.That(ex.Message, Does.Contain("No silent").IgnoreCase.Or.Contain("CPU chat is deferred").IgnoreCase);
    }

    [Test]
    public void Load_GgufWithInvalidTemplateOverride_FailsLoudly()
    {
        if (!File.Exists(QwenGgufPath))
            Assert.Ignore($"Qwen GGUF witness not present: {QwenGgufPath}");
        if (!HasQwenHfTokenizerFiles())
            Assert.Ignore($"Qwen HF tokenizer files not present: {QwenHfDir}");

        var ex = Assert.Throws<NotSupportedException>(() => LocalSilkChatLoader.Load(new LocalSilkChatLoadOptions
        {
            ModelPath = QwenGgufPath,
            TokenizerPath = QwenHfDir,
            Template = "gemma"
        }));

        Assert.That(ex!.Message, Does.Contain("Unsupported chat template").IgnoreCase);
    }

    [Test]
    [Category("Gpu")]
    public void Load_QwenGgufWithTokenizerDir_ReturnsRunnableSilkBundle()
    {
        if (!File.Exists(QwenGgufPath))
            Assert.Ignore($"Qwen GGUF witness not present: {QwenGgufPath}");
        if (!HasQwenHfTokenizerFiles())
            Assert.Ignore($"Qwen HF tokenizer files not present: {QwenHfDir}");
        try { using var probe = new SilkRuntime(); }
        catch (Exception ex) { Assert.Ignore($"SilkRuntime unavailable; skipping. {ex.GetType().Name}: {ex.Message}"); }

        using var bundle = LocalSilkChatLoader.Load(new LocalSilkChatLoadOptions
        {
            ModelPath = QwenGgufPath,
            TokenizerPath = QwenHfDir,
            Template = "auto"
        });

        Assert.That(bundle.TemplateKind, Is.EqualTo(LocalChatTemplateKind.Qwen));
        Assert.That(bundle.StopTokenIds, Does.Contain(151645));
        Assert.That(bundle.DeviceDescription, Is.Not.Empty);

        var prompt = bundle.RenderPrompt([new Microsoft.Extensions.AI.ChatMessage(Microsoft.Extensions.AI.ChatRole.User, "Say hi.")], addGenerationPrompt: true);
        var ids = bundle.EncodePrompt(prompt);
        Assert.That(ids.Count, Is.GreaterThan(0));

        bundle.ResetCache();
        var logits = bundle.Prefill(ids.ToArray());
        Assert.That(logits.Length, Is.EqualTo(bundle.VocabSize));
    }

    [Test]
    [Category("Gpu")]
    public void Load_QwenGgufWithoutTokenizerPath_EmbeddedTokenizer_ReturnsRunnableSilkBundle()
    {
        if (!File.Exists(QwenGgufPath))
            Assert.Ignore($"Qwen GGUF not found: {QwenGgufPath}");
        try { using var probe = new SilkRuntime(); }
        catch (Exception ex) { Assert.Ignore($"SilkRuntime unavailable; skipping. {ex.GetType().Name}: {ex.Message}"); }

        using var bundle = LocalSilkChatLoader.Load(new LocalSilkChatLoadOptions
        {
            ModelPath = QwenGgufPath,
            Template = "auto"
        });

        Assert.That(bundle.Spec.SourceKind, Is.EqualTo(LocalModelSourceKind.Gguf));
        Assert.That(bundle.Spec.EmbeddedTokenizer.IsSupported, Is.True);
        Assert.That(bundle.TemplateKind, Is.EqualTo(LocalChatTemplateKind.Qwen));
        bundle.ResetCache();
        var promptIds = bundle.EncodePrompt(bundle.RenderPrompt([new Microsoft.Extensions.AI.ChatMessage(Microsoft.Extensions.AI.ChatRole.User, "Reply with one word: hello.")], true));
        var argmax = bundle.PrefillArgmax(promptIds.ToArray());
        Assert.That(argmax, Is.Not.Null);
    }

    [Test]
    [Category("Gpu")]
    public void Load_MistralGgufWithoutTokenizerPath_EmbeddedTokenizer_ReturnsRunnableSilkBundle()
    {
        if (!File.Exists(MistralGgufPath))
            Assert.Ignore($"Mistral GGUF not found: {MistralGgufPath}");
        try { using var probe = new SilkRuntime(); }
        catch (Exception ex) { Assert.Ignore($"SilkRuntime unavailable; skipping. {ex.GetType().Name}: {ex.Message}"); }

        using var bundle = LocalSilkChatLoader.Load(new LocalSilkChatLoadOptions
        {
            ModelPath = MistralGgufPath,
            Template = "auto"
        });

        Assert.That(bundle.Spec.SourceKind, Is.EqualTo(LocalModelSourceKind.Gguf));
        Assert.That(bundle.Spec.EmbeddedTokenizer.IsSupported, Is.True);
        Assert.That(bundle.Spec.EmbeddedTokenizer.Kind, Is.EqualTo(GgufEmbeddedTokenizerKind.LlamaSentencePiece));
        Assert.That(bundle.TemplateKind, Is.EqualTo(LocalChatTemplateKind.Mistral));
        var promptIds = bundle.EncodePrompt(bundle.RenderPrompt([new Microsoft.Extensions.AI.ChatMessage(Microsoft.Extensions.AI.ChatRole.User, "Hello")], true));
        var argmax = bundle.PrefillArgmax(promptIds.ToArray());
        Assert.That(argmax, Is.Not.Null);
    }

    [Test]
    [Category("Gpu")]
    public void Load_QwenHfDir_ReturnsRunnableSilkBundle()
    {
        if (!HasQwenHfModelDir())
            Assert.Ignore($"Qwen HF model dir not present: {QwenHfDir}");
        try { using var probe = new SilkRuntime(); }
        catch (Exception ex) { Assert.Ignore($"SilkRuntime unavailable; skipping. {ex.GetType().Name}: {ex.Message}"); }

        using var bundle = LocalSilkChatLoader.Load(new LocalSilkChatLoadOptions
        {
            ModelPath = QwenHfDir,
            Template = "auto"
        });

        Assert.That(bundle.Spec.SourceKind, Is.EqualTo(LocalModelSourceKind.HfDirectory));
        Assert.That(bundle.TemplateKind, Is.EqualTo(LocalChatTemplateKind.Qwen));
        bundle.ResetCache();
        var promptIds = bundle.EncodePrompt(bundle.RenderPrompt([new Microsoft.Extensions.AI.ChatMessage(Microsoft.Extensions.AI.ChatRole.User, "Hi")], true));
        var argmax = bundle.PrefillArgmax(promptIds.ToArray());
        Assert.That(argmax, Is.Not.Null);
    }

    static Gpt2BpeTokenizer LoadQwenTokenizerOrIgnore()
    {
        if (!HasQwenHfTokenizerFiles())
            Assert.Ignore($"Qwen HF tokenizer files not present: {QwenHfDir}");

        string vocab = Path.Combine(QwenHfDir, "vocab.json");
        string merges = Path.Combine(QwenHfDir, "merges.txt");
        string tokenizerJson = Path.Combine(QwenHfDir, "tokenizer.json");
        return new Gpt2BpeTokenizer(vocab, merges, tokenizerJsonPath: File.Exists(tokenizerJson) ? tokenizerJson : null);
    }

    static LocalLlamaModelSpec MakeSpec(string architecture) => new(
        SourceKind: LocalModelSourceKind.HfDirectory,
        SourcePath: "fake",
        Architecture: architecture,
        HiddenSize: 8,
        NumHiddenLayers: 1,
        NumAttentionHeads: 2,
        NumKeyValueHeads: 2,
        IntermediateSize: 16,
        VocabSize: 32,
        MaxPositionEmbeddings: 32,
        RmsNormEps: 1e-6f,
        RopeTheta: 10000f,
        TieWordEmbeddings: true,
        AttentionBias: false,
        BosTokenId: 1,
        EosTokenId: 2,
        PadTokenId: 2,
        TokenizerHint: "test",
        TensorNames: [],
        DetectedCapabilities: ["llama-family-baseline"]);

    static void WriteMinimalGgufMissingTokenizerMetadata(string path)
    {
        // Valid qwen2 model shape, but tokenizer metadata is intentionally missing tokens/merges/pre.
        using var stream = File.Create(path);
        using var writer = new BinaryWriter(stream, System.Text.Encoding.UTF8, leaveOpen: false);
        writer.Write(0x46554747u);
        writer.Write(3u);

        var tensorNames = new List<string>
        {
            "token_embd.weight", "blk.0.attn_norm.weight", "blk.0.ffn_norm.weight",
            "blk.0.attn_q.weight", "blk.0.attn_k.weight", "blk.0.attn_v.weight", "blk.0.attn_output.weight",
            "blk.0.attn_q.bias", "blk.0.attn_k.bias", "blk.0.attn_v.bias",
            "blk.0.ffn_gate.weight", "blk.0.ffn_up.weight", "blk.0.ffn_down.weight", "output_norm.weight"
        };

        var metadata = new List<Action>();
        void AddString(string k, string v) { metadata.Add(() => { WString(writer, k); writer.Write((uint)GgufValueType.String); WString(writer, v); }); }
        void AddU32(string k, uint v) { metadata.Add(() => { WString(writer, k); writer.Write((uint)GgufValueType.Uint32); writer.Write(v); }); }
        void AddF32(string k, float v) { metadata.Add(() => { WString(writer, k); writer.Write((uint)GgufValueType.Float32); writer.Write(v); }); }

        AddString("general.architecture", "qwen2");
        AddU32("qwen2.embedding_length", 8);
        AddU32("qwen2.block_count", 1);
        AddU32("qwen2.attention.head_count", 2);
        AddU32("qwen2.attention.head_count_kv", 2);
        AddU32("qwen2.feed_forward_length", 16);
        AddU32("qwen2.context_length", 32);
        AddF32("qwen2.attention.layer_norm_rms_epsilon", 1e-6f);
        AddF32("qwen2.rope.freq_base", 10000f);
        AddString("tokenizer.ggml.model", "gpt2");

        writer.Write((ulong)tensorNames.Count);
        writer.Write((ulong)metadata.Count);
        foreach (var write in metadata) write();

        ulong offset = 0;
        var bytes = new List<byte[]>();
        foreach (var name in tensorNames)
        {
            var (dims, data) = TensorSpec(name);
            WString(writer, name);
            writer.Write((uint)dims.Length);
            foreach (var d in dims) writer.Write(d);
            writer.Write((uint)GgmlType.F32);
            writer.Write(offset);
            bytes.Add(data);
            offset += (ulong)data.Length;
        }

        var dataStart = GgufReader.AlignUp((ulong)stream.Position, 32);
        while ((ulong)stream.Position < dataStart) writer.Write((byte)0);
        foreach (var b in bytes) writer.Write(b);
    }

    static (ulong[] Dims, byte[] Bytes) TensorSpec(string name)
    {
        if (string.Equals(name, "token_embd.weight", StringComparison.Ordinal)) return ([8ul, 16ul], BytesF32(16 * 8));
        if (string.Equals(name, "output_norm.weight", StringComparison.Ordinal)) return ([8ul], BytesF32(8));
        if (name.EndsWith("attn_norm.weight", StringComparison.Ordinal) || name.EndsWith("ffn_norm.weight", StringComparison.Ordinal)) return ([8ul], BytesF32(8));
        if (name.EndsWith("attn_q.weight", StringComparison.Ordinal) || name.EndsWith("attn_k.weight", StringComparison.Ordinal) || name.EndsWith("attn_v.weight", StringComparison.Ordinal) || name.EndsWith("attn_output.weight", StringComparison.Ordinal)) return ([8ul, 8ul], BytesF32(8 * 8));
        if (name.EndsWith("attn_q.bias", StringComparison.Ordinal) || name.EndsWith("attn_k.bias", StringComparison.Ordinal) || name.EndsWith("attn_v.bias", StringComparison.Ordinal)) return ([8ul], BytesF32(8));
        if (name.EndsWith("ffn_gate.weight", StringComparison.Ordinal) || name.EndsWith("ffn_up.weight", StringComparison.Ordinal)) return ([8ul, 16ul], BytesF32(16 * 8));
        if (name.EndsWith("ffn_down.weight", StringComparison.Ordinal)) return ([16ul, 8ul], BytesF32(16 * 8));
        return ([8ul], BytesF32(8));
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
        for (int i = 0; i < count; i++) BitConverter.GetBytes((float)i).CopyTo(bytes, i * 4);
        return bytes;
    }
}
