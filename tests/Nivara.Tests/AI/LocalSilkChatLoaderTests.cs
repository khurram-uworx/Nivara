using Microsoft.Extensions.AI;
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
            LocalChatTemplateResolver.Resolve(spec, "mistral", "<|im_start|>x<|im_end|>", tokenizer));

        Assert.That(ex!.Message, Does.Contain("Unsupported chat template 'mistral'"));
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
    public void Load_GgufWithoutTokenizerPath_FailsLoudly()
    {
        if (!File.Exists(QwenGgufPath))
            Assert.Ignore($"Qwen GGUF witness not present: {QwenGgufPath}");

        var ex = Assert.Throws<ArgumentException>(() => LocalSilkChatLoader.Load(new LocalSilkChatLoadOptions
        {
            ModelPath = QwenGgufPath,
            TokenizerPath = null
        }));

        Assert.That(ex!.Message, Does.Contain("--tokenizer").IgnoreCase);
        Assert.That(ex.Message, Does.Contain("GGUF").IgnoreCase);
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
            File.WriteAllText(Path.Combine(dir, "tokenizer.json"), "{}"); // missing vocab/merges

            var ex = Assert.Throws<FileNotFoundException>(() => LocalSilkChatLoader.Load(new LocalSilkChatLoadOptions
            {
                ModelPath = QwenGgufPath,
                TokenizerPath = dir
            }));

            Assert.That(ex!.Message, Does.Contain("vocab.json").IgnoreCase);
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
}
