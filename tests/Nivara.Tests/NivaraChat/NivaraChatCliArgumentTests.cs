using NUnit.Framework;

namespace Nivara.Tests.NivaraChat;

/// <summary>
/// CLI contract tests for <c>samples/NivaraChat</c> (issue #924). The sample is invoked in an
/// empty temp working directory and we assert exit code + stderr message. These tests enforce the
/// samples principal: expose knobs, but fail loudly on wrong/unsupported selections (no silent
/// fallback/ignore).
/// </summary>
public class NivaraChatCliArgumentTests
{
    static readonly string DllPath = SampleCliProcess.ResolveDllPath("NivaraChat.dll");
    static readonly string CliWorkingDirectory = SampleCliProcess.CreateEmptyWorkingDirectory("nivara-nivarachat-cli-tests-");

    [OneTimeSetUp]
    public void TheSampleMustBeBuilt() => SampleCliProcess.AssertBuilt(DllPath);

    [OneTimeTearDown]
    public void RemoveCliWorkingDirectory() => SampleCliProcess.DeleteWorkingDirectory(CliWorkingDirectory);

    [Test]
    public void UnknownMode_Rejected() =>
        AssertRejected(Run("--nope"), "Unknown mode '--nope'");

    [Test]
    public void UnknownFlag_Rejected() =>
        AssertRejected(Run("--train", "--nope"), "Unknown option '--nope'");

    [Test]
    public void WrongKnobForMode_Rejected() =>
        AssertRejected(Run("--train", "--top-k", "5"), "not valid for mode --train");

    [Test]
    public void MissingOllama_ForHandoff_Rejected() =>
        AssertRejected(Run("--handoff", "--text", "hi"), "requires --ollama");

    [Test]
    public void MissingOllama_ForTools_Rejected() =>
        AssertRejected(Run("--tools", "--text", "hi"), "requires --ollama");

    [Test]
    public void MissingOllama_ForCritic_Rejected() =>
        AssertRejected(Run("--critic", "--text", "hi"), "requires --ollama");

    [Test]
    public void MissingOllama_ForOnlineLearning_Rejected() =>
        AssertRejected(Run("--online-learning"), "requires --ollama");

    [Test]
    public void MissingOllama_ForRagEval_Rejected() =>
        AssertRejected(Run("--rag-eval"), "requires --ollama");

    [Test]
    public void MissingOllama_ForIntent_Rejected() =>
        AssertRejected(Run("--intent", "--embedder", "minilm"), "requires --ollama");

    [Test]
    public void MissingOllama_ForRagSpace_Rejected() =>
        AssertRejected(Run("--rag-space", "--text", "hi"), "requires --ollama");

    [Test]
    public void RagSpace_StoreInMemory_PassesValidation()
    {
        var result = Run("--rag-space", "--ollama", "--store", "inmemory", "--docs-dir", "nope", "--embedder", "minilm");
        AssertPassedValidation(result);
    }

    [Test]
    public void MissingEmbedder_ForEmbed_Rejected() =>
        AssertRejected(Run("--embed"), "Missing required --embedder");

    [Test]
    public void MissingEmbedder_ForIntent_Rejected() =>
        AssertRejected(Run("--intent", "--ollama"), "Missing required --embedder");

    [Test]
    public void InvalidStore_Rejected() =>
        AssertRejected(Run("--rag", "--store", "bad"), "Invalid value 'bad' for --store");

    [Test]
    public void InvalidTopK_Rejected() =>
        AssertRejected(Run("--rag", "--top-k", "0"), "Invalid value '0' for --top-k");

    [Test]
    public void InvalidThreshold_Rejected() =>
        AssertRejected(Run("--handoff", "--ollama", "--threshold", "2"), "Invalid value '2' for --threshold");

    [Test]
    public void ConflictingRebuildAndNoCache_Rejected() =>
        AssertRejected(Run("--rag", "--rebuild", "--no-cache"), "cannot be used together");

    [Test]
    public void Help_PrintsUsage_ExitZero()
    {
        var result = Run("--help");
        Assert.Multiple(() =>
        {
            Assert.That(result.ExitCode, Is.EqualTo(0), $"Expected exit code 0. stderr:{Environment.NewLine}{result.StdErr}");
            Assert.That(result.StdOut, Does.Contain("Usage: NivaraChat"));
        });
    }

    [Test]
    public void Train_WithValidArgs_PassesValidation()
    {
        var result = Run("--train");
        AssertPassedValidation(result);
    }

    [Test]
    public void Rag_WithValidArgs_PassesValidation()
    {
        var result = Run("--rag", "--docs-dir", "nope", "--top-k", "3", "--store", "frame");
        AssertPassedValidation(result);
    }

    [Test]
    public void Smollm_UnknownOption_Rejected()
    {
        var result = Run("--smollm", "plain", "--nope");
        Assert.Multiple(() =>
        {
            Assert.That(result.ExitCode, Is.EqualTo(1), $"Expected exit code 1. stdout:{Environment.NewLine}{result.StdOut}{Environment.NewLine}stderr:{Environment.NewLine}{result.StdErr}");
            Assert.That(result.StdErr, Does.Contain("unknown option").IgnoreCase);
        });
    }

    [Test]
    public void Qwen_UnknownOption_Rejected()
    {
        var result = Run("--qwen", "plain", "--nope");
        Assert.Multiple(() =>
        {
            Assert.That(result.ExitCode, Is.EqualTo(1), $"Expected exit code 1. stdout:{Environment.NewLine}{result.StdOut}{Environment.NewLine}stderr:{Environment.NewLine}{result.StdErr}");
            Assert.That(result.StdErr, Does.Contain("unknown option").IgnoreCase);
        });
    }

    [Test]
    public void Smollm_Quantization_InvalidValue_Rejected() =>
        AssertRejected(Run("--smollm", "chat", "--silk", "--quantization", "nope"), "invalid value 'nope' for --quantization");

    [Test]
    public void Qwen_Quantization_InvalidValue_Rejected() =>
        AssertRejected(Run("--qwen", "plain", "--silk", "--quantization", "nope"), "invalid value 'nope' for --quantization");

    [Test]
    public void Smollm_Quantization_WithoutSilk_Rejected() =>
        AssertRejected(Run("--smollm", "chat", "--quantization", "int8"), "--quantization (non-none) requires --silk");

    [Test]
    public void Qwen_Quantization_WithoutSilk_Rejected() =>
        AssertRejected(Run("--qwen", "plain", "--quantization", "int8"), "--quantization (non-none) requires --silk");

    [Test]
    public void Smollm_Quantization_MissingValue_Rejected() =>
        AssertRejected(Run("--smollm", "chat", "--silk", "--quantization"), "missing value for --quantization");

    [Test]
    public void Qwen_Quantization_MissingValue_Rejected() =>
        AssertRejected(Run("--qwen", "plain", "--silk", "--quantization"), "missing value for --quantization");

    [Test]
    public void Smollm_Quantization_Int8_WithSilk_PassesValidation()
    {
        var result = Run("--smollm", "chat", "--silk", "--quantization", "int8", "--model-dir", "nope");
        AssertPassedValidation(result);
    }

    [Test]
    public void Qwen_Quantization_Int4_WithSilk_PassesValidation()
    {
        var result = Run("--qwen", "plain", "--silk", "--quantization", "int4", "--model-dir", "nope");
        AssertPassedValidation(result);
    }

    [Test]
    public void QwenWorklog_MergeAdapter_Rejected() =>
        AssertRejected(Run("--qwen", "worklog", "--merge-adapter", "x.nva"), "not supported with --qwen worklog");

    [Test]
    public void QwenWorklog_SamplingKnob_Rejected() =>
        AssertRejected(Run("--qwen", "worklog", "--temperature", "0.5"), "greedy/deterministic");

    [Test]
    public void QwenWorklog_ZeroMaxCases_Rejected() =>
        AssertRejected(Run("--qwen", "worklog", "--max-cases", "0"), "--max-cases must be >= 1");

    [Test]
    public void QwenWorklog_MaxCasesOnOtherSubMode_Rejected() =>
        AssertRejected(Run("--qwen", "plain", "--max-cases", "2"), "only valid for --qwen worklog");

    [Test]
    public void Readme_DocumentsWorklogShowcase()
    {
        var repoRoot = FindRepoRoot();
        var readme = File.ReadAllText(Path.Combine(repoRoot, "samples", "NivaraChat", "README.md"));
        Assert.Multiple(() =>
        {
            Assert.That(readme, Does.Contain("--qwen worklog"));
            Assert.That(readme, Does.Contain("samples/data/worklog/lora-adapter.nva"));
            Assert.That(readme, Does.Contain("7522dff145b59f7dbb0c8822c3ff457e69e4bcdba9c0d02fd9f2fbc315a9e2d6"));
        });
    }

    [Test]
    public void Readme_ContainsFailLoudlySections()
    {
        var repoRoot = FindRepoRoot();
        var readme = File.ReadAllText(Path.Combine(repoRoot, "samples", "NivaraChat", "README.md"));
        Assert.Multiple(() =>
        {
            Assert.That(readme, Does.Contain("## Philosophy / Overview"));
            Assert.That(readme, Does.Contain("## Argument validation"));
            Assert.That(readme, Does.Contain("no CPU fallback"));
            Assert.That(readme, Does.Contain("Mode/knob support"));
        });
    }

    static void AssertRejected(SampleCliResult result, string message)
    {
        Assert.Multiple(() =>
        {
            Assert.That(result.ExitCode, Is.EqualTo(1), $"Expected exit code 1. stdout:{Environment.NewLine}{result.StdOut}{Environment.NewLine}stderr:{Environment.NewLine}{result.StdErr}");
            Assert.That(result.StdErr, Does.Contain(message));
        });
    }

    [Test]
    public void Smollm_FlashDecode_InvalidValue_Rejected() =>
        AssertRejected(Run("--smollm", "chat", "--silk", "--flash-decode", "nope"), "invalid value 'nope' for --flash-decode");

    [Test]
    public void Qwen_FlashDecode_InvalidValue_Rejected() =>
        AssertRejected(Run("--qwen", "plain", "--silk", "--flash-decode", "nope"), "invalid value 'nope' for --flash-decode");

    [Test]
    public void Smollm_FlashDecode_MissingValue_Rejected() =>
        AssertRejected(Run("--smollm", "chat", "--silk", "--flash-decode"), "missing value for --flash-decode");

    [Test]
    public void Qwen_FlashDecode_MissingValue_Rejected() =>
        AssertRejected(Run("--qwen", "plain", "--silk", "--flash-decode"), "missing value for --flash-decode");

    [Test]
    public void Smollm_FlashDecode_WithoutSilk_Rejected() =>
        AssertRejected(Run("--smollm", "chat", "--flash-decode", "on"), "--flash-decode/--flash-decode-kv-chunk require --silk");

    [Test]
    public void Qwen_FlashDecode_WithoutSilk_Rejected() =>
        AssertRejected(Run("--qwen", "plain", "--flash-decode", "on"), "--flash-decode/--flash-decode-kv-chunk require --silk");

    [Test]
    public void Smollm_FlashDecodeKvChunk_WithoutSilk_Rejected() =>
        AssertRejected(Run("--smollm", "chat", "--flash-decode-kv-chunk", "128"), "--flash-decode/--flash-decode-kv-chunk require --silk");

    [Test]
    public void Qwen_FlashDecodeKvChunk_WithoutSilk_Rejected() =>
        AssertRejected(Run("--qwen", "plain", "--flash-decode-kv-chunk", "128"), "--flash-decode/--flash-decode-kv-chunk require --silk");

    [Test]
    public void Smollm_FlashDecodeKvChunk_RequiresExplicitFlashDecode_Rejected() =>
        AssertRejected(Run("--smollm", "chat", "--silk", "--flash-decode-kv-chunk", "128"), "requires --flash-decode on|off to be set explicitly");

    [Test]
    public void Qwen_FlashDecodeKvChunk_RequiresExplicitFlashDecode_Rejected() =>
        AssertRejected(Run("--qwen", "plain", "--silk", "--flash-decode-kv-chunk", "128"), "requires --flash-decode on|off to be set explicitly");

    [Test]
    public void Smollm_FlashDecodeKvChunk_SetWhileOff_Rejected() =>
        AssertRejected(Run("--smollm", "chat", "--silk", "--flash-decode", "off", "--flash-decode-kv-chunk", "128"), "was set but --flash-decode is off");

    [Test]
    public void Qwen_FlashDecodeKvChunk_SetWhileOff_Rejected() =>
        AssertRejected(Run("--qwen", "plain", "--silk", "--flash-decode", "off", "--flash-decode-kv-chunk", "128"), "was set but --flash-decode is off");

    [Test]
    public void Smollm_FlashDecodeKvChunk_InvalidValue_Rejected() =>
        AssertRejected(Run("--smollm", "chat", "--silk", "--flash-decode", "on", "--flash-decode-kv-chunk", "0"), "invalid value '0' for --flash-decode-kv-chunk");

    [Test]
    public void Qwen_FlashDecodeKvChunk_InvalidValue_Rejected() =>
        AssertRejected(Run("--qwen", "plain", "--silk", "--flash-decode", "on", "--flash-decode-kv-chunk", "abc"), "invalid value 'abc' for --flash-decode-kv-chunk");

    [Test]
    public void Smollm_FlashDecodeOn_WithSilk_PassesValidation()
    {
        var result = Run("--smollm", "chat", "--silk", "--flash-decode", "on", "--flash-decode-kv-chunk", "128", "--model-dir", "nope");
        AssertPassedValidation(result);
    }

    [Test]
    public void Qwen_FlashDecodeOn_WithSilk_PassesValidation()
    {
        var result = Run("--qwen", "plain", "--silk", "--flash-decode", "on", "--flash-decode-kv-chunk", "128", "--model-dir", "nope");
        AssertPassedValidation(result);
    }

    [Test]
    public void Smollm_Precision_InvalidValue_Rejected() =>
        AssertRejected(Run("--smollm", "chat", "--precision", "nope"), "invalid value 'nope' for --precision");

    [Test]
    public void Qwen_Precision_InvalidValue_Rejected() =>
        AssertRejected(Run("--qwen", "plain", "--precision", "nope"), "invalid value 'nope' for --precision");

    [Test]
    public void Smollm_Precision_MissingValue_Rejected() =>
        AssertRejected(Run("--smollm", "chat", "--precision"), "missing value for --precision");

    [Test]
    public void Qwen_Precision_MissingValue_Rejected() =>
        AssertRejected(Run("--qwen", "plain", "--precision"), "missing value for --precision");

    [Test]
    public void Smollm_Precision_F32_PassesValidation()
    {
        var result = Run("--smollm", "chat", "--precision", "f32", "--model-dir", "nope");
        AssertPassedValidation(result);
    }

    [Test]
    public void Smollm_Precision_Native_PassesValidation()
    {
        var result = Run("--smollm", "chat", "--precision", "native", "--model-dir", "nope");
        AssertPassedValidation(result);
    }

    [Test]
    public void Smollm_Precision_Bf16_PassesValidation()
    {
        var result = Run("--smollm", "chat", "--precision", "bf16", "--model-dir", "nope");
        AssertPassedValidation(result);
    }

    [Test]
    public void Smollm_Precision_Fp16_Cpu_Rejected() =>
        AssertRejected(Run("--smollm", "chat", "--precision", "fp16"), "fp16 (Half) is not supported for SmolLM generation");

    [Test]
    public void Smollm_Precision_Fp16_Silk_Rejected() =>
        AssertRejected(Run("--smollm", "chat", "--silk", "--precision", "fp16"), "--silk fp16 is supported only for minilm, distilbert, distilbert_sst, modernbert, laya, mobilenet_v2 and resnet18");

    [Test]
    public void Qwen_Precision_F32_PassesValidation()
    {
        var result = Run("--qwen", "plain", "--precision", "f32", "--model-dir", "nope");
        AssertPassedValidation(result);
    }

    [Test]
    public void Qwen_Precision_Native_PassesValidation()
    {
        var result = Run("--qwen", "plain", "--precision", "native", "--model-dir", "nope");
        AssertPassedValidation(result);
    }

    [Test]
    public void Qwen_Precision_Fp16_Rejected() =>
        AssertRejected(Run("--qwen", "plain", "--precision", "fp16"), "Qwen2.5 precision error: fp16 is not supported");

    [Test]
    public void Qwen_Precision_Bf16_Cpu_Rejected() =>
        AssertRejected(Run("--qwen", "plain", "--precision", "bf16"), "bf16 supports only the 'benchmark' and 'distill' modes");

    [Test]
    public void Qwen_Precision_Bf16_Silk_PassesValidation()
    {
        var result = Run("--qwen", "plain", "--silk", "--precision", "bf16", "--model-dir", "nope");
        AssertPassedValidation(result);
    }

    [Test]
    public void Chat_UnknownOption_Rejected() =>
        AssertRejected(Run("--chat", "--silk", "--model", "m.gguf", "--nope"), "unknown option '--nope'");

    [Test]
    public void Chat_MissingModel_Rejected() =>
        AssertRejected(Run("--chat", "--silk"), "missing required --model");

    [Test]
    public void Chat_MissingSilk_Rejected() =>
        AssertRejected(Run("--chat", "--model", "m.gguf"), "Silk-only");

    [Test]
    public void Chat_InvalidGguf_FailsLoudlyAtLoad()
    {
        var fakeGguf = Path.Combine(Path.GetTempPath(), "nivara-chat-invalid-" + Guid.NewGuid().ToString("N") + ".gguf");
        File.WriteAllText(fakeGguf, "not a real gguf");
        try
        {
            var result = Run("--chat", "--silk", "--model", fakeGguf, "--tokenizer", Path.GetTempPath());
            Assert.That(result.ExitCode, Is.EqualTo(1), $"Expected exit code 1. stdout:{Environment.NewLine}{result.StdOut}{Environment.NewLine}stderr:{Environment.NewLine}{result.StdErr}");
            Assert.That(result.StdErr, Does.Contain("Error:"));
        }
        finally
        {
            try { File.Delete(fakeGguf); } catch { }
        }
    }

    [Test]
    public void Chat_MissingModelValue_Rejected() =>
        AssertRejected(Run("--chat", "--silk", "--model"), "missing value for --model");

    [Test]
    public void Chat_InvalidTemplate_Rejected() =>
        AssertRejected(Run("--chat", "--silk", "--model", "m", "--template", "gemma"), "invalid value 'gemma' for --template");

    [Test]
    public void Chat_InvalidMaxNewTokens_Rejected() =>
        AssertRejected(Run("--chat", "--silk", "--model", "m", "--max-new-tokens", "0"), "invalid value '0' for --max-new-tokens");

    [Test]
    public void Chat_InvalidTemperature_Rejected() =>
        AssertRejected(Run("--chat", "--silk", "--model", "m", "--temperature", "abc"), "invalid value 'abc' for --temperature");

    [Test]
    public void Chat_InvalidTopP_Rejected() =>
        AssertRejected(Run("--chat", "--silk", "--model", "m", "--top-p", "2"), "invalid value '2' for --top-p");

    [Test]
    public void Chat_UnexpectedPositionalArg_Rejected() =>
        AssertRejected(Run("--chat", "--silk", "--model", "m", "extra"), "unexpected argument 'extra'");

    [Test]
    public void Chat_Help_ExitZero()
    {
        var result = Run("--chat", "--help");
        Assert.Multiple(() =>
        {
            Assert.That(result.ExitCode, Is.EqualTo(0), $"Expected exit code 0. stderr:{Environment.NewLine}{result.StdErr}");
            Assert.That(result.StdOut, Does.Contain("--model"));
            Assert.That(result.StdOut, Does.Contain("--tokenizer"));
            Assert.That(result.StdOut, Does.Contain("Silk-only"));
        });
    }

    [Test]
    public void Chat_WithValidArgs_PassesValidation()
    {
        var result = Run("--chat", "--silk", "--model", "nope-model-dir", "--tokenizer", "nope-tokenizer-dir", "--text", "hi");
        AssertPassedValidation(result);
    }

    static void AssertPassedValidation(SampleCliResult result)
    {
        Assert.Multiple(() =>
        {
            Assert.That(result.StdErr, Does.Not.Contain("Unknown mode"));
            Assert.That(result.StdErr, Does.Not.Contain("Unknown option"));
            Assert.That(result.StdErr, Does.Not.Contain("not valid for mode"));
            Assert.That(result.StdErr, Does.Not.Contain("Missing required --embedder"));
            Assert.That(result.StdErr, Does.Not.Contain("requires --ollama"));
            Assert.That(result.StdErr, Does.Not.Contain("Invalid value"));
            // It should have gotten past parsing/validation to actual work (banner/model-load/error).
            Assert.That(result.StdOut + result.StdErr,
                Does.Contain("NivaraChat").Or.Contain("Error").Or.Contain("not found").Or.Contain("Loading").Or.Contain("RAG"));
        });
    }

    static SampleCliResult Run(params string[] args) =>
        SampleCliProcess.Run(DllPath, CliWorkingDirectory, 120_000, args);

    static string FindRepoRoot()
    {
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir is not null)
        {
            if (File.Exists(Path.Combine(dir.FullName, "Nivara.slnx")))
                return dir.FullName;
            dir = dir.Parent;
        }
        throw new DirectoryNotFoundException("Could not locate repo root (Nivara.slnx).");
    }
}
