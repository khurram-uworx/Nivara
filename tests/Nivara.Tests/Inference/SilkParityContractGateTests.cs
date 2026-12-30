using NUnit.Framework;
using System.Diagnostics;
using System.Text.RegularExpressions;

namespace Nivara.Tests.Inference;

/// <summary>
/// Normal-CI, non-GPU parity gate for #1835.
/// Asserts the declared CPU/Silk CLI contract (docs + README matrices) matches code-side
/// support-matrix/dispatch sources for NivaraInference and NivaraFineTuning.
/// No OpenCL device, no model files, no GPU category.
/// </summary>
[TestFixture]
public class SilkParityContractGateTests
{
    static readonly string RepoRoot = FindRepoRoot();
    static readonly string InferenceDllPath = ResolveSampleDllPath("NivaraInference.dll");

    [OneTimeSetUp]
    public void TheSamplesMustBeBuilt()
    {
        Assert.That(File.Exists(InferenceDllPath), Is.True,
            $"NivaraInference.dll was not found at {InferenceDllPath}. Build the solution before testing "
            + "(e.g. 'dotnet build Nivara.slnx -c Release') so the sample DLL is produced.");
    }

    [Test]
    public void NivaraInference_SupportedAndSilkModes_MatchDeclaredContract()
    {
        var program = ReadRepoFile("samples/NivaraInference/Program.cs");
        Assert.That(program, Does.Contain("Unknown option '"),
            "NivaraInference must reject an unrecognized dash token instead of dropping it.");
        var supported = ParseStringArrayDictionary(program, "SupportedModes");
        var silk = ParseStringArrayDictionary(program, "SilkModes");

        var expectedSupported = new Dictionary<string, string[]>
        {
            ["mobilenet_v2"] = ["", "benchmark", "compare", "compare_diag"],
            ["resnet18"] = ["", "benchmark", "compare", "compare_diag"],
            ["minilm"] = ["", "benchmark", "similarity", "compare"],
            ["distilbert"] = ["", "benchmark", "compare"],
            ["distilbert_sst"] = ["", "benchmark", "predict", "compare"],
            ["laya"] = ["", "benchmark", "train", "compare"],
            ["modernbert"] = ["", "benchmark", "train-head", "compare", "compare_diag"],
            ["smollm"] = ["", "benchmark", "ab", "generate", "profile"],
            ["qwen"] = ["", "tools", "distill", "benchmark", "profile"],
            ["embeddinggemma2"] = ["", "benchmark"],
            ["decision"] = ["", "benchmark", "verify"],
        };

        var expectedSilk = new Dictionary<string, string[]>
        {
            ["minilm"] = ["", "benchmark", "similarity", "compare"],
            ["distilbert"] = ["", "benchmark", "compare"],
            ["distilbert_sst"] = ["", "benchmark", "predict", "compare"],
            ["modernbert"] = ["", "benchmark", "train-head", "compare", "compare_diag"],
            ["laya"] = ["", "benchmark", "train", "compare"],
            ["smollm"] = ["", "benchmark", "generate", "profile"],
            ["qwen"] = ["", "benchmark", "tools", "distill", "profile"],
            ["embeddinggemma2"] = ["", "benchmark"],
            ["mobilenet_v2"] = ["", "benchmark", "compare", "compare_diag"],
            ["resnet18"] = ["", "benchmark", "compare", "compare_diag"],
        };

        AssertDictionary("Program.SupportedModes", expectedSupported, supported);
        AssertDictionary("Program.SilkModes", expectedSilk, silk);

        Assert.That(supported.ContainsKey("decision"), Is.True, "Decision must remain a declared model surface.");
        Assert.That(silk.ContainsKey("decision"), Is.False,
            "Intentional exception: decision is a client/demo surface, not a --silk model mode.");
        Assert.That(silk["smollm"], Does.Not.Contain("ab"),
            "Intentional exception: smollm ab is CPU-only (not in SilkModes).");
    }

    [Test]
    public void NivaraInference_ReadmeMatrix_MatchesCanonicalRenderMarkdown()
    {
        var rendered = Normalize(RunInferenceMatrix());
        var readme = ReadRepoFile("samples/NivaraInference/README.md");
        var section = Normalize(ExtractSection(readme,
            "### Precision/mode/device support matrix (authoritative)",
            "### Python (PyTorch reference)"));

        Assert.That(section, Is.EqualTo(rendered),
            "NivaraInference README precision matrix drifted from SupportMatrix.RenderMarkdown(). "
            + "Update samples/NivaraInference/README.md to match the canonical matrix rendered by `NivaraInference matrix`.");
    }

    [Test]
    public void NivaraInference_SmolLmQwenParityMatrix_MatchesDeclaredModesAndPrecisionContract()
    {
        var matrix = Normalize(RunInferenceMatrix());
        var heading = "#### SmolLM/Qwen mode/config parity contract";
        var start = matrix.IndexOf(heading, StringComparison.Ordinal);
        Assert.That(start, Is.GreaterThanOrEqualTo(0),
            "NivaraInference matrix output is missing the SmolLM/Qwen mode/config parity contract section.");
        var section = matrix[start..];

        foreach (var token in new[]
        {
            "Unsupported boundaries:",
            "`smollm ab --silk` rejected",
            "real-weights `smollm profile` rejected",
            "Qwen `fp16` rejected on CPU and Silk",
            "Quantization (`smollm`/`qwen` only):",
            "`int4` requires `--silk`",
            "`--gguf` rejects quantization",
            "`NIVARA_QUANT_INT8=1|true` promotes unspecified to `int8`",
            "Flash-decode:",
            "`kv-chunk` requires explicit `--flash-decode on`",
            "KV cache:",
            "`--no-kv-cache` is the `qwen tools` path only",
            "Adapters:",
            "CPU adapter apply/merge requires float compute (`f32`/`native`)",
            "`--merge-adapter --silk` merges into Silk runtime weight buffers natively",
        })
        {
            Assert.That(section, Does.Contain(token),
                $"SmolLM/Qwen parity matrix section is missing contract token '{token}'.");
        }

        var rows = new Dictionary<(string Model, string Mode), string[]>();
        foreach (var line in section.Split('\n'))
        {
            if (!line.StartsWith("| smollm |", StringComparison.Ordinal) && !line.StartsWith("| qwen |", StringComparison.Ordinal))
                continue;
            var cells = line.Split('|', StringSplitOptions.TrimEntries);
            // Leading/trailing pipes produce empty first/last cells.
            var model = cells[1];
            var mode = cells[2];
            rows[(model, mode)] = cells[3..^1];
        }

        string[] expectedSmolLm = ["(default)", "benchmark", "ab", "generate", "profile"];
        string[] expectedQwen = ["(default)", "tools", "distill", "benchmark", "profile"];
        Assert.That(rows.Keys.Where(k => k.Model == "smollm").Select(k => k.Mode).ToArray(),
            Is.EquivalentTo(expectedSmolLm), "SmolLM parity matrix modes drifted from Program.SupportedModes.");
        Assert.That(rows.Keys.Where(k => k.Model == "qwen").Select(k => k.Mode).ToArray(),
            Is.EquivalentTo(expectedQwen), "Qwen parity matrix modes drifted from Program.SupportedModes.");

        // Columns after model/mode: CPU, Silk, Precision(CPU), Precision(Silk), Synthetic, Adapter, Quantization, Flash, KV, Parity scope.
        string Cpu(string m, string mode) => rows[(m, mode)][0];
        string Silk(string m, string mode) => rows[(m, mode)][1];
        string CpuPrec(string m, string mode) => rows[(m, mode)][2];
        string SilkPrec(string m, string mode) => rows[(m, mode)][3];
        string Synthetic(string m, string mode) => rows[(m, mode)][4];
        string Adapter(string m, string mode) => rows[(m, mode)][5];
        string Quant(string m, string mode) => rows[(m, mode)][6];
        string Flash(string m, string mode) => rows[(m, mode)][7];
        string Kv(string m, string mode) => rows[(m, mode)][8];

        Assert.Multiple(() =>
        {
            foreach (var mode in new[] { "(default)", "benchmark", "generate", "profile" })
            {
                Assert.That(Cpu("smollm", mode), Is.EqualTo("OK"), $"smollm {mode} CPU");
                Assert.That(Silk("smollm", mode), Is.EqualTo("OK"), $"smollm {mode} Silk");
                Assert.That(CpuPrec("smollm", mode), Is.EqualTo("f32, bf16, native"), $"smollm {mode} CPU precision");
                Assert.That(SilkPrec("smollm", mode), Is.EqualTo("f32, bf16, native"), $"smollm {mode} Silk precision");
            }

            Assert.That(Cpu("smollm", "ab"), Is.EqualTo("OK"), "smollm ab CPU");
            Assert.That(Silk("smollm", "ab"), Is.EqualTo("reject"), "smollm ab Silk must reject");
            Assert.That(CpuPrec("smollm", "ab"), Is.EqualTo("f32, bf16, fp16"), "smollm ab keeps fp16 for kernel A/B");
            Assert.That(SilkPrec("smollm", "ab"), Is.EqualTo("reject (not in SilkModes)"), "smollm ab Silk precision");
            Assert.That(Synthetic("smollm", "ab"), Is.EqualTo("reject"), "smollm ab synthetic");
            Assert.That(Adapter("smollm", "ab"), Is.EqualTo("reject"), "smollm ab adapter");

            foreach (var mode in new[] { "(default)", "tools", "benchmark", "profile" })
            {
                Assert.That(Cpu("qwen", mode), Is.EqualTo("OK"), $"qwen {mode} CPU");
                Assert.That(Silk("qwen", mode), Is.EqualTo("OK"), $"qwen {mode} Silk");
                Assert.That(SilkPrec("qwen", mode), Is.EqualTo("f32, bf16, native"), $"qwen {mode} Silk precision");
            }

            Assert.That(CpuPrec("qwen", "(default)"), Is.EqualTo("f32, native"), "qwen default CPU precision");
            Assert.That(CpuPrec("qwen", "tools"), Is.EqualTo("f32, native"), "qwen tools CPU precision");
            Assert.That(CpuPrec("qwen", "profile"), Is.EqualTo("f32, native"), "qwen profile CPU precision");
            Assert.That(CpuPrec("qwen", "benchmark"), Is.EqualTo("f32, bf16, native"), "qwen benchmark CPU precision");
            Assert.That(CpuPrec("qwen", "distill"), Is.EqualTo("f32, bf16, native"), "qwen distill CPU precision");
            Assert.That(Synthetic("qwen", "tools"), Is.EqualTo("reject"), "qwen tools synthetic");
            Assert.That(Synthetic("qwen", "distill"), Is.EqualTo("reject"), "qwen distill synthetic");
            Assert.That(Adapter("qwen", "distill"), Is.EqualTo("reject"), "qwen distill adapter");
            Assert.That(Kv("qwen", "(default)"), Does.Contain("--no-kv-cache OK"), "qwen default KV-cache");
            Assert.That(Kv("qwen", "tools"), Does.Contain("--no-kv-cache OK"), "qwen tools KV-cache");
            Assert.That(Kv("qwen", "benchmark"), Does.Contain("reject"), "qwen benchmark KV-cache");
            Assert.That(Kv("smollm", "(default)"), Does.Contain("reject"), "smollm KV-cache");

            foreach (var key in rows.Keys)
            {
                if (key.Model == "smollm" && key.Mode == "ab")
                    continue;
                Assert.That(rows[key][2], Does.Not.Contain("fp16"), $"{key.Model} {key.Mode} CPU precision must not include fp16");
                Assert.That(rows[key][3], Does.Not.Contain("fp16"), $"{key.Model} {key.Mode} Silk precision must not include fp16");
            }

            Assert.That(Flash("smollm", "(default)"), Does.Contain("on/off"), "SmolLM Silk flash-decode");
            Assert.That(Flash("qwen", "tools"), Does.Contain("on/off"), "Qwen Silk flash-decode");
            Assert.That(Flash("smollm", "ab"), Does.Contain("reject"), "smollm ab flash-decode");
            Assert.That(Quant("smollm", "(default)"), Does.Contain("int8 CPU/Silk"), "SmolLM quantization");
            Assert.That(Quant("smollm", "ab"), Does.Contain("int4 reject"), "smollm ab int4 requires Silk");
        });
    }

    [Test]
    public void NivaraInference_SilkParityDoc_CoversModesAndNamedExceptions()
    {
        var doc = ReadRepoFile("docs/SILK-PARITY.md");

        foreach (var token in new[]
        {
            "`minilm` default, `benchmark`, `similarity`, `compare`",
            "`distilbert_sst` default, `benchmark`, `predict`, `compare`",
            "`smollm` default, `benchmark`, `generate`, `profile`",
            "`smollm ab`",
            "`qwen` default, `tools`, `benchmark`, `profile`, `distill`",
            "`mobilenet_v2` default, `benchmark` (+ image path dispatch)",
            "`resnet18` default, `benchmark` (+ image path dispatch)",
            "Not supported (by design) on Silk",
            "fp16 rejected for Qwen",
            "fp16 rejected for SmolLM generation/Silk",
            "bf16/fp16 rejected on CPU vision paths",
            "`decision` default, `benchmark`, `verify`",
            "Not supported (by design) for `--silk` model mode",
        })
        {
            Assert.That(doc, Does.Contain(token),
                $"docs/SILK-PARITY.md is missing expected contract token '{token}'. "
                + "Keep the parity inventory aligned with NivaraInference code-side SupportMatrix/Program modes.");
        }
    }

    [Test]
    public void NivaraFineTuning_ModesAndReadmeMatrix_MatchCanonicalContract()
    {
        var matrixSource = ReadRepoFile("samples/NivaraFineTuning/SupportMatrix.cs");
        var ftModes = ParseStringArrayField(matrixSource, "FtModes");
        var distilModes = ParseStringArrayField(matrixSource, "DistilBertModes");

        Assert.That(ftModes, Is.EqualTo(new[] { "ft-lora", "ft-eval", "ft-generate" }),
            "NivaraFineTuning SupportMatrix.FtModes drifted.");
        Assert.That(distilModes, Is.EqualTo(new[] { "train", "eval", "predict" }),
            "NivaraFineTuning SupportMatrix.DistilBertModes drifted.");

        var rendered = Normalize(NivaraFineTuning.SupportMatrix.RenderMarkdown());
        var readme = ReadRepoFile("samples/NivaraFineTuning/README.md");
        var section = Normalize(ExtractSection(readme,
            "### Precision/mode/device support matrix (authoritative)",
            "## Native training notes (Tier A)"));

        Assert.That(section, Is.EqualTo(rendered),
            "NivaraFineTuning README precision matrix drifted from SupportMatrix.RenderMarkdown(). "
            + "Update samples/NivaraFineTuning/README.md to match the canonical matrix rendered by NivaraFineTuning.SupportMatrix.RenderMarkdown().");
    }

    [Test]
    public void NivaraFineTuning_SupportMatrix_EncodesDeclaredPrecisionRules()
    {
        var entries = NivaraFineTuning.SupportMatrix.ComputeEntries().ToList();
        Assert.That(entries, Is.Not.Empty);

        static bool IsOk(NivaraFineTuning.MatrixEntry e) => e.Supported;

        NivaraFineTuning.MatrixEntry Entry(string family, string mode, NivaraFineTuning.DeviceKind device, NivaraFineTuning.PrecisionKind precision)
            => entries.Single(e => e.ModelFamily == family && e.ModeLabel == mode && e.Device == device && e.Precision == precision);

        // DistilBERT: only f32/bf16 supported on both CPU and Silk(train/eval).
        foreach (var mode in new[] { "train", "eval", "predict" })
        {
            Assert.That(IsOk(Entry("distilbert (SST-2)", mode, NivaraFineTuning.DeviceKind.Cpu, NivaraFineTuning.PrecisionKind.F32)), Is.True, $"{mode} cpu f32");
            Assert.That(IsOk(Entry("distilbert (SST-2)", mode, NivaraFineTuning.DeviceKind.Cpu, NivaraFineTuning.PrecisionKind.Bf16)), Is.True, $"{mode} cpu bf16");
            Assert.That(IsOk(Entry("distilbert (SST-2)", mode, NivaraFineTuning.DeviceKind.Cpu, NivaraFineTuning.PrecisionKind.Fp16)), Is.False, $"{mode} cpu fp16 must reject");
            Assert.That(IsOk(Entry("distilbert (SST-2)", mode, NivaraFineTuning.DeviceKind.Cpu, NivaraFineTuning.PrecisionKind.Native)), Is.False, $"{mode} cpu native must reject");
        }

        foreach (var mode in new[] { "train", "eval" })
        {
            Assert.That(IsOk(Entry("distilbert (SST-2)", mode, NivaraFineTuning.DeviceKind.Silk, NivaraFineTuning.PrecisionKind.F32)), Is.True, $"{mode} silk f32");
            Assert.That(IsOk(Entry("distilbert (SST-2)", mode, NivaraFineTuning.DeviceKind.Silk, NivaraFineTuning.PrecisionKind.Bf16)), Is.True, $"{mode} silk bf16");
            Assert.That(IsOk(Entry("distilbert (SST-2)", mode, NivaraFineTuning.DeviceKind.Silk, NivaraFineTuning.PrecisionKind.Fp16)), Is.False, $"{mode} silk fp16 must reject");
            Assert.That(IsOk(Entry("distilbert (SST-2)", mode, NivaraFineTuning.DeviceKind.Silk, NivaraFineTuning.PrecisionKind.Native)), Is.False, $"{mode} silk native must reject");
        }

        // ft-generate has no model load: precision has no effect.
        foreach (var precision in new[] { NivaraFineTuning.PrecisionKind.F32, NivaraFineTuning.PrecisionKind.Bf16, NivaraFineTuning.PrecisionKind.Fp16, NivaraFineTuning.PrecisionKind.Native })
        {
            Assert.That(IsOk(Entry("qwen/smollm (LoRA ft)", "ft-generate", NivaraFineTuning.DeviceKind.Cpu, precision)), Is.True,
                $"ft-generate cpu {precision} should be accepted (no model load)");
        }

        // ft-lora/ft-eval: fp16 rejected; Silk f32 rejected (no silent widen/fallback); native/bf16 accepted.
        foreach (var mode in new[] { "ft-lora", "ft-eval" })
        {
            Assert.That(IsOk(Entry("qwen/smollm (LoRA ft)", mode, NivaraFineTuning.DeviceKind.Cpu, NivaraFineTuning.PrecisionKind.Fp16)), Is.False, $"{mode} cpu fp16 must reject");
            Assert.That(IsOk(Entry("qwen/smollm (LoRA ft)", mode, NivaraFineTuning.DeviceKind.Silk, NivaraFineTuning.PrecisionKind.Fp16)), Is.False, $"{mode} silk fp16 must reject");
            Assert.That(IsOk(Entry("qwen/smollm (LoRA ft)", mode, NivaraFineTuning.DeviceKind.Silk, NivaraFineTuning.PrecisionKind.F32)), Is.False, $"{mode} silk f32 must reject (no silent widen/fallback)");
            Assert.That(IsOk(Entry("qwen/smollm (LoRA ft)", mode, NivaraFineTuning.DeviceKind.Cpu, NivaraFineTuning.PrecisionKind.Native)), Is.True, $"{mode} cpu native");
            Assert.That(IsOk(Entry("qwen/smollm (LoRA ft)", mode, NivaraFineTuning.DeviceKind.Cpu, NivaraFineTuning.PrecisionKind.Bf16)), Is.True, $"{mode} cpu bf16");
            Assert.That(IsOk(Entry("qwen/smollm (LoRA ft)", mode, NivaraFineTuning.DeviceKind.Silk, NivaraFineTuning.PrecisionKind.Native)), Is.True, $"{mode} silk native");
            Assert.That(IsOk(Entry("qwen/smollm (LoRA ft)", mode, NivaraFineTuning.DeviceKind.Silk, NivaraFineTuning.PrecisionKind.Bf16)), Is.True, $"{mode} silk bf16");
        }
    }

    [Test]
    public void NivaraFineTuning_SilkParityDoc_CoversModesAndExceptions()
    {
        var doc = ReadRepoFile("docs/SILK-PARITY.md");

        foreach (var token in new[]
        {
            "`--mode train` (DistilBERT/SST-2)",
            "`--mode eval`",
            "`--mode predict`",
            "`--mode ft-lora` (Llama-family LoRA SFT)",
            "`--mode ft-eval` (LoRA SFT eval)",
            "`--mode ft-generate`",
            "`--silk`",
            "SmolLM/Qwen fp16 unsupported",
            "Silk ft-* is native-only",
            "DistilBERT modes (`train/eval/predict`) support only `f32|bf16`",
        })
        {
            Assert.That(doc, Does.Contain(token),
                $"docs/SILK-PARITY.md is missing expected FineTuning contract token '{token}'.");
        }
    }

    [Test]
    public void SilkParityDoc_KnobContractSection_CoversRequiredKnobsAndRules()
    {
        var doc = ReadRepoFile("docs/SILK-PARITY.md");

        foreach (var token in new[]
        {
            "## Sample knob parity contract",
            "canonical name",
            "accepted values",
            "default",
            "Unsupported-combo behavior (must fail loudly)",
            "`--silk` (device/backend select)",
            "precision / native",
            "`--precision <f32|bf16|fp16|native>`",
            "quant / int8",
            "`--quantization <none|int8|int4>`",
            "`--quantization <none|int8>`",
            "`NIVARA_QUANT_INT8=1|true`",
            "flash-decode",
            "`--flash-decode <on|off>`",
            "`--flash-decode-kv-chunk <positive int>`",
            "kv-cache",
            "`--no-kv-cache`",
            "adapter / merge-adapter",
            "`--adapter <path>`",
            "`--merge-adapter <path>`",
            "device / threads (CPU BLAS)",
            "`--openblas` (opt-in)",
            "`--threads <positive int>`",
            "`--openblas-threads <positive int>`",
            "NivaraChat: `--smollm`/`--qwen` sub-CLIs (chat/plain/tools/worklog/ecommerce-extract as exposed); other NivaraChat modes N/A.",
            "NivaraChat: `--smollm`/`--qwen` Silk decode paths (same names/defaults/validation semantics).",
            "NivaraClassifier: N/A",
            "NivaraIncident: N/A",
            "no silent widen/fallback/ignore",
        })
        {
            Assert.That(doc, Does.Contain(token),
                $"docs/SILK-PARITY.md knob contract section is missing required token '{token}' (#1854).");
        }
    }

    [Test]
    public void NivaraChat_KnobContract_SourceTokensPresent()
    {
        var cli = ReadRepoFile("samples/NivaraChat/NivaraChatCli.cs");
        var qwen = ReadRepoFile("samples/NivaraChat/Qwen/QwenMode.cs");
        var smollm = ReadRepoFile("samples/NivaraChat/SmolLM/SmollmMode.cs");
        var transformer = ReadRepoFile("samples/NivaraChat/Transformer/TransformerMode.cs");
        var chatMode = ReadRepoFile("samples/NivaraChat/Modes/ChatMode.cs");
        var chatReadme = ReadRepoFile("samples/NivaraChat/README.md");
        var quantizationKnob = ReadRepoFile("samples/Nivara.Samples/QuantizationKnob.cs");

        // NivaraChatCli mode/flag contract (delegation + loud validation).
        foreach (var token in new[]
        {
            "\"--silk\"",
            "\"--qwen\"",
            "\"--smollm\"",
            "\"--tinyshakespeare\"",
            "\"--chat\"",
            "DelegatesArgs",
            "Unknown mode",
            "Unknown option",
            "Missing value for",
            "Option {token} is not valid for mode {mode}.",
            "Options --rebuild and --no-cache cannot be used together.",
        })
        {
            Assert.That(cli, Does.Contain(token),
                $"NivaraChatCli.cs is missing knob-contract token '{token}'.");
        }

        // Qwen/SmolLM sub-CLI knobs: quantization, kv-cache, adapter/merge-adapter, silk, flash-decode, precision.
        foreach (var source in new[] { qwen, smollm })
        {
            foreach (var token in new[]
            {
                "--quantization",
                "--kv-cache",
                "--no-kv-cache",
                "--adapter",
                "--merge-adapter",
                "--silk",
                "--flash-decode",
                "--flash-decode-kv-chunk",
                "--flash-decode/--flash-decode-kv-chunk require --silk",
                "--flash-decode-kv-chunk requires --flash-decode on|off to be set explicitly",
                "was set but --flash-decode is off",
                "--precision",
                "Expected: f32, bf16, fp16, native.",
            })
            {
                Assert.That(source, Does.Contain(token),
                    $"Qwen/SmolLM sub-CLI is missing knob-contract token '{token}'.");
            }
        }

        // Quantization validation is centralized in the shared resolver (#1856); keep the
        // contract strings pinned there so the knob fails loudly with the same semantics.
        foreach (var token in new[]
        {
            "Expected: none, int8, int4.",
            "--quantization (non-none) requires --silk.",
        })
        {
            Assert.That(quantizationKnob, Does.Contain(token),
                $"QuantizationKnob.cs is missing knob-contract token '{token}'.");
        }

        // TinyShakespeare keeps a narrow knob surface.
        foreach (var token in new[] { "--silk", "--kv-cache", "--no-kv-cache" })
            Assert.That(transformer, Does.Contain(token), $"TransformerMode.cs missing '{token}'.");

        // --chat is a delegated Phase 1 Silk-only local GGUF/HF chat mode (no precision/quant/flash-decode/adapter knobs).
        foreach (var token in new[]
        {
            "--model",
            "--tokenizer",
            "--template",
            "--text",
            "--max-new-tokens",
            "--temperature",
            "--top-p",
            "--seed",
            "--kv-cache",
            "--no-kv-cache",
            "--silk",
            "--chat is Silk-only in Phase 1",
            "missing required --model",
            "unknown option",
        })
        {
            Assert.That(chatMode, Does.Contain(token),
                $"ChatMode.cs is missing knob-contract token '{token}'.");
        }

        // README documents no-silent-fallback/quantization/flash-decode/precision contract.
        foreach (var token in new[]
        {
            "no CPU fallback",
            "`--quantization <none|int8|int4>`",
            "non-none without `--silk` fails loudly",
            "`--kv-cache` / `--no-kv-cache`",
            "`--adapter <path>`",
            "`--merge-adapter <path>`",
            "`--flash-decode <on|off>`",
            "`--flash-decode-kv-chunk <N>`",
            "`--precision <f32|bf16|fp16|native>`",
        })
        {
            Assert.That(chatReadme, Does.Contain(token),
                $"NivaraChat README is missing knob-contract token '{token}'.");
        }
    }

    [Test]
    public void NivaraClassifier_KnobContract_SourceTokensPresent()
    {
        var program = ReadRepoFile("samples/NivaraClassifier/Program.cs");
        var readme = ReadRepoFile("samples/NivaraClassifier/README.md");
        foreach (var token in new[]
        {
            "\"--silk\"",
            "Silk/OpenCL unavailable: {ex.Message}",
            "--checkpoint <path>",
            "--checkpoint is supported only with --command parity",
        })
        {
            Assert.That(program, Does.Contain(token),
                $"NivaraClassifier Program.cs is missing knob-contract token '{token}'.");
        }

        foreach (var token in new[]
        {
            "--silk",
            "Explicit `--silk` fails loudly",
            "--checkpoint <path>",
            "model-id + SHA-256",
        })
        {
            Assert.That(readme, Does.Contain(token),
                $"NivaraClassifier README is missing knob-contract token '{token}'.");
        }

        Assert.That(program, Does.Contain("--silk"), "NivaraClassifier help missing --silk.");

        foreach (var token in new[] { "--auto-silk", "--no-auto-silk" })
        {
            Assert.That(program, Does.Not.Contain(token),
                $"NivaraClassifier Program.cs must not contain removed flag '{token}'.");
            Assert.That(readme, Does.Not.Contain(token),
                $"NivaraClassifier README must not contain removed flag '{token}'.");
        }
    }

    [Test]
    public void NivaraClassifier_ParityCommandContract_SourceTokensPresent()
    {
        var program = ReadRepoFile("samples/NivaraClassifier/Program.cs");
        var readme = ReadRepoFile("samples/NivaraClassifier/README.md");
        var parityDoc = ReadRepoFile("docs/SILK-PARITY.md");
        var evidenceDoc = ReadRepoFile("docs/SILK-PARITY-EVIDENCE.md");

        foreach (var token in new[]
        {
            "\"parity\"",
            "RunParity(options)",
            "--command parity requires --silk",
            "CPU↔Silk numeric parity oracle",
            "maxAbsLogitDiff",
            "argmaxMismatches",
            "PARITY PASS",
            "PARITY FAIL",
            "maxAbsLogitDiff <=",
            "argmaxMismatches == 0",
            "linear\", \"conv\", \"token\"",
            "dtype/precision=",
            "quantization=",
            "native-weight-format=.ntcw",
            "--checkpoint",
            "--checkpoint requires an explicit --mode",
            "Checkpoint not found",
            "checkpointSha256",
            "modelId",
            "No CPU fallback for --silk parity.",
            "--num-classes",
            "--tolerance",
            "--json",
            "--precision",
            "--quantization",
            "Unsupported --precision",
            "Unsupported --quantization",
            "Supported: f32, bf16, fp16",
            "Supported: none, int8-block32",
        })
        {
            Assert.That(program, Does.Contain(token),
                $"NivaraClassifier parity contract missing token in Program.cs: '{token}'.");
        }

        foreach (var token in new[]
        {
            "parity",
            "--silk",
            "numeric parity",
            "F32",
            "quant",
            "native",
            "--checkpoint",
            "modelId",
            "SHA-256",
        })
        {
            Assert.That(readme, Does.Contain(token),
                $"NivaraClassifier README missing parity-contract token '{token}'.");
        }

        foreach (var token in new[]
        {
            "GpuTextLinearClassifier",
            "GpuTextConvClassifier",
            "GpuTokenClassifier",
            "F32",
            "quant",
            "native",
            "NivaraClassifier",
        })
        {
            Assert.That(parityDoc, Does.Contain(token),
                $"docs/SILK-PARITY.md missing classifier parity token '{token}'.");
            Assert.That(evidenceDoc, Does.Contain(token),
                $"docs/SILK-PARITY-EVIDENCE.md missing classifier parity token '{token}'.");
        }
    }

    /// <summary>
    /// #1860: CI-safe contract gate for the vision numeric oracle. The GPU tests and real
    /// checkpoints are optional locally, but the CLI's parity surface and its measured tolerance
    /// constants must not silently disappear. Source tokens only; no device, no model files.
    /// </summary>
    [Test]
    public void NivaraInference_VisionParityOracle_SourceTokensPresent()
    {
        var program = ReadRepoFile("samples/NivaraInference/Program.cs");
        var parity = ReadRepoFile("samples/Nivara.Samples/VisionParity.cs");
        var tests = ReadRepoFile("tests/Nivara.Tests/Gpu/SilkVisionRealCheckpointParityTests.cs");
        var generator = ReadRepoFile("samples/NivaraInference/Python/generate_vision_logits.py");

        foreach (var token in new[]
        {
            "\"--tolerance\"",
            "--tolerance needs a value",
            "--tolerance expects a positive finite number",
            "--tolerance is an option of vision compare modes only",
            "\"--json\"",
            "--json is an option of vision compare modes only",
            "CPU↔Silk numeric parity oracle",
            "VisionSilkCompare(",
            "VisionParity.CpuLogits(",
            "maxAbs=",
            "maxRel=",
            "argmaxMismatches=",
            "GATE: PASS",
            "GATE: FAIL",
            "vs Torch fixture",
        })
        {
            Assert.That(program, Does.Contain(token),
                $"NivaraInference vision parity oracle missing token in Program.cs: '{token}'.");
        }

        foreach (var token in new[]
        {
            "F32MaxScaledResidual",
            "Bf16MaxScaledResidual",
            "Fp16MaxScaledResidual",
            "public static float[] CpuLogits(",
        })
        {
            Assert.That(parity, Does.Contain(token),
                $"VisionParity.cs missing token: '{token}'.");
        }

        foreach (var token in new[]
        {
            "RequireFixtureCheckpoint",
            "MobileNetV2CheckpointSha256",
            "ResNet18CheckpointSha256",
            "CpuVsTorch_LogitsParity",
            "SilkVsTorch_LogitsParity",
        })
        {
            Assert.That(tests, Does.Contain(token),
                $"SilkVisionRealCheckpointParityTests.cs missing token: '{token}'.");
        }

        foreach (var token in new[]
        {
            "vision_mobilenet_v2_logits.bin",
            "vision_resnet18_logits.bin",
            "sha256=",
            "torch.__version__",
        })
        {
            Assert.That(generator, Does.Contain(token),
                $"generate_vision_logits.py missing token: '{token}'.");
        }

        foreach (var (path, tokens) in new[]
        {
            ("docs/SILK-PARITY.md", new[] { "SilkVisionRealCheckpointParityTests", "2e-4", "#1860" }),
            ("docs/SILK-PARITY-EVIDENCE.md", new[] { "SilkVisionRealCheckpointParityTests", "generate_vision_logits.py", "#1860" }),
            ("samples/NivaraInference/README.md", new[] { "--tolerance 1e-3", "GATE: PASS|FAIL", "compare_logits_cs.bin" }),
        })
        {
            var doc = ReadRepoFile(path);
            foreach (var token in tokens)
            {
                Assert.That(doc, Does.Contain(token),
                    $"{path} missing vision-parity token '{token}'.");
            }
        }
    }

    [Test]
    public void NivaraIncident_KnobContract_SourceTokensPresent()
    {
        var program = ReadRepoFile("samples/NivaraIncident/Program.cs");
        var readme = ReadRepoFile("samples/NivaraIncident/README.md");

        foreach (var token in new[]
        {
            "\"--silk\"",
            "\"--openblas\"",
            "\"--clblast\"",
            "Unknown option '",
            "\"--threads\"",
            "\"--openblas-threads\"",
            "--threads is an option of '--openblas' only; add --openblas or drop --threads.",
            "--openblas-threads is an option of '--openblas' only; add --openblas or drop --openblas-threads.",
        })
        {
            Assert.That(program, Does.Contain(token),
                $"NivaraIncident Program.cs is missing knob-contract token '{token}'.");
        }

        foreach (var token in new[]
        {
            "fails loudly if no OpenCL device",
            "`--threads <N>`",
            "`--openblas-threads <N>`",
            "only valid with `--openblas`",
            "--clblast",
        })
        {
            Assert.That(readme, Does.Contain(token),
                $"NivaraIncident README is missing knob-contract token '{token}'.");
        }

        Assert.That(program, Does.Contain("--silk"), "NivaraIncident usage missing --silk.");
        Assert.That(program, Does.Contain("--threads"), "NivaraIncident usage missing --threads.");
        Assert.That(program, Does.Contain("--openblas-threads"), "NivaraIncident usage missing --openblas-threads.");
    }

    static string RunInferenceMatrix()
    {
        var (exitCode, stdOut, stdErr) = RunDotNet(InferenceDllPath, ["matrix"]);
        Assert.That(exitCode, Is.EqualTo(0),
            $"`dotnet {InferenceDllPath} matrix` failed.{Environment.NewLine}stderr:{Environment.NewLine}{stdErr}");
        return stdOut;
    }

    static (int ExitCode, string StdOut, string StdErr) RunDotNet(string dllPath, string[] args)
    {
        var psi = new ProcessStartInfo("dotnet")
        {
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            UseShellExecute = false,
        };
        psi.ArgumentList.Add(dllPath);
        foreach (var arg in args)
            psi.ArgumentList.Add(arg);

        using var process = Process.Start(psi)!;
        var stdOut = process.StandardOutput.ReadToEnd();
        var stdErr = process.StandardError.ReadToEnd();
        process.WaitForExit();
        return (process.ExitCode, stdOut, stdErr);
    }

    static string ReadRepoFile(string relativePath)
    {
        var path = Path.Combine(RepoRoot, relativePath.Replace('/', Path.DirectorySeparatorChar));
        Assert.That(File.Exists(path), Is.True, $"Expected repo file at {path}");
        return File.ReadAllText(path);
    }

    static string ExtractSection(string markdown, string startHeading, string endHeading)
    {
        var normalized = Normalize(markdown);
        var start = normalized.IndexOf(startHeading, StringComparison.Ordinal);
        Assert.That(start, Is.GreaterThanOrEqualTo(0), $"Heading '{startHeading}' not found.");
        var end = normalized.IndexOf(endHeading, start + startHeading.Length, StringComparison.Ordinal);
        Assert.That(end, Is.GreaterThan(start), $"Heading '{endHeading}' not found after '{startHeading}'.");
        return normalized[start..end].TrimEnd('\n') + "\n";
    }

    static string Normalize(string text) => text.Replace("\r\n", "\n").TrimEnd('\n') + "\n";

    static Dictionary<string, string[]> ParseStringArrayDictionary(string source, string fieldName)
    {
        var fieldMatch = Regex.Match(source,
            $@"{Regex.Escape(fieldName)}\s*=\s*new\(\)\s*\{{(?<body>.*?)\}};",
            RegexOptions.Singleline);
        Assert.That(fieldMatch.Success, Is.True, $"Could not parse dictionary field '{fieldName}'.");

        var body = fieldMatch.Groups["body"].Value;
        var entryMatches = Regex.Matches(body,
            @"\[""(?<key>[^""]+)""\]\s*=\s*\[(?<vals>[^\]]*)\]",
            RegexOptions.Singleline);

        var result = new Dictionary<string, string[]>(StringComparer.Ordinal);
        foreach (Match entry in entryMatches)
        {
            var key = entry.Groups["key"].Value;
            var vals = Regex.Matches(entry.Groups["vals"].Value, @"""(?<v>[^""]*)""")
                .Select(m => m.Groups["v"].Value)
                .ToArray();
            result[key] = vals;
        }

        Assert.That(result.Count, Is.GreaterThan(0), $"No entries parsed from '{fieldName}'.");
        return result;
    }

    static string[] ParseStringArrayField(string source, string fieldName)
    {
        var match = Regex.Match(source,
            $@"{Regex.Escape(fieldName)}\s*=\s*\[(?<vals>[^\]]+)\]",
            RegexOptions.Singleline);
        Assert.That(match.Success, Is.True, $"Could not parse string array field '{fieldName}'.");
        return Regex.Matches(match.Groups["vals"].Value, @"""(?<v>[^""]*)""")
            .Select(m => m.Groups["v"].Value)
            .ToArray();
    }

    static void AssertDictionary(string name, Dictionary<string, string[]> expected, Dictionary<string, string[]> actual)
    {
        Assert.That(actual.Keys.OrderBy(x => x), Is.EqualTo(expected.Keys.OrderBy(x => x)),
            $"{name} keys drifted.");

        foreach (var key in expected.Keys)
        {
            Assert.That(actual[key], Is.EqualTo(expected[key]),
                $"{name}[{key}] modes drifted.");
        }
    }

    [Test]
    public void NivaraChat_ReadmeMatrix_MatchesCanonicalRenderMarkdown()
    {
        var rendered = Normalize(RunChatMatrix());
        var readme = ReadRepoFile("samples/NivaraChat/README.md");
        var section = Normalize(ExtractSection(readme,
            "### NivaraChat Mode/knob support matrix (authoritative)",
            "## What it does"));
        Assert.That(section, Is.EqualTo(rendered),
            "NivaraChat README support matrix drifted from SupportMatrix.RenderMarkdown(). "
            + "Update samples/NivaraChat/README.md to match the canonical matrix rendered by `dotnet NivaraChat.dll matrix`.");
    }

    [Test]
    public void NivaraChat_MainModesAndDelegatedSurfaces_MatchDeclaredContract()
    {
        var cli = ReadRepoFile("samples/NivaraChat/NivaraChatCli.cs");
        var program = ReadRepoFile("samples/NivaraChat/Program.cs");
        var smollm = ReadRepoFile("samples/NivaraChat/SmolLM/SmollmMode.cs");
        var qwen = ReadRepoFile("samples/NivaraChat/Qwen/QwenMode.cs");
        var transformer = ReadRepoFile("samples/NivaraChat/Transformer/TransformerMode.cs");
        var chatMode = ReadRepoFile("samples/NivaraChat/Modes/ChatMode.cs");
        var matrix = ReadRepoFile("samples/NivaraChat/SupportMatrix.cs");

        var expectedMainModes = new[]
        {
            "--train", "--workflow", "--interactive", "--agents", "--handoff", "--tools", "--critic",
            "--embed", "--rag", "--rag-adaptive", "--rag-adaptive-eval", "--rag-agent", "--rag-multiview",
            "--rag-eval", "--rag-learn", "--rag-space", "--intent-train", "--intent", "--online-learning",
        };

        foreach (var mode in expectedMainModes)
        {
            Assert.That(cli, Does.Contain($"[\"{mode}\"]"), $"NivaraChatCli.BuildModes() missing main mode '{mode}'.");
            Assert.That(program, Does.Contain($"case \"{mode}\""), $"Program.cs dispatch missing main mode '{mode}'.");
            Assert.That(matrix, Does.Contain($"\"{mode}\""), $"SupportMatrix missing main mode '{mode}'.");
        }

        foreach (var delegated in new[] { "--tinyshakespeare", "--smollm", "--qwen", "--chat" })
        {
            Assert.That(cli, Does.Contain($"[\"{delegated}\"]"), $"NivaraChatCli.BuildModes() missing delegated mode '{delegated}'.");
            Assert.That(program, Does.Contain($"case \"{delegated}\""), $"Program.cs dispatch missing delegated mode '{delegated}'.");
            var name = delegated.TrimStart('-');
            Assert.That(matrix, Does.Contain($"\"{name}\""),
                $"SupportMatrix missing delegated surface '{delegated}'.");
        }

        // SmolLM submodes / knobs (Silk-advertised surface)
        foreach (var token in new[] { "\"chat\"", "\"plain\"" })
            Assert.That(smollm, Does.Contain(token), $"SmollmMode missing expected submode token {token}.");
        foreach (var token in new[] { "--silk", "--precision", "--quantization", "--flash-decode", "--flash-decode-kv-chunk", "--kv-cache", "--no-kv-cache", "--adapter", "--merge-adapter" })
            Assert.That(smollm, Does.Contain(token), $"SmollmMode missing knob token '{token}'.");

        // Qwen submodes / knobs (Silk-advertised surface)
        foreach (var token in new[] { "tools-weather", "tools-nivara", "tools-space", "chat", "plain", "ecommerce-extract", "worklog" })
            Assert.That(qwen, Does.Contain(token), $"QwenMode missing expected submode token '{token}'.");
        foreach (var token in new[] { "--silk", "--precision", "--quantization", "--flash-decode", "--flash-decode-kv-chunk", "--kv-cache", "--no-kv-cache", "--adapter", "--merge-adapter" })
            Assert.That(qwen, Does.Contain(token), $"QwenMode missing knob token '{token}'.");

        // TinyShakespeare (Silk-advertised surface)
        foreach (var token in new[] { "--silk", "--kv-cache", "--no-kv-cache" })
            Assert.That(transformer, Does.Contain(token), $"TransformerMode missing knob token '{token}'.");

        // --chat (Silk-advertised local GGUF/HF chat surface, Phase 1)
        foreach (var token in new[] { "--model", "--tokenizer", "--template", "--text", "--max-new-tokens", "--temperature", "--top-p", "--seed", "--kv-cache", "--no-kv-cache", "--silk" })
            Assert.That(chatMode, Does.Contain(token), $"ChatMode missing knob token '{token}'.");
    }

    [Test]
    public void NivaraChat_SilkAdvertisedSurfaces_AreCoveredByMatrixReadmeAndParityDoc()
    {
        var matrix = ReadRepoFile("samples/NivaraChat/SupportMatrix.cs");
        var readme = ReadRepoFile("samples/NivaraChat/README.md");
        var doc = ReadRepoFile("docs/SILK-PARITY.md");

        foreach (var surface in new[] { "RAG", "SmolLM", "Qwen", "TinyShakespeare", "Laya" })
        {
            Assert.That(matrix, Does.Contain(surface).IgnoreCase,
                $"NivaraChat SupportMatrix missing Silk-advertised surface '{surface}'.");
            Assert.That(readme, Does.Contain(surface).IgnoreCase,
                $"NivaraChat README missing Silk-advertised surface '{surface}'.");
        }

        foreach (var token in new[]
        {
            "rag-adaptive",
            "rag-adaptive-eval",
            "smollm",
            "qwen",
            "tinyshakespeare",
            "Laya",
            "--precision",
            "--quantization",
            "--flash-decode",
            "--adapter",
            "--merge-adapter",
            "--kv-cache",
            "No silent fallback",
        })
        {
            Assert.That(readme, Does.Contain(token).IgnoreCase,
                $"NivaraChat README matrix missing expected contract token '{token}'.");
        }

        // SILK-PARITY knob contract section already carries NivaraChat rows; keep the key surface names present.
        foreach (var token in new[] { "NivaraChat", "smollm", "qwen", "tinyshakespeare" })
        {
            Assert.That(doc, Does.Contain(token).IgnoreCase,
                $"docs/SILK-PARITY.md missing NivaraChat surface token '{token}'.");
        }
    }

    [Test]
    public void NivaraGpt_SilkParityContract_And_MicroGpt_CpuOnlyContract_SourceTokensPresent()
    {
        var gptProgram = ReadRepoFile("samples/NivaraGpt/Program.cs");
        var microProgram = ReadRepoFile("samples/MicroGpt/Program.cs");
        var gptReadme = ReadRepoFile("samples/NivaraGpt/README.md");
        var microReadme = ReadRepoFile("samples/MicroGpt/README.md");
        var gptCsproj = ReadRepoFile("samples/NivaraGpt/NivaraGpt.csproj");
        var microCsproj = ReadRepoFile("samples/MicroGpt/MicroGpt.csproj");
        var parityDoc = ReadRepoFile("docs/SILK-PARITY.md");
        var evidenceDoc = ReadRepoFile("docs/SILK-PARITY-EVIDENCE.md");

        // NivaraGpt: native Silk path (same model class/config, no BatchedTransformer bridge).
        foreach (var token in new[]
        {
            "--silk",
            "Unknown option",
            "SilkNivaraGptSession",
            "NivaraGptConfig",
            "ToSilkWeights",
            "same NivaraGptModel class/weights/config as CPU",
            "avoids the BatchedTransformer bridge shortcut",
        })
        {
            Assert.That(gptProgram, Does.Contain(token),
                $"NivaraGpt Program.cs missing native Silk parity contract token '{token}'.");
        }
        Assert.That(gptProgram, Does.Not.Contain("BatchedTransformer<float>"),
            "NivaraGpt Program.cs must not use BatchedTransformer bridge for --silk.");
        Assert.That(gptProgram, Does.Not.Contain("SilkTinyShakespeareTrainer"),
            "NivaraGpt Program.cs must not use TinyShakespeare trainer bridge for --silk.");

        // MicroGpt: intentionally CPU-only faithful Karpathy runtime reference (no Silk path).
        foreach (var token in new[]
        {
            "--silk",
            "SilkTinyShakespeareSession",
            "SilkTinyShakespeareTrainer",
            "TinyShakespeareConfig",
            "BatchedTransformer",
            "Nivara.Silk",
            "RunSilk",
        })
        {
            Assert.That(microProgram, Does.Not.Contain(token),
                $"MicroGpt Program.cs must not contain Silk token '{token}' (MicroGpt is CPU-only by design).");
        }
        foreach (var token in new[]
        {
            "Unknown option",
            "faithful Karpathy CPU-only reference",
        })
        {
            Assert.That(microProgram, Does.Contain(token),
                $"MicroGpt Program.cs missing CPU-only contract token '{token}'.");
        }

        Assert.That(gptReadme, Does.Contain("--silk"), "NivaraGpt README missing --silk.");
        Assert.That(gptReadme, Does.Contain("OpenCL").IgnoreCase, "NivaraGpt README missing OpenCL/Silk availability note.");
        Assert.That(microReadme, Does.Not.Contain("--silk"),
            "MicroGpt README must not advertise --silk (MicroGpt is CPU-only by design).");
        Assert.That(microReadme, Does.Contain("CPU-only").IgnoreCase,
            "MicroGpt README must state CPU-only intent.");
        Assert.That(microReadme, Does.Contain("NivaraGpt").IgnoreCase,
            "MicroGpt README must point to NivaraGpt for the Silk GPT path.");

        Assert.That(gptCsproj, Does.Contain("Nivara.Extensions.csproj"),
            "NivaraGpt csproj must reference Nivara.Extensions for Silk path.");
        Assert.That(microCsproj, Does.Not.Contain("Nivara.Extensions.csproj"),
            "MicroGpt csproj must not reference Nivara.Extensions (MicroGpt is CPU-only by design).");

        foreach (var token in new[]
        {
            "NivaraGpt** now has a native `--silk` path",
            "MicroGpt** is intentionally CPU-only",
            "samples/NivaraGpt/Program.cs",
            "samples/MicroGpt/Program.cs",
            "Tracked in #1865",
        })
        {
            Assert.That(parityDoc, Does.Contain(token),
                $"docs/SILK-PARITY.md missing NivaraGpt/MicroGpt contract token '{token}'.");
        }

        Assert.That(parityDoc, Does.Contain("samples/NivaraGpt").And.Contain("Supported (best-effort / documented limits)"),
            "docs/SILK-PARITY.md must list NivaraGpt as supported (best-effort / documented limits).");
        Assert.That(parityDoc, Does.Contain("samples/MicroGpt").And.Contain("Not supported (by design)"),
            "docs/SILK-PARITY.md must list MicroGpt as not supported (by design) for Silk.");

        Assert.That(parityDoc, Does.Not.Contain("| samples/NivaraGpt | Yes (GPT sample, CPU-only by source/README scan) | No Silk CLI/source path found"),
            "docs/SILK-PARITY.md must not keep NivaraGpt marked as no-Silk/CPU-only.");
        Assert.That(parityDoc, Does.Not.Contain("| samples/MicroGpt | Yes (per-position Karpathy-style GPT, CPU path unchanged) | Yes (`--silk`"),
            "docs/SILK-PARITY.md must not keep MicroGpt marked as Silk-supported.");

        foreach (var token in new[]
        {
            "NivaraGpt / MicroGpt (Silk parity scope, best-effort)",
            "MicroGpt (CPU-only, intentional exception)",
            "Tracked in #1865",
        })
        {
            Assert.That(evidenceDoc, Does.Contain(token),
                $"docs/SILK-PARITY-EVIDENCE.md missing NivaraGpt/MicroGpt evidence token '{token}'.");
        }

        Assert.That(evidenceDoc, Does.Not.Contain("NivaraGpt / MicroGpt (no Silk parity claim)"),
            "docs/SILK-PARITY-EVIDENCE.md must not keep stale no-Silk-claim heading.");
        Assert.That(evidenceDoc, Does.Not.Contain("| samples/MicroGpt | Yes (per-position Karpathy-style GPT; unchanged) | Yes (--silk, F32 TinyShakespeare Silk runner"),
            "docs/SILK-PARITY-EVIDENCE.md must not keep MicroGpt marked as Silk-supported.");
    }

    static string RunChatMatrix()
    {
        var dllPath = ResolveSampleDllPath("NivaraChat.dll");
        Assert.That(File.Exists(dllPath), Is.True,
            $"NivaraChat.dll was not found at {dllPath}. Build the solution before testing "
            + "(e.g. 'dotnet build Nivara.slnx -c Release') so the sample DLL is produced.");
        var (exitCode, stdOut, stdErr) = RunDotNet(dllPath, ["matrix"]);
        Assert.That(exitCode, Is.EqualTo(0),
            $"`dotnet {dllPath} matrix` failed.{Environment.NewLine}stderr:{Environment.NewLine}{stdErr}");
        return stdOut;
    }

    [Test]
    public void TrainingEvidenceManifests_ExistAndContainRequiredContractMarkers()
    {
        var evidencesDir = Path.Combine(RepoRoot, "release", "vCurrent", "silk-parity-evidences");
        var required = new[]
        {
            "distilbert-finetuning.md",
            "laya-head-training.md",
            "modernbert-head-training.md",
            "tinyshakespeare-training.md",
            "causal-lm-lora-training.md",
            "gpu-text-classifiers.md"
        };

        foreach (var name in required)
        {
            var path = Path.Combine(evidencesDir, name);
            Assert.That(File.Exists(path), Is.True, $"Missing training evidence manifest: {path}");

            var text = File.ReadAllText(path);
            Assert.That(text, Does.Contain("staging / not a release claim"), $"{name}: must be marked staging/not a release claim");
            Assert.That(text, Does.Contain("## Claim boundary"), $"{name}: missing Claim boundary section");
            Assert.That(text, Does.Contain("## CPU-parity contract"), $"{name}: missing CPU-parity contract section");
            Assert.That(text, Does.Contain("## Canonical metadata"), $"{name}: missing Canonical metadata section");
            Assert.That(text, Does.Contain("## Gaps blocking promotion"), $"{name}: missing Gaps blocking promotion section");
            Assert.That(text, Does.Contain("device/driver"), $"{name}: must mention device/driver evidence");
            Assert.That(text, Does.Contain("release/vCurrent/"), $"{name}: must reference release/vCurrent staging path");
        }
    }

    static string ResolveSampleDllPath(string dllName)
    {
        var inBin = Path.Combine(AppContext.BaseDirectory, dllName);
        if (File.Exists(inBin)) return inBin;

        var sampleName = Path.GetFileNameWithoutExtension(dllName);
        var baseDir = AppContext.BaseDirectory;
        foreach (var config in new[] { "Release", "Debug" })
        {
            var candidate = Path.GetFullPath(Path.Combine(baseDir, "..", "..", "..", "..", "..",
                "samples", sampleName, "bin", config, "net11.0", dllName));
            if (File.Exists(candidate)) return candidate;
        }

        return inBin;
    }

    static string FindRepoRoot()
    {
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir != null && !File.Exists(Path.Combine(dir.FullName, "Nivara.slnx")))
            dir = dir.Parent;
        return dir?.FullName ?? throw new DirectoryNotFoundException("Could not locate repo root (Nivara.slnx).");
    }
}





