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
