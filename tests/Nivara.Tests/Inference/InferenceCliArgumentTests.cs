using NUnit.Framework;
using System.Diagnostics;

namespace Nivara.Tests.Inference;

/// <summary>
/// Gate for the argument surface of <c>NivaraInference</c> (#581). It spawns the built sample
/// (<c>dotnet NivaraInference.dll</c>) once per rejected arg set and asserts the guard's observable
/// contract: exit code <c>1</c> and the message on stderr. Asserting the message — not only the exit
/// code — is what makes the gate real: a removed guard falls through to a different exit-1 path
/// (unknown model, or the model-file check), so the code alone would still be <c>1</c>.
/// <para>
/// <b>Coverage.</b> Every reject the CLI owns is asserted here: the <c>--seq</c>/<c>--warmup</c>/
/// <c>--iters</c> scope (#474), the <c>--precision</c>/<c>--seed</c>/<c>--teacher-examples</c> values
/// (#479), the <c>--teacher-examples</c>/<c>--seed</c>/
/// <c>--force</c> scope (#571), the unknown model and the per-model mode allow-list (#587), the
/// narrow <c>--precision</c> consumed by the selected run (#586), the strict <c>--simd-widen</c>
/// scope (#591), the <c>native</c> precision's <c>smollm</c>/<c>qwen</c>/<c>laya</c> scope, and the
/// <c>--plain</c>/<c>--text</c>/<c>--no-kv-cache</c>/<c>--synthetic-weights</c>
/// scopes (#580), the real-weights <c>smollm --profile</c> reject (#1647), the
/// <c>qwen --gguf profile</c> reject without <c>--silk</c> (#1843: the GGUF Silk path profiles per
/// phase, the CPU path has none, so it is rejected rather than silently benchmarked), the <c>--flash-decode</c>/<c>--flash-decode-kv-chunk</c> value/scope/silent-ignore rejects (#1497), the <c>--quantization</c> value/scope/model rejects (#1856), the <c>--blas</c>/<c>--threads</c>/<c>--blas-threads</c> rejects (#1119), the vision <c>--tolerance</c> value guard (#1860), plus the <c>decision</c> surface (mode allow-list, GPU scope, explicit-precision-rejected-for-HTTP-engines,
/// and the <c>--url</c>, <c>--model</c>, engine-positional and benchmark scope). The <c>decision</c>
/// happy path is
/// deliberately not gated: it needs a live decision-model server. #589 requires each reject to be
/// observable before the first disk touch, so the ordering cases and the <c>qwen</c> happy paths use
/// <c>qwen</c> and the mode cases pin the message, not the exit code — a guard that fell through to
/// the model-file check would exit <c>1</c> with a different message.
/// </para>
/// <para>
/// <b>No checkpoint in reach.</b> The sample resolves a model directory against its working directory
/// (<c>samples/data/&lt;model&gt;/model.safetensors</c>). The qwen checkpoint is gitignored, which is
/// exactly what lets a developer keep the one the benchmark workflow asks for, so spawning the sample
/// from the repository root made the qwen happy paths load the weights and run real generation
/// instead of reaching the model-file check. Every invocation therefore runs in an empty temporary
/// directory, which makes "no checkpoint is present" a property of this gate rather than of the
/// machine it runs on.
/// </para>
/// </summary>
[TestFixture]
public class InferenceCliArgumentTests
{
    readonly record struct CliResult(int ExitCode, string StdOut, string StdErr);

    // Host-adaptive: cold `dotnet` startup for this heavy sample can exceed a fixed 30 s on a slow
    // machine even though the CLI itself is correct. Calibrated in TheSampleMustBeBuilt (see below).
    // NIVARA_CLI_TIMEOUT_MS overrides the bound absolutely; NIVARA_CLI_TIMEOUT_MULTIPLIER scales it.
    static int ProcessTimeoutMs = 30_000;
    const string ModelLookupMessage = "Model file not found";

    static readonly string DllPath = ResolveDllPath("NivaraInference.dll");

    static string ResolveDllPath(string dllName)
    {
        var inBin = Path.Combine(AppContext.BaseDirectory, dllName);
        if (File.Exists(inBin)) return inBin;

        // Wave 5 removed the CLI ProjectReference from Nivara.Tests, so the DLL is no longer
        // copied into the test output. Fall back to the sample's own build output.
        var sampleName = Path.GetFileNameWithoutExtension(dllName);
        var baseDir = AppContext.BaseDirectory;
        foreach (var config in new[] { "Release", "Debug" })
        {
            var candidate = Path.GetFullPath(Path.Combine(baseDir, "..", "..", "..", "..", "..",
                "samples", sampleName, "bin", config, "net11.0", dllName));
            if (File.Exists(candidate)) return candidate;
        }

        return inBin; // preserve the original failure message path
    }

    // The sample resolves the model directory against its working directory
    // (samples/data/<model>/model.safetensors), so spawning it with the repository as the working
    // directory made this gate depend on which checkpoints the developer keeps: the qwen happy paths
    // below observe "Model file not found" as the deepest reachable point, and a real checkpoint turns
    // that one-second exit into a full generation run. Every invocation runs in an empty directory, so
    // "no checkpoint is present" is a property of the gate rather than of the machine it runs on.
    static readonly string CliWorkingDirectory = CreateEmptyWorkingDirectory();

    [OneTimeSetUp]
    public void TheSampleMustBeBuilt()
    {
        Assert.That(File.Exists(DllPath), Is.True,
            $"NivaraInference.dll was not found at {DllPath}. Build the solution before testing "
            + "(e.g. 'dotnet build Nivara.slnx -c Release') so the sample DLL is produced.");

        // Calibrate the per-process timeout to this host's cold-start speed: run the usage path once
        // (no model load) and give the real invocations a 10x margin over that, floored at 30 s. This
        // keeps the gate on CI's 30 s bound while not reporting a false failure on a slow machine.
        // The gate's assertions are functional (exit code + stderr message), not timing, so it is
        // deliberately NOT marked [Category("Performance")] — categorising it would drop the
        // argument-surface gate from CI's filtered suite.
        int canaryMs = MeasureCanary();
        int calibrated = Math.Max(30_000, canaryMs * 10);
        if (int.TryParse(Environment.GetEnvironmentVariable("NIVARA_CLI_TIMEOUT_MS"), out int overrideMs)
            && overrideMs > 0)
            calibrated = Math.Max(calibrated, overrideMs);
        if (double.TryParse(Environment.GetEnvironmentVariable("NIVARA_CLI_TIMEOUT_MULTIPLIER"),
                            out double multiplier) && multiplier > 0)
            calibrated = (int)(calibrated * multiplier);
        ProcessTimeoutMs = calibrated;
    }

    [OneTimeTearDown]
    public void RemoveCliWorkingDirectory() => Directory.Delete(CliWorkingDirectory, recursive: true);

    [Test]
    public void SeqWarmupIters_OnNonModernBertModel_Rejected()
    {
        // --seq names a shape, so it stays modernbert-only; --warmup / --iters parameterize the
        // sampling protocol, which #676 opened to 'decision benchmark' and f6874e61 opened to
        // 'minilm benchmark' as well.
        AssertRejected(Run("minilm", "benchmark", "--seq", "128"),
            "--seq is an option of 'modernbert benchmark' only");
        AssertRejected(Run("decision", "benchmark", "--seq", "128"),
            "--seq is an option of 'modernbert benchmark' only");
    }

    /// <summary>
    /// <c>decision benchmark</c> and <c>minilm benchmark</c> take <c>--warmup</c>/<c>--iters</c>
    /// (#676 / f6874e61). The proof that they clear the scope guard is a rejection at the *next*
    /// guard — value validation, or the benchmark-mode gate — which runs before any model/HTTP
    /// dispatch.
    /// </summary>
    [Test]
    public void WarmupIters_OnDecisionBeyondItsScope_Rejected()
    {
        Assert.Multiple(() =>
        {
            AssertRejected(Run("decision", "benchmark", "--warmup", "0"), "--warmup expects a positive integer");
            AssertRejected(Run("decision", "benchmark", "--iters", "0"), "--iters expects a positive integer");
            AssertRejected(Run("decision", "--warmup", "2"), "--warmup / --iters need the 'benchmark' mode; got 'decision'");
            AssertRejected(Run("decision", "--iters", "2"), "--warmup / --iters need the 'benchmark' mode; got 'decision'");
        });
    }

    [Test]
    public void WarmupIters_OnMinilmBeyondItsScope_Rejected()
    {
        Assert.Multiple(() =>
        {
            AssertRejected(Run("minilm", "benchmark", "--warmup", "0"), "--warmup expects a positive integer");
            AssertRejected(Run("minilm", "benchmark", "--iters", "0"), "--iters expects a positive integer");
            AssertRejected(Run("minilm", "--warmup", "2"), "--warmup / --iters need the 'benchmark' mode; got 'minilm'");
            AssertRejected(Run("minilm", "--iters", "2"), "--warmup / --iters need the 'benchmark' mode; got 'minilm'");
        });
    }

    [Test]
    public void SeqWarmupIters_OnModernBertWithoutBenchmarkMode_Rejected()
    {
        const string expected = "need the 'benchmark' mode; got 'modernbert'";
        AssertRejected(Run("modernbert", "--seq", "128"), expected);
        AssertRejected(Run("modernbert", "--warmup", "2"), expected);
        AssertRejected(Run("modernbert", "--iters", "2"), expected);
    }

    [Test]
    public void Seq_NonPositiveLength_Rejected() =>
        AssertRejected(Run("modernbert", "benchmark", "--seq", "0"), "--seq expects positive integers");

    [Test]
    public void Seq_LargeLengthOnCpu_NoLongerHitsDenseMaskCap() =>
        AssertRejected(Run("modernbert", "benchmark", "--seq", "4096", "--warmup", "0"),
            "--warmup expects a positive integer");

    [Test]
    public void Seq_MissingValue_Rejected() =>
        AssertRejected(Run("modernbert", "benchmark", "--seq"), "--seq needs a value.");

    [Test]
    public void Warmup_InvalidValue_Rejected()
    {
        const string expected = "--warmup expects a positive integer";
        AssertRejected(Run("modernbert", "benchmark", "--warmup", "0"), expected);
        AssertRejected(Run("modernbert", "benchmark", "--warmup", "x"), expected);
    }

    [Test]
    public void Iters_InvalidValue_Rejected()
    {
        const string expected = "--iters expects a positive integer";
        AssertRejected(Run("modernbert", "benchmark", "--iters", "0"), expected);
        AssertRejected(Run("modernbert", "benchmark", "--iters", "x"), expected);
    }

    [Test]
    public void Precision_UnparseableValue_Rejected() =>
        AssertRejected(Run("minilm", "--precision", "foo"),
            "--precision expects f32, bf16, fp16 or native; got 'foo'.");

    [Test]
    public void Precision_MissingValue_Rejected() =>
        AssertRejected(Run("minilm", "--precision"), "--precision needs a value");

    [Test]
    public void Seed_UnparseableValue_Rejected() =>
        AssertRejected(Run("qwen", "distill", "--seed", "abc"), "--seed expects an integer; got 'abc'.");

    [Test]
    public void TeacherExamples_UnparseableValue_Rejected() =>
        AssertRejected(Run("qwen", "distill", "--teacher-examples", "abc"),
            "--teacher-examples expects an integer; got 'abc'.");

    [Test]
    public void Seed_MissingValue_Rejected() =>
        AssertRejected(Run("qwen", "distill", "--seed"), "--seed needs a value.");

    [Test]
    public void TeacherExamplesSeedForce_OnNonQwenModel_Rejected()
    {
        const string expected = "are options of 'qwen distill' only; no other model takes them.";
        AssertRejected(Run("minilm", "--seed", "5"), expected);
        AssertRejected(Run("minilm", "--teacher-examples", "3"), expected);
        AssertRejected(Run("minilm", "--force"), expected);
    }

    [Test]
    public void TeacherExamplesSeedForce_OnQwenWithoutDistillMode_Rejected()
    {
        const string expected = "need the 'distill' mode; got 'qwen'";
        AssertRejected(Run("qwen", "--seed", "5"), expected);
        AssertRejected(Run("qwen", "--teacher-examples", "3"), expected);
        AssertRejected(Run("qwen", "--force"), expected);
    }

    [Test]
    public void QwenDistill_WithAllThreeFlags_PassesValidation()
    {
        CliResult result = Run("qwen", "distill", "--precision", "f32", "--seed", "7", "--teacher-examples", "3", "--force");

        // Validation passed: the run reached the weight load, which is the deepest point observable
        // without a real Qwen checkpoint (distill determinism is #577).
        Assert.That(result.StdErr, Does.Contain(ModelLookupMessage));
        Assert.That(result.StdErr, Does.Not.Contain("are options of 'qwen distill' only"));
        Assert.That(result.StdErr, Does.Not.Contain("need the 'distill' mode"));
        Assert.That(result.StdErr, Does.Not.Contain("expects an integer"));
        Assert.That(result.StdErr, Does.Not.Contain("needs a value"));
    }

    [Test]
    public void UnknownModel_Rejected() =>
        AssertRejected(Run("bogus"), "Unknown model type: bogus");

    /// <summary>
    /// The usage path: no model, or <c>-h</c>/<c>--help</c>, prints the usage block to stdout and
    /// exits non-zero. stdout, not stderr — the usage is not an error message.
    /// </summary>
    [Test]
    public void Help_AndEmptyModel_PrintUsageAndExitNonZero()
    {
        Assert.Multiple(() =>
        {
            foreach (string[] args in HelpCases)
            {
                CliResult result = Run(args);
                Assert.That(result.ExitCode, Is.EqualTo(1),
                    $"'{string.Join(' ', args)}' should exit 1");
                Assert.That(result.StdOut, Does.Contain("Usage: NivaraInference"),
                    $"'{string.Join(' ', args)}' should print the usage block");
            }
        });
    }

    /// <summary>
    /// #587, generalised to every model: an unrecognised mode used to fall through to the model's
    /// default runner (the vision models printed "Image not found" and exited 0). The vision message
    /// names the image-path escape hatch; every other model lists its keywords.
    /// </summary>
    [Test]
    public void UnknownMode_RejectedOnEveryModel()
    {
        Assert.Multiple(() =>
        {
            foreach ((string[] args, string expected) in UnknownModeCases)
                AssertRejected(Run(args), expected);
        });
    }

    [Test]
    public void UnknownMode_RejectedBeforeModelFileLookup()
    {
        // 'minilm' weights may be present in a developer workspace but not on CI; the mode guard must
        // fire before the model-file check either way, or the message would differ between the two.
        CliResult result = Run("minilm", "garbag");
        Assert.That(result.StdErr, Does.Not.Contain(ModelLookupMessage));
        AssertRejected(result, "Unsupported mode 'garbag' for 'minilm'");
    }

    /// <summary>
    /// #586: a narrow <c>--precision</c> is only meaningful where the dispatch selects a narrow
    /// runner. The vision models have no bf16/fp16 path, and laya/modernbert <c>compare</c> are
    /// F32-only, so the flag there loaded BF16/Half weights and then ran F32.
    /// </summary>
    [Test]
    public void NarrowPrecision_OnRunThatDoesNotConsumeIt_Rejected()
    {
        Assert.Multiple(() =>
        {
            foreach ((string[] args, string expected) in NarrowPrecisionCases)
                AssertRejected(Run(args), expected);
        });
    }

    [Test]
    public void QwenPrecision_Rejected()
    {
        // bf16 remains restricted to benchmark/distill (teacher inference) on CPU; fp16 is
        // rejected for Qwen. Default/native qwen paths remain valid.
        AssertRejected(Run("qwen", "--precision", "bf16"),
            "bf16 supports only the 'benchmark' and 'distill' modes");
        AssertRejected(Run("qwen", "--precision", "fp16"),
            "fp16 is not supported for the qwen mode - Half's range/precision");
        // distill teacher inference honors precision switches; fp16 stays rejected.
        AssertRejected(Run("qwen", "distill", "--precision", "fp16"),
            "fp16 is not supported for the qwen mode - Half's range/precision");
    }

    /// <summary>
    /// #1222: qwen --silk now runs the BF16 device path on native/default instead of coercing to
    /// the F32 device path. These cases pin the new routing at the CLI seam (no GPU/checkpoint).
    /// </summary>
    [Test]
    public void QwenSilk_NativeDefault_RunsBf16DevicePath()
    {
        CliResult result = Run("qwen", "--silk");
        Assert.That(result.StdErr, Does.Contain("Model file not found"),
            $"'qwen --silk' should reach the weight load; stderr:{Environment.NewLine}{result.StdErr}");
        Assert.That(result.StdOut + result.StdErr, Does.Not.Contain("1219"),
            $"'qwen --silk' should no longer print the #1219 coercion note; output:{Environment.NewLine}{result.StdOut}{result.StdErr}");
        Assert.That(result.StdOut + result.StdErr, Does.Not.Contain("runs the F32 device path"),
            $"'qwen --silk' should no longer coerce native to the F32 device path; output:{Environment.NewLine}{result.StdOut}{result.StdErr}");
    }

    [Test]
    public void QwenSilk_Bf16Precision_AcceptedForNonDistillModes()
    {
        Assert.Multiple(() =>
        {
            foreach (string[] args in new[] { new[] { "qwen", "--silk", "--precision", "bf16" },
                                             new[] { "qwen", "--silk", "--precision", "bf16", "tools" },
                                             new[] { "qwen", "--silk", "--precision", "bf16", "benchmark" } })
            {
                CliResult result = Run(args);
                string label = string.Join(' ', args);
                Assert.That(result.StdErr, Does.Contain("Model file not found"),
                    $"'{label}' should reach the weight load; stderr:{Environment.NewLine}{result.StdErr}");
                Assert.That(result.StdErr, Does.Not.Contain("precision"),
                    $"'{label}' should not be rejected by a precision guard; stderr:{Environment.NewLine}{result.StdErr}");
            }
        });
    }

    [Test]
    public void QwenDistill_TeacherInferencePrecision_Accepted()
    {
        Assert.Multiple(() =>
        {
            foreach (string[] args in new[]
            {
                new[] { "qwen", "distill", "--precision", "f32" },
                new[] { "qwen", "distill", "--precision", "bf16" },
                new[] { "qwen", "distill", "--precision", "native" },
                new[] { "qwen", "--silk", "distill", "--precision", "f32" },
                new[] { "qwen", "--silk", "distill", "--precision", "bf16" },
                new[] { "qwen", "--silk", "distill", "--precision", "native" },
            })
            {
                CliResult result = Run(args);
                string label = string.Join(' ', args);
                Assert.That(result.StdErr, Does.Contain("Model file not found"),
                    $"'{label}' should reach the weight load; stderr:{Environment.NewLine}{result.StdErr}");
                Assert.That(result.StdErr, Does.Not.Contain("requires widened F32 weights"),
                    $"'{label}' should not hit the old distill F32-only guard; stderr:{Environment.NewLine}{result.StdErr}");
                Assert.That(result.StdErr, Does.Not.Contain("precision error"),
                    $"'{label}' should not be rejected by a precision guard; stderr:{Environment.NewLine}{result.StdErr}");
            }
        });
    }

    [Test]
    public void QwenSilk_F32Precision_Unchanged()
    {
        CliResult result = Run("qwen", "--silk", "--precision", "f32", "tools");
        Assert.That(result.StdErr, Does.Contain("Model file not found"),
            $"'qwen --silk --precision f32 tools' should reach the weight load; stderr:{Environment.NewLine}{result.StdErr}");
    }

    /// <summary>
    /// <c>native</c> is not a compute dtype but the shape of a whole run (storage dtype stays the
    /// checkpoint's, compute is F32), so it is defined only for the checkpoint it was written
    /// against. SmolLM-135M is that model; every other run rejects the spelling before the weight
    /// load, so the message — not just the exit code — names the scope.
    /// </summary>
    [Test]
    public void NativePrecision_OnNonSmolLMModel_Rejected()
    {
        Assert.Multiple(() =>
        {
            AssertRejected(Run("minilm", "--precision", "native"), "--precision native is a 'smollm'/'qwen'/'laya' option only");
            AssertRejected(Run("mobilenet_v2", "--precision", "native"), "--precision native is a 'smollm'/'qwen'/'laya' option only");
            AssertRejected(Run("modernbert", "--precision", "native"), "--precision native is a 'smollm'/'qwen'/'laya' option only");
            // #1714: embeddinggemma2 is f32-only (no native path).
            AssertRejected(Run("embeddinggemma2", "--precision", "native"), "--precision native is a 'smollm'/'qwen'/'laya' option only");
            AssertRejected(Run("embeddinggemma2", "--silk", "--precision", "native"), "--precision native is a 'smollm'/'qwen'/'laya' option only");
        });

        // laya now accepts native: reaches the weight load.
        CliResult layaNative = Run("laya", "--precision", "native");
        Assert.That(layaNative.StdErr, Does.Contain(ModelLookupMessage));

        // laya now accepts native on Silk: runs the F16 device path, no F32 note.
        CliResult layaSilk = Run("laya", "--silk");
        Assert.That(layaSilk.StdErr, Does.Contain(ModelLookupMessage),
            $"'laya --silk' should reach the weight load; stderr:{Environment.NewLine}{layaSilk.StdErr}");
        Assert.That(layaSilk.StdOut + layaSilk.StdErr, Does.Not.Contain("runs the F32 device path"),
            $"'laya --silk' should no longer print the F32 device-path note; output:{Environment.NewLine}{layaSilk.StdOut}{layaSilk.StdErr}");
    }

    /// <summary>
    /// <c>smollm ab</c> exists to compare the scalar and SIMD widen kernels inside one narrow dtype,
    /// which needs a single dtype for storage and compute. Native storage has no such pair, so the
    /// mode names its own dtype rather than silently running a different model shape than asked for.
    /// </summary>
    [Test]
    public void NativePrecision_AbMode_Rejected() =>
        AssertRejected(Run("smollm", "ab", "--precision", "native"),
            "--precision native has no 'ab' mode");

    /// <summary>
    /// The accepted side of the same surface: a bare <c>smollm</c> now means native (BF16 storage,
    /// F32 compute), and every spelling that keeps a documented meaning still reaches the weight
    /// load. The gate runs outside the repository, so "Model file not found" is the deepest point it
    /// can observe — the assertion is that no precision guard fires first.
    /// </summary>
    [Test]
    public void SmolLMAcceptedPrecisions_ReachTheModelFileLookup()
    {
        Assert.Multiple(() =>
        {
            foreach (string[] args in AcceptedSmolLMCases)
            {
                CliResult result = Run(args);
                string label = string.Join(' ', args);
                Assert.That(result.StdErr, Does.Contain(ModelLookupMessage),
                    $"'{label}' should reach the weight load; stderr:{Environment.NewLine}{result.StdErr}");
                Assert.That(result.StdErr, Does.Not.Contain("precision"),
                    $"'{label}' should not be rejected by a precision guard; stderr:{Environment.NewLine}{result.StdErr}");
            }
        });
    }

    /// <summary>
    /// #1714: embeddinggemma2 supports only default + benchmark on CPU/Silk (f32-only). Accepted
    /// combinations must pass CLI validation and reach Gemma dispatch (not the common model-file
    /// lookup path — Gemma opens its own model directory). We assert dispatch was reached by
    /// checking the Gemma banner and absence of validation-guard rejections.
    /// </summary>
    [Test]
    public void EmbeddingGemma2_AcceptedModes_ReachDispatch()
    {
        string[][] accepted =
        [
            ["embeddinggemma2"],
            ["embeddinggemma2", "benchmark"],
            ["embeddinggemma2", "--silk"],
            ["embeddinggemma2", "--silk", "benchmark"],
            ["embeddinggemma2", "benchmark", "--silk"],
        ];

        Assert.Multiple(() =>
        {
            foreach (string[] args in accepted)
            {
                CliResult result = Run(args);
                string label = string.Join(' ', args);
                Assert.That(result.StdErr, Does.Not.Contain("Unsupported mode"),
                    $"'{label}' should not be rejected by mode validation; stderr:{Environment.NewLine}{result.StdErr}");
                Assert.That(result.StdErr, Does.Not.Contain("Unknown model type"),
                    $"'{label}' should be a known model; stderr:{Environment.NewLine}{result.StdErr}");
                Assert.That(result.StdOut + result.StdErr, Does.Not.Contain("no narrow-precision path"),
                    $"'{label}' should not be rejected by precision validation; output:{Environment.NewLine}{result.StdOut}{result.StdErr}");
                Assert.That(result.StdOut, Does.Contain("EmbeddingGemma-2-270m"),
                    $"'{label}' should reach embeddinggemma2 dispatch; stdout:{Environment.NewLine}{result.StdOut}{Environment.NewLine}stderr:{Environment.NewLine}{result.StdErr}");
            }
        });
    }

    /// <summary>
    /// The Silk phase: <c>--silk</c> is a second GPU backend whose model scope (the hand-authored
    /// kernels cover the BERT-family encoders, MiniLM and DistilBERT, and DistilBERT's classifier
    /// head) and mode scope are narrower than <c></c>'s, and it is F32-only. Each
    /// rejection is pinned by message for the same reason the ILGPU scopes are: a removed guard would
    /// fall through to a different exit-1 path and the exit code alone would still be <c>1</c>.
    /// </summary>
    [Test]
    public void SilkSmolLM_Precision_Rejected() =>
        AssertRejected(Run("smollm", "--silk", "--precision", "fp16"), "--silk fp16 is supported only for");

    /// <summary>
    /// #1350: CPU SmolLM fp16 (Half) generation is numerically unusable (10-bit mantissa
    /// cannot hold accumulating attention geometry across 30 layers -> NaN logits / all-pad
    /// collapse). Under the manual-car philosophy it fails up front rather than producing NaNs
    /// late. `smollm ab --precision fp16` is deliberately kept (kernel benchmarking only).
    /// </summary>
    [Test]
    public void SmolLMCpu_Fp16Generation_Rejected() =>
        AssertRejected(Run("smollm", "--precision", "fp16"), "SmolLM precision error: fp16 (Half) is not supported for SmolLM generation");

    /// <summary>
    /// Real-weights SmolLM has no dedicated profile path (unlike synthetic). Reject explicitly
    /// instead of silently routing to benchmark (#1647).
    /// </summary>
    [Test]
    public void SmolLMRealWeights_Profile_Rejected() =>
        AssertRejected(Run("smollm", "profile"),
            "--profile is not supported for real-weights smollm runs");

    [Test]
    public void SmolLMSilkRealWeights_Profile_Rejected() =>
        AssertRejected(Run("smollm", "--silk", "profile"),
            "--profile is not supported for real-weights smollm runs");

    [Test]
    public void Silk_RejectedBeforeModelFileLookup()
    {
        CliResult result = Run("smollm", "--silk", "ab");
        Assert.That(result.StdErr, Does.Not.Contain(ModelLookupMessage),
            "the --silk mode guard must run before the model-file check");
        AssertRejected(result, "--silk does not support mode 'ab' for 'smollm'");
    }

    [Test]
    public void SilkPrecisionCombination_Rejected() =>
        AssertRejected(Run("smollm", "--silk", "--precision", "fp16"), "--silk fp16 is supported only for");

    [Test]
    public void SilkUnsupportedMode_Rejected() =>
        AssertRejected(Run("smollm", "--silk", "ab"),
            "--silk does not support mode 'ab' for 'smollm'");

    /// <summary>
    /// <c>compare_diag</c> is not a Laya mode at all, so the general allow-list rejects it before
    /// the Silk mode guard. The Silk-specific message is what <c>modernbert --silk compare_diag</c>
    /// hits, because that mode exists on the CPU path.
    /// </summary>
    [Test]
    public void SilkLaya_CompareDiag_Rejected() =>
        AssertRejected(Run("laya", "--silk", "compare_diag"),
            "Unsupported mode 'compare_diag' for 'laya'");

    [Test]
    public void SilkModernBert_Fp16_Accepted() =>
        Assert.That(Run("modernbert", "--silk", "--precision", "fp16").StdErr, Does.Contain("Model file not found"));
    [Test]
    public void SilkModernBert_Fp16_Benchmark_Accepted() =>
        Assert.That(Run("modernbert", "--silk", "benchmark", "--precision", "fp16").StdErr, Does.Contain("Model file not found"));

    [Test]
    public void SilkLaya_Fp16_Accepted() =>
        Assert.That(Run("laya", "--silk", "--precision", "fp16").StdErr, Does.Contain("Model file not found"));
    [Test]
    public void SilkLaya_Fp16_Benchmark_Accepted() =>
        Assert.That(Run("laya", "--silk", "benchmark", "--precision", "fp16").StdErr, Does.Contain("Model file not found"));

    [Test]
    public void SilkMiniLm_Fp16_Accepted() =>
        Assert.That(Run("minilm", "--silk", "--precision", "fp16").StdErr, Does.Contain("Model file not found"));
    [Test]
    public void SilkDistilBert_Fp16_Accepted() =>
        Assert.That(Run("distilbert", "--silk", "--precision", "fp16").StdErr, Does.Contain("Model file not found"));
    [Test]
    public void SilkDistilBertSst_Fp16_Accepted() =>
        Assert.That(Run("distilbert_sst", "--silk", "--precision", "fp16").StdErr, Does.Contain("Model file not found"));

    /// <summary>
    /// #1646/#1649: Silk narrow benchmark must not silently widen to F32.
    /// BERT-family minilm/distilbert/distilbert_sst now have native narrow benchmark paths (reach weight load, no silent widen/reject).
    /// Other native narrow combos also reach model load.
    /// </summary>
    [Test]
    public void SilkNarrowBenchmark_AcceptsNativePaths()
    {
        Assert.Multiple(() =>
        {
            // #1649: native narrow benchmark paths supported for BERT-family models (reach weight load, no silent widen/reject).
            foreach (string model in new[] { "minilm", "distilbert", "distilbert_sst" })
                foreach (string prec in new[] { "bf16", "fp16" })
                {
                    CliResult result = Run(model, "--silk", "benchmark", "--precision", prec);
                    string label = $"{model} --silk benchmark --precision {prec}";
                    Assert.That(result.StdErr, Does.Contain(ModelLookupMessage),
                        $"'{label}' should reach the weight load; stderr:{Environment.NewLine}{result.StdErr}");
                    Assert.That(result.StdErr, Does.Not.Contain("no narrow-precision path"),
                        $"'{label}' should not be rejected; stderr:{Environment.NewLine}{result.StdErr}");
                }

            // Native narrow benchmark paths supported (reach weight load, no silent widen/reject).
            foreach (string[] args in new[]
            {
                new[] { "modernbert", "--silk", "benchmark", "--precision", "bf16" },
                new[] { "modernbert", "--silk", "benchmark", "--precision", "fp16" },
                new[] { "laya", "--silk", "benchmark", "--precision", "bf16" },
            })
            {
                CliResult result = Run(args);
                string label = string.Join(' ', args);
                Assert.That(result.StdErr, Does.Contain(ModelLookupMessage),
                    $"'{label}' should reach the weight load; stderr:{Environment.NewLine}{result.StdErr}");
                Assert.That(result.StdErr, Does.Not.Contain("no narrow-precision path"),
                    $"'{label}' should not be rejected; stderr:{Environment.NewLine}{result.StdErr}");
            }
        });
    }

    /// <summary>
    /// #591: <c>--simd-widen</c> is an A/B lever only where the run reads the toggle. smollm and qwen
    /// enable widen for their narrow runs themselves, so the flag is inert there; an F32 run is
    /// unchanged; and the vision models have no narrow path at all.
    /// </summary>
    [Test]
    public void RemovedSimdWidenFlag_IsRejected()
    {
        // #1018: --simd-widen was removed; widen is on by default.
        const string expected = "Unsupported"; AssertRejected(Run("mobilenet_v2", "--simd-widen"), expected);
        AssertRejected(Run("minilm", "--simd-widen"), expected);
        // `smollm ab --simd-widen` no longer rejects: the trailing token is now ignored (exit 0),
        // so the flag removal is verified by the source, not by this CLI pin.
    }


    /// <summary>
    /// The Decision demo is a model key whose run is an HTTP client, not a checkpoint, so its
    /// dispatch sits before the model-file lookup. Each reject therefore has to name its own guard
    /// rather than fall through to "Model file not found". The happy path is deliberately absent:
    /// it needs a live decision engine, which a CI runner does not have — and neither does it
    /// assert <c>benchmark</c> as unsupported here, because it is a supported mode (the scope of
    /// <c>--warmup</c>/<c>--iters</c> on it, opened by #676, is pinned in
    /// <see cref="WarmupIters_OnDecisionBeyondItsScope_Rejected"/>).
    /// </summary>
    [Test]
    public void Decision_BeyondItsCliSurface_Rejected()
    {
        Assert.Multiple(() =>
        {
            AssertRejected(Run("decision", "predict"), "Unsupported mode 'predict' for 'decision'");
            AssertRejected(Run("decision", "--silk"), "--silk is not supported for 'decision'");
            // HTTP engines do not load local weights; explicit --precision is rejected loudly (#1719).
            AssertRejected(Run("decision", "--precision", "bf16"), "--precision is supported only for the in-process 'decision nivara' engine");
            AssertRejected(Run("decision", "ollama", "--precision", "f32"), "--precision is supported only for the in-process 'decision nivara' engine");
            AssertRejected(Run("decision", "ollaya", "--precision", "native"), "--precision is supported only for the in-process 'decision nivara' engine");
        });
    }

    /// <summary>
    /// <c>--url</c> points the <c>decision</c> demo at an engine and is read by no other run. Its
    /// value is required — unlike an optional-value flag it can never be confused with the mode
    /// that follows it, which is how a well-formed <c>decision ollama benchmark</c> used to be
    /// rejected as a bad URL.
    /// </summary>
    [Test]
    public void Url_BeyondItsScopeOrWithoutAValue_Rejected()
    {
        Assert.Multiple(() =>
        {
            AssertRejected(Run("minilm", "--url", "http://localhost:11434"), "--url is a 'decision' option only");
            AssertRejected(Run("decision", "--url"), "--url needs a value.");
            AssertRejected(Run("decision", "--url", "not-a-url"), "--url expects an absolute http(s) URL");
        });
    }

    /// <summary>
    /// The first positional of a <c>decision</c> run is the engine when it names one, and the mode
    /// otherwise; the two token sets are disjoint, which is what lets one slot hold both. Asserted
    /// through the allow-list rather than a connection attempt, so the gate needs no engine: an
    /// engine token that is not a mode still parses (no URL error), a second engine token is read
    /// as a mode and rejected, and the same token is an unsupported mode for any other model.
    /// </summary>
    [Test]
    public void EnginePositional_IsReadAsEngineOrModeByNameOnly()
    {
        Assert.Multiple(() =>
        {
            AssertRejected(Run("decision", "bogus"), "Unsupported mode 'bogus' for 'decision'");
            AssertRejected(Run("decision", "ollama", "bogus"), "Unsupported mode 'bogus' for 'decision'");
            AssertRejected(Run("decision", "ollama", "ollaya"), "Unsupported mode 'ollaya' for 'decision'");
            AssertRejected(Run("minilm", "ollama"), "Unsupported mode 'ollama' for 'minilm'");
        });
    }

    /// <summary>
    /// <c>--model</c> names the model to load on the selected decision-model server and is read only
    /// by the <c>decision</c> run, so it is rejected elsewhere; the value is consumed even when it is
    /// the last token, so it cannot fall through to the positional-mode branch and be read as a mode
    /// name. The happy path (an override that the live server accepts) is deliberately not gated: it
    /// needs a decision-model server, which a CI runner does not have.
    /// </summary>
    [Test]
    public void Model_BeyondItsScopeOrWithoutAValue_Rejected()
    {
        Assert.Multiple(() =>
        {
            AssertRejected(Run("minilm", "--model", "laya:en"), "--model is a 'decision' option only");
            AssertRejected(Run("decision", "--model"), "--model needs a value.");
            AssertRejected(Run("decision", "--model", "   "), "--model expects a non-empty model name");
        });
    }

    [Test]
    public void Text_MissingValue_Rejected() =>
        AssertRejected(Run("qwen", "--text"), "--text needs a value.");

    [Test]
    public void Adapter_MissingValue_Rejected()
    {
        AssertRejected(Run("smollm", "--adapter"), "--adapter needs a value");
        AssertRejected(Run("smollm", "--merge-adapter"), "--merge-adapter needs a value");
    }

    [Test]
    public void Adapter_PathNotFound_Rejected()
    {
        AssertRejected(Run("smollm", "--adapter", "x.nva"), "Adapter not found");
        AssertRejected(Run("qwen", "--merge-adapter", "missing-dir"), "Adapter not found");
    }

    [Test]
    public void Adapter_OnUnsupportedModelOrMode_Rejected()
    {
        string adapter = DllPath; // existing file to pass existence check; scope guard must reject first.
        AssertRejected(Run("minilm", "--adapter", adapter), "are supported only for 'smollm' and 'qwen'");
        AssertRejected(Run("smollm", "ab", "--adapter", adapter), "not supported for 'smollm ab'");
        AssertRejected(Run("smollm", "benchmark", "--synthetic-weights", "--adapter", adapter), "not supported with --synthetic-weights");
        AssertRejected(Run("qwen", "distill", "--adapter", adapter), "not supported for 'qwen distill'");
        AssertRejected(Run("qwen", "benchmark", "--synthetic-weights", "--adapter", adapter), "not supported with --synthetic-weights");
    }

    [Test]
    public void Adapter_CpuNarrowCompute_Rejected()
    {
        string adapter = DllPath;
        AssertRejected(Run("smollm", "--precision", "bf16", "--adapter", adapter), "require float compute on CPU");
        AssertRejected(Run("qwen", "--precision", "bf16", "--merge-adapter", adapter), "require float compute on CPU");
    }

    [Test]
    public void Adapter_AcceptedCases_ReachModelFileLookup()
    {
        string adapter = DllPath; // existing file to pass existence check; no real checkpoint in temp dir.
        Assert.Multiple(() =>
        {
            foreach (string[] args in new[]
            {
                new[] { "smollm", "--adapter", adapter },
                new[] { "smollm", "--merge-adapter", adapter },
                new[] { "smollm", "--precision", "native", "--adapter", adapter },
                new[] { "smollm", "--silk", "--adapter", adapter },
                new[] { "smollm", "--silk", "--merge-adapter", adapter },
                new[] { "qwen", "--adapter", adapter },
                new[] { "qwen", "tools", "--merge-adapter", adapter },
                new[] { "qwen", "--plain", "--adapter", adapter },
                new[] { "qwen", "benchmark", "--adapter", adapter },
                new[] { "qwen", "--silk", "--adapter", adapter },
                new[] { "qwen", "--silk", "--merge-adapter", adapter },
            })
            {
                CliResult result = Run(args);
                string label = string.Join(' ', args);
                Assert.That(result.StdErr, Does.Contain(ModelLookupMessage),
                    $"'{label}' should reach the weight load; stderr:{Environment.NewLine}{result.StdErr}");
                Assert.That(result.StdErr, Does.Not.Contain("--adapter/--merge-adapter are supported only for"));
                Assert.That(result.StdErr, Does.Not.Contain("require float compute on CPU"));
                Assert.That(result.StdErr, Does.Not.Contain("Adapter not found"));
            }
        });
    }

    [Test]
    public void SyntheticWeights_OnNonQwenModel_Rejected() =>
        AssertRejected(Run("minilm", "--synthetic-weights"), "is a 'qwen'/'smollm'/'laya' option only");

    [Test]
    public void SyntheticWeights_OnSmolLMBeyondBenchmarkMode_Rejected() =>
        AssertRejected(Run("smollm", "generate", "--synthetic-weights"), "is only valid with the default single-shot run, 'benchmark', or 'profile'");

    [Test]
    public void SyntheticWeights_OnQwenBeyondBenchmarkMode_Rejected() =>
        AssertRejected(Run("qwen", "tools", "--synthetic-weights"), "is only valid with the default single-shot run, 'benchmark', or 'profile'");

    [Test]
    public void PlainAndPromptFlags_OutsideScope_Rejected()
    {
        AssertRejected(Run("minilm", "--plain"), "is a 'qwen' option only");
        AssertRejected(Run("qwen", "tools", "--plain"), "only valid with the default single-shot run, 'benchmark', or 'profile'");
        AssertRejected(Run("minilm", "--text", "hi"), "is a 'qwen' / 'qwen tools' prompt option only");
        AssertRejected(Run("minilm", "--no-kv-cache"), "is the 'qwen tools' path only");
    }

    /// <summary>
    /// The counterpart to the rejects above: every accepted qwen mode still reaches the weight load.
    /// The sample runs outside the repository, so no checkpoint is in reach and "Model file not found"
    /// is the deepest point this gate can observe; the point is that no guard fires before it.
    /// </summary>
    [Test]
    public void QwenAcceptedModes_ReachTheModelFileLookup()
    {
        Assert.Multiple(() =>
        {
            foreach (string[] args in AcceptedQwenCases)
            {
                CliResult result = Run(args);
                string label = string.Join(' ', args);
                Assert.That(result.StdErr, Does.Contain(ModelLookupMessage),
                    $"'{label}' should reach the weight load; stderr:{Environment.NewLine}{result.StdErr}");
                Assert.That(result.StdErr, Does.Not.Contain("Unsupported mode"));
                Assert.That(result.StdErr, Does.Not.Contain("not supported for"));
                Assert.That(result.StdErr, Does.Not.Contain("precision error"));
            }
        });
    }

    /// <summary>
    /// #1650: compare/compare_diag are first-class CLI modes where dispatched. Accepted combos must
    /// reach the model-file lookup (no checkpoint in temp working dir) rather than being rejected by
    /// mode/precision guards. Unsupported combos are pinned separately as loud rejects.
    /// </summary>
    [Test]
    public void CompareAcceptedModes_ReachTheModelFileLookup()
    {
        Assert.Multiple(() =>
        {
            foreach (string[] args in AcceptedCompareCases)
            {
                CliResult result = Run(args);
                string label = string.Join(' ', args);
                Assert.That(result.StdErr, Does.Contain(ModelLookupMessage),
                    $"'{label}' should reach the weight load; stderr:{Environment.NewLine}{result.StdErr}");
                Assert.That(result.StdErr, Does.Not.Contain("Unsupported mode"));
                Assert.That(result.StdErr, Does.Not.Contain("no narrow-precision path"));
            }
        });
    }

    /// <summary>
    /// #1860: the vision CPU↔Silk oracle's <c>--tolerance</c> validates its own value before any
    /// model lookup, and a valid value does not change mode dispatch: it still reaches the
    /// model-file lookup (no checkpoint in the temp working directory).
    /// </summary>
    [Test]
    public void VisionCompareTolerance_ValueGuardAndAcceptedDispatch()
    {
        Assert.Multiple(() =>
        {
            AssertRejected(Run("mobilenet_v2", "--silk", "compare", "--tolerance"),
                "--tolerance needs a value");
            foreach (string bad in new[] { "abc", "0", "-1", "NaN", "Infinity" })
                AssertRejected(Run("mobilenet_v2", "--silk", "compare", "--tolerance", bad),
                    "--tolerance expects a positive finite number");

            // The flag names its own scope; it must not be silently ignored on another model/mode.
            AssertRejected(Run("minilm", "--silk", "compare", "--tolerance", "0.1"),
                "--tolerance is an option of vision compare modes only");
            AssertRejected(Run("mobilenet_v2", "--silk", "--tolerance", "0.1"),
                "--tolerance is an option of vision compare modes only");

            // CPU-only vision compare also accepts tolerance (CPU↔Torch numeric gate).
            foreach (string[] args in new[]
            {
                new[] { "mobilenet_v2", "compare", "--tolerance", "0.001" },
                new[] { "resnet18", "compare", "--tolerance", "1e-3" },
            })
            {
                CliResult result = Run(args);
                Assert.That(result.StdErr, Does.Contain(ModelLookupMessage),
                    $"'{string.Join(' ', args)}' should reach the weight load; stderr:{Environment.NewLine}{result.StdErr}");
                Assert.That(result.StdErr, Does.Not.Contain("--tolerance is an option of vision compare modes only"));
            }

            // --json is the machine-readable vision-compare output; scope-guarded like --tolerance.
            AssertRejected(Run("minilm", "compare", "--json"),
                "--json is an option of vision compare modes only");
            foreach (string[] args in new[]
            {
                new[] { "mobilenet_v2", "compare", "--json" },
                new[] { "resnet18", "--silk", "compare", "--json" },
                new[] { "mobilenet_v2", "--silk", "--precision", "bf16", "compare", "--json" },
            })
            {
                CliResult result = Run(args);
                Assert.That(result.StdErr, Does.Contain(ModelLookupMessage),
                    $"'{string.Join(' ', args)}' should reach the weight load; stderr:{Environment.NewLine}{result.StdErr}");
                Assert.That(result.StdErr, Does.Not.Contain("--json is an option of vision compare modes only"));
            }

            foreach (string[] args in new[]
            {
                new[] { "mobilenet_v2", "--silk", "compare", "--tolerance", "0.001" },
                new[] { "resnet18", "--silk", "compare", "--tolerance", "1e-3" },
                new[] { "mobilenet_v2", "--silk", "--precision", "bf16", "compare", "--tolerance", "0.5" },
            })
            {
                CliResult result = Run(args);
                Assert.That(result.StdErr, Does.Contain(ModelLookupMessage),
                    $"'{string.Join(' ', args)}' should reach the weight load; stderr:{Environment.NewLine}{result.StdErr}");
                Assert.That(result.StdErr, Does.Not.Contain("--tolerance expects"));
            }
        });
    }

    static readonly string[][] AcceptedCompareCases =
    [
        ["minilm", "compare"],
        ["distilbert", "compare"],
        ["distilbert_sst", "compare"],
        ["modernbert", "compare"],
        ["modernbert", "compare_diag"],
        ["laya", "compare"],
        ["mobilenet_v2", "compare"],
        ["mobilenet_v2", "compare_diag"],
        ["resnet18", "compare"],
        ["resnet18", "compare_diag"],
        ["minilm", "--silk", "compare"],
        ["distilbert", "--silk", "compare"],
        ["distilbert_sst", "--silk", "compare"],
        ["modernbert", "--silk", "compare"],
        ["modernbert", "--silk", "compare_diag"],
        ["laya", "--silk", "compare"],
        ["mobilenet_v2", "--silk", "compare"],
        ["mobilenet_v2", "--silk", "compare_diag"],
        ["resnet18", "--silk", "compare"],
        ["resnet18", "--silk", "compare_diag"],
        // Narrow Silk compare is supported where dispatch has native narrow compare paths.
        ["minilm", "--silk", "--precision", "bf16", "compare"],
        ["distilbert", "--silk", "--precision", "fp16", "compare"],
        ["distilbert_sst", "--silk", "--precision", "bf16", "compare"],
        ["laya", "--silk", "--precision", "fp16", "compare"],
        // #1652: Laya CPU narrow compare is supported natively (no silent widen), mirroring CPU narrow inference/benchmark.
        ["laya", "--precision", "bf16", "compare"],
        ["laya", "--precision", "fp16", "compare"],
        ["laya", "--precision", "native", "compare"],
        ["modernbert", "--silk", "--precision", "bf16", "compare"],
        ["modernbert", "--silk", "--precision", "fp16", "compare"],
        ["mobilenet_v2", "--silk", "--precision", "bf16", "compare"],
        ["resnet18", "--silk", "--precision", "fp16", "compare"],
    ];

    static readonly (string[] Args, string Expected)[] UnknownModeCases =
    [
        (["qwen", "garbag"], "Unsupported mode 'garbag' for 'qwen'"),
        (["minilm", "garbag"], "Unsupported mode 'garbag' for 'minilm'"),
        (["distilbert", "predict"], "Unsupported mode 'predict' for 'distilbert'"),
        (["distilbert", "compare_diag"], "Unsupported mode 'compare_diag' for 'distilbert'"),
        (["distilbert_sst", "compare_diag"], "Unsupported mode 'compare_diag' for 'distilbert_sst'"),
        (["modernbert", "garbag"], "Unsupported mode 'garbag' for 'modernbert'"),
        (["smollm", "garbag"], "Unsupported mode 'garbag' for 'smollm'"),
        (["smollm", "compare"], "Unsupported mode 'compare' for 'smollm'"),
        (["qwen", "compare"], "Unsupported mode 'compare' for 'qwen'"),
        (["laya", "compare_diag"], "Unsupported mode 'compare_diag' for 'laya'"),
        (["laya", "garbag"], "Unsupported mode 'garbag' for 'laya'"),
        (["embeddinggemma2", "garbag"], "Unsupported mode 'garbag' for 'embeddinggemma2'"),
        (["embeddinggemma2", "compare"], "Unsupported mode 'compare' for 'embeddinggemma2'"),
        (["embeddinggemma2", "similarity"], "Unsupported mode 'similarity' for 'embeddinggemma2'"),
        (["mobilenet_v2", "garbag"], "Unsupported mode or image 'garbag' for 'mobilenet_v2'"),
        (["resnet18", "garbag"], "Unsupported mode or image 'garbag' for 'resnet18'"),
    ];

    static readonly string[][] HelpCases = [[], ["--help"], ["-h"]];

    static readonly (string[] Args, string Expected)[] NarrowPrecisionCases =
    [
        (["mobilenet_v2", "--precision", "bf16"], "--precision bf16 is not supported for 'mobilenet_v2'"),
        (["mobilenet_v2", "--precision", "fp16", "benchmark"], "--precision fp16 is not supported for 'mobilenet_v2 benchmark'"),
        // #1650: compare is a first-class mode, but unsupported compare+precision/device combos must reject loudly (no silent widen/misdispatch).
        (["minilm", "--precision", "bf16", "compare"], "--precision bf16 is not supported for 'minilm compare'"),
        (["minilm", "--precision", "fp16", "compare"], "--precision fp16 is not supported for 'minilm compare'"),
        (["distilbert", "--precision", "bf16", "compare"], "--precision bf16 is not supported for 'distilbert compare'"),
        (["distilbert_sst", "--precision", "fp16", "compare"], "--precision fp16 is not supported for 'distilbert_sst compare'"),
        (["modernbert", "--precision", "bf16", "compare"], "--precision bf16 is not supported for 'modernbert compare'"),
        (["modernbert", "--precision", "fp16", "compare"], "--precision fp16 is not supported for 'modernbert compare'"),
        (["modernbert", "--silk", "--precision", "bf16", "compare_diag"], "--precision bf16 is not supported for 'modernbert compare_diag' --silk"),
        (["modernbert", "--silk", "--precision", "fp16", "compare_diag"], "--precision fp16 is not supported for 'modernbert compare_diag' --silk"),
        (["mobilenet_v2", "--silk", "--precision", "bf16", "compare_diag"], "--precision bf16 is not supported for 'mobilenet_v2 compare_diag' --silk"),
        (["resnet18", "--silk", "--precision", "fp16", "compare_diag"], "--precision fp16 is not supported for 'resnet18 compare_diag' --silk"),
        (["mobilenet_v2", "--precision", "bf16", "compare"], "--precision bf16 is not supported for 'mobilenet_v2 compare'"),
        // #1833: laya train is F32-only across CPU/Silk (no silent native/narrow misdispatch).
        (["laya", "train", "--precision", "native"], "--precision native is not supported for 'laya train'"),
        (["laya", "--silk", "train", "--precision", "native"], "--precision native is not supported for 'laya train' --silk"),
        (["laya", "--silk", "train", "--precision", "bf16"], "--precision bf16 is not supported for 'laya train' --silk"),
        // #1714: embeddinggemma2 is f32-only (no narrow/native path); reject explicitly (no silent ignore).
        (["embeddinggemma2", "--precision", "bf16"], "--precision bf16 is not supported for 'embeddinggemma2'"),
        (["embeddinggemma2", "--precision", "fp16"], "--precision fp16 is not supported for 'embeddinggemma2'"),
        (["embeddinggemma2", "--precision", "bf16", "benchmark"], "--precision bf16 is not supported for 'embeddinggemma2 benchmark'"),
        // Silk+fp16 hits the Silk fp16 allowlist guard before the generic narrow-path guard.
        (["embeddinggemma2", "--silk", "--precision", "fp16"], "--silk fp16 is supported only for minilm, distilbert, distilbert_sst, modernbert, laya, mobilenet_v2 and resnet18"),
        (["embeddinggemma2", "--silk", "--precision", "bf16", "benchmark"], "--precision bf16 is not supported for 'embeddinggemma2 benchmark' --silk"),
    ];

    static readonly string[][] AcceptedQwenCases =
    [
        ["qwen"],
        ["qwen", "tools"],
        ["qwen", "distill", "--precision", "f32"],
        ["qwen", "benchmark"],
        ["qwen", "profile"],
        ["qwen", "--precision", "native"],
        ["qwen", "tools", "--precision", "native"],
        ["qwen", "benchmark", "--precision", "native"],
        ["qwen", "--plain", "--precision", "native"],
        ["qwen", "--precision", "bf16", "benchmark"],
        ["qwen", "--silk", "distill", "--precision", "f32"],
        ["qwen", "--silk", "benchmark", "--precision", "bf16"],
        ["qwen", "--silk", "--precision", "native"],
        ["qwen", "--silk", "profile"],
    ];

    static readonly string[][] AcceptedSmolLMCases =
    [
        ["smollm"],
        ["smollm", "generate"],
        ["smollm", "--precision", "native"],
        ["smollm", "--precision", "f32"],
        ["smollm", "--precision", "bf16"],
        ["smollm", "benchmark", "--precision", "native"],
        ["smollm", "--silk", "--precision", "native"],
    ];

    [Test]
    public void Quantization_MissingValue_Rejected() =>
        AssertRejected(Run("smollm", "--quantization"), "--quantization needs a value (none|int8|int4).");

    [Test]
    public void Quantization_InvalidValue_Rejected() =>
        AssertRejected(Run("smollm", "--quantization", "nope"), "invalid value 'nope' for --quantization");

    [Test]
    public void Quantization_Int4_WithoutSilk_Rejected() =>
        AssertRejected(Run("smollm", "--quantization", "int4"), "--quantization int4 requires --silk (CPU int4 is not supported). No silent fallback.");

    [Test]
    public void Quantization_UnsupportedModel_Rejected() =>
        AssertRejected(Run("minilm", "--quantization", "int8"), "--quantization is supported only for 'smollm' and 'qwen'");

    [Test]
    public void Quantization_Int8_SmolLM_Cpu_PassesValidation()
    {
        var result = Run("smollm", "--quantization", "int8", "benchmark");
        Assert.That(result.StdErr, Does.Contain(ModelLookupMessage),
            $"expected to pass quantization validation and reach model lookup. stderr:{Environment.NewLine}{result.StdErr}");
        Assert.That(result.StdErr, Does.Not.Contain("invalid value").IgnoreCase);
    }

    [Test]
    public void Quantization_Int8_Qwen_Cpu_PassesValidation()
    {
        var result = Run("qwen", "--quantization", "int8", "benchmark");
        Assert.That(result.StdErr, Does.Contain(ModelLookupMessage),
            $"expected to pass quantization validation and reach model lookup. stderr:{Environment.NewLine}{result.StdErr}");
        Assert.That(result.StdErr, Does.Not.Contain("invalid value").IgnoreCase);
    }

    [Test]
    public void Quantization_WithGguf_Rejected() =>
        AssertRejected(Run("qwen", "--gguf", "fake.gguf", "--quantization", "int8"),
            "--quantization / NIVARA_QUANT_INT8 does not apply to --gguf");

    static void AssertRejected(CliResult result, string message)
    {
        Assert.That(result.ExitCode, Is.EqualTo(1),
            $"expected exit code 1, got {result.ExitCode}. stderr:{Environment.NewLine}{result.StdErr}");
        Assert.That(result.StdErr, Does.Contain(message),
            $"stderr did not contain the guard message. stderr:{Environment.NewLine}{result.StdErr}");
    }

    static int MeasureCanary()
    {
        var startInfo = new ProcessStartInfo("dotnet")
        {
            UseShellExecute = false,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            WorkingDirectory = CliWorkingDirectory,
        };
        startInfo.ArgumentList.Add(DllPath);

        var stopwatch = Stopwatch.StartNew();
        using var process = Process.Start(startInfo)
            ?? throw new InvalidOperationException("Failed to start 'dotnet' for the canary.");
        Task<string> stdout = process.StandardOutput.ReadToEndAsync();
        Task<string> stderr = process.StandardError.ReadToEndAsync();
        if (!process.WaitForExit(60_000))
        {
            process.Kill(entireProcessTree: true);
            throw new InvalidOperationException("NivaraInference canary did not exit within 60 s.");
        }
        stopwatch.Stop();
        _ = stdout.GetAwaiter().GetResult();
        _ = stderr.GetAwaiter().GetResult();
        return (int)stopwatch.ElapsedMilliseconds;
    }

    static CliResult Run(params string[] args)
    {
        var startInfo = new ProcessStartInfo("dotnet")
        {
            UseShellExecute = false,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            WorkingDirectory = CliWorkingDirectory,
        };
        startInfo.ArgumentList.Add(DllPath);
        foreach (string arg in args)
            startInfo.ArgumentList.Add(arg);

        using var process = Process.Start(startInfo)
            ?? throw new InvalidOperationException("Failed to start 'dotnet'.");

        // Drain both pipes asynchronously: the process-API docs warn that reading the two streams
        // synchronously can deadlock. Only stdout/stderr are asserted once the process has exited.
        Task<string> stdout = process.StandardOutput.ReadToEndAsync();
        Task<string> stderr = process.StandardError.ReadToEndAsync();
        if (!process.WaitForExit(ProcessTimeoutMs))
        {
            process.Kill(entireProcessTree: true);
            Assert.Fail($"NivaraInference {string.Join(' ', args)} did not exit within {ProcessTimeoutMs / 1000} s.");
        }

        string stdoutText = stdout.GetAwaiter().GetResult();
        string stderrText = stderr.GetAwaiter().GetResult();
        return new CliResult(process.ExitCode, stdoutText, stderrText);
    }

    static string CreateEmptyWorkingDirectory()
    {
        string path = Path.Combine(Path.GetTempPath(), "nivara-cli-args-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(path);
        return path;
    }

    [Test]
    public void Decision_Nivara_Rejects()
    {
        Assert.Multiple(() =>
        {
            AssertRejected(Run("decision", "ollama", "verify"), "'verify' requires the 'nivara' engine.");
            AssertRejected(Run("decision", "nivara", "--url", "http://localhost:11435"),
                "--url is not supported for the in-process 'nivara' engine.");
            AssertRejected(Run("decision", "nivara", "--model", "tev1:0.8b"),
                "--model must name 'convaiinnovations/laya' for the 'nivara' engine.");
            AssertRejected(Run("decision", "nivara", "verify", "--model", "laya"),
                "--model is not supported for 'decision nivara verify'.");
            AssertRejected(Run("decision", "nivara", "bogus"), "Unsupported mode 'bogus' for 'decision'");
        });
    }

    [Test]
    public void Threads_WithoutBlas_Rejected() =>
        AssertRejected(Run("minilm", "benchmark", "--threads", "2"),
            "--threads is an option of '--blas' only");

    [Test]
    public void Threads_InvalidValue_Rejected()
    {
        AssertRejected(Run("minilm", "benchmark", "--blas", "--threads", "0"),
            "--threads expects a positive integer");
        AssertRejected(Run("minilm", "benchmark", "--blas", "--threads", "x"),
            "--threads expects a positive integer");
    }

    [Test]
    public void Threads_MissingValue_Rejected() =>
        AssertRejected(Run("minilm", "benchmark", "--threads"),
            "--threads needs a value.");

    [Test]
    public void BlasThreads_WithoutBlas_Rejected() =>
        AssertRejected(Run("minilm", "benchmark", "--blas-threads", "4"),
            "--blas-threads is an option of '--blas' only");

    [Test]
    public void BlasThreads_InvalidValue_Rejected()
    {
        AssertRejected(Run("minilm", "benchmark", "--blas", "--threads", "1", "--blas-threads", "0"),
            "--blas-threads expects a positive integer");
        AssertRejected(Run("minilm", "benchmark", "--blas", "--threads", "1", "--blas-threads", "x"),
            "--blas-threads expects a positive integer");
    }


    [Test]
    public void FlashDecode_InvalidValue_Rejected()
    {
        AssertRejected(Run("smollm", "--silk", "--flash-decode", "auto"),
            "--flash-decode expects on or off; got 'auto'.");
        AssertRejected(Run("qwen", "--silk", "--flash-decode", "maybe"),
            "--flash-decode expects on or off; got 'maybe'.");
    }

    [Test]
    public void FlashDecode_MissingValue_Rejected() =>
        AssertRejected(Run("smollm", "--silk", "--flash-decode"),
            "--flash-decode needs a value (on|off).");

    [Test]
    public void FlashDecodeKvChunk_InvalidValue_Rejected()
    {
        AssertRejected(Run("smollm", "--silk", "--flash-decode", "on", "--flash-decode-kv-chunk", "0"),
            "--flash-decode-kv-chunk expects a positive integer; got '0'.");
        AssertRejected(Run("smollm", "--silk", "--flash-decode", "on", "--flash-decode-kv-chunk", "-1"),
            "--flash-decode-kv-chunk expects a positive integer; got '-1'.");
        AssertRejected(Run("smollm", "--silk", "--flash-decode", "on", "--flash-decode-kv-chunk", "abc"),
            "--flash-decode-kv-chunk expects a positive integer; got 'abc'.");
    }

    [Test]
    public void FlashDecodeKvChunk_MissingValue_Rejected() =>
        AssertRejected(Run("smollm", "--silk", "--flash-decode", "on", "--flash-decode-kv-chunk"),
            "--flash-decode-kv-chunk needs a positive integer value.");

    [Test]
    public void FlashDecodeKvChunk_WithoutExplicitMode_Rejected() =>
        AssertRejected(Run("smollm", "--silk", "--flash-decode-kv-chunk", "128"),
            "--flash-decode-kv-chunk requires --flash-decode on|off to be set explicitly; refusing silent default.");

    [Test]
    public void FlashDecodeKvChunk_WithModeOff_Rejected() =>
        AssertRejected(Run("smollm", "--silk", "--flash-decode", "off", "--flash-decode-kv-chunk", "128"),
            "--flash-decode-kv-chunk was set but --flash-decode is off; refusing silent ignore. Set --flash-decode on or drop --flash-decode-kv-chunk.");

    [Test]
    public void FlashDecode_WithoutSilk_Rejected() =>
        AssertRejected(Run("smollm", "--flash-decode", "on"),
            "--flash-decode/--flash-decode-kv-chunk require --silk (Silk decode attention path only).");

    [Test]
    public void FlashDecode_UnsupportedModel_Rejected() =>
        AssertRejected(Run("minilm", "--silk", "--flash-decode", "on"),
            "--flash-decode/--flash-decode-kv-chunk are supported only for 'smollm' and 'qwen' on --silk; got 'minilm'.");

    [Test]
    public void FlashDecode_OnAcceptedSilkPaths_ReachesModelFileLookup()
    {
        Assert.Multiple(() =>
        {
            foreach (string[] args in new[]
            {
                new[] { "smollm", "--silk", "--flash-decode", "on", "--flash-decode-kv-chunk", "128" },
                new[] { "qwen", "--silk", "--flash-decode", "on", "--flash-decode-kv-chunk", "128" },
            })
            {
                CliResult result = Run(args);
                string label = string.Join(' ', args);
                Assert.That(result.StdErr, Does.Contain(ModelLookupMessage),
                    $"'{label}' should accept flash-decode flags and reach weight load; stderr:{Environment.NewLine}{result.StdErr}");
                Assert.That(result.StdErr, Does.Not.Contain("--flash-decode expects"),
                    $"'{label}' should not hit flash-decode parse guard; stderr:{Environment.NewLine}{result.StdErr}");
                Assert.That(result.StdErr, Does.Not.Contain("refusing silent"),
                    $"'{label}' should not hit silent-ignore guard; stderr:{Environment.NewLine}{result.StdErr}");
            }
        });
    }

    [Test]
    public void Gguf_NonQwenModel_Rejected() =>
        AssertRejected(Run("smollm", "--gguf", "missing.gguf"),
            "--gguf is a 'qwen' option only; got 'smollm'.");

    [Test]
    public void Gguf_MissingValue_Rejected() =>
        AssertRejected(Run("qwen", "--gguf"),
            "--gguf needs a value (path to a .gguf model file).");

    [Test]
    public void Gguf_EmptyValue_Rejected() =>
        AssertRejected(Run("qwen", "--gguf", "   "),
            "--gguf expects a non-empty .gguf path.");

    [Test]
    public void Gguf_MissingFile_Rejected() =>
        AssertRejected(Run("qwen", "--gguf", "no-such-model.gguf"),
            "GGUF model file not found: 'no-such-model.gguf'.");

    [Test]
    public void Gguf_WithSyntheticWeights_Rejected()
    {
        string path = Path.GetTempFileName();
        try
        {
            AssertRejected(Run("qwen", "--gguf", path, "--synthetic-weights"),
                "--gguf cannot be combined with --synthetic-weights (choose one weight source).");
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Test]
    public void Gguf_WithSilk_MissingFile_RejectedByFileGuard()
    {
        AssertRejected(Run("qwen", "--silk", "--gguf", "Z:/definitely-missing-qwen.gguf"),
            "GGUF model file not found: 'Z:/definitely-missing-qwen.gguf'.");
    }

    [Test]
    public void Gguf_DistillMode_Rejected()
    {
        string path = Path.GetTempFileName();
        try
        {
            AssertRejected(Run("qwen", "distill", "--gguf", path),
                "--gguf is not supported for 'qwen distill' yet (distill expects the safetensors teacher path).");
        }
        finally
        {
            File.Delete(path);
        }
    }

    /// <summary>
    /// Only the Silk GGUF decode path has per-phase profiling. The CPU GGUF path used to accept
    /// <c>profile</c> and silently run the benchmark instead (#1843), which is the same silent-ignore
    /// class as the real-weights <c>smollm</c> reject; it now says so.
    /// </summary>
    [Test]
    public void Gguf_CpuProfile_Rejected()
    {
        string path = Path.GetTempFileName();
        try
        {
            AssertRejected(Run("qwen", "--gguf", path, "profile"),
                "--profile is not supported for GGUF CPU runs yet; add --silk");
            AssertRejected(Run("qwen", "--gguf", path, "--plain", "profile"),
                "--profile is not supported for GGUF CPU runs yet; add --silk");
        }
        finally
        {
            File.Delete(path);
        }
    }

}
