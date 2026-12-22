using Nivara.AI;
using Nivara.AutoDiff;
using Nivara.AutoDiff.Nn;
using Nivara.AutoDiff.Operations;
using Nivara.AutoDiff.Utilities;
using Nivara.Primitives;
using Nivara.Samples;
using Nivara.Silk;
using System.Diagnostics;
using System.Drawing;
using System.Globalization;
using System.Numerics;
using System.Numerics.Tensors;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace NivaraInference;

class Program
{
    static bool _visionNarrowBf16;
    static bool _visionNarrowFp16;
    static double? _visionTolerance;
    static bool _visionJson;
    internal static bool VisionJson => _visionJson;
    static SilkWeightQuantization _quantization;
    internal static SilkWeightQuantization ResolvedQuantization => _quantization;
    static bool _emitTokenIds;
    internal static bool EmitTokenIds => _emitTokenIds;
    const double GateRelTol = 1e-3; // GPU-vs-CPU f32 parity bound: |gpu − ref| ≤ GateRelTol·(1+|ref|)

    /// <summary>SmolLM-135M-shaped config for the synthetic (fabricated-weights) benchmark.
    /// AttentionBias=false matches the bias-free SmolLM/Llama checkpoint, so SynthesizeTensors
    /// emits no q/k/v biases and the result loads with qkvBias==false.</summary>
    static readonly LlamaConfig SmolLMSyntheticConfig = new()
    {
        HiddenSize = 576,
        NumHiddenLayers = 30,
        NumAttentionHeads = 9,
        NumKeyValueHeads = 3,
        IntermediateSize = 1536,
        VocabSize = 49152,
        MaxPositionEmbeddings = 2048,
        RmsNormEps = 1e-5f,
        RopeTheta = 10000f,
        TieWordEmbeddings = true,
        HiddenAct = "silu",
        AttentionBias = false,
    };

    /// <summary>Small ModernBERT-shaped config for the Laya synthetic (fabricated-weights) run.</summary>
    static readonly ModernBertConfig LayaSyntheticConfig = new()
    {
        HiddenSize = 128,
        NumAttentionHeads = 4,
        NumHiddenLayers = 2,
        IntermediateSize = 256,
        VocabSize = 8,
        MaxPositionEmbeddings = 64,
        PadTokenId = 3,
        ClsTokenId = 1,
        SepTokenId = 2,
        MaskTokenId = 4,
    };

    static readonly Laya.AgentConfig LayaSyntheticAgent = new(
        MaxLen: 64,
        HeadMaxLen: 32,
        HeadLayers: 1,
        Temperature: [1.0, 1.0, 1.0],
        TemperatureByOptions: new Dictionary<string, double>());

    // The CLI surface, in one place. Every guard below and the dispatch switch read these tables, and
    // tests/Nivara.Tests/Inference/InferenceCliArgumentTests.cs pins the (model, mode) pairs: a model
    // whose dispatch gains or loses a path must be updated here, or the gate fails.
    internal static readonly Dictionary<string, string[]> SupportedModes = new()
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
        // The decision demo is an HTTP/in-process client, not a weights-backed model: no sub-modes, no
        // checkpoint, and it dispatches before the model-file lookup below.
        ["decision"] = ["", "benchmark", "verify"],
    };

    // The Silk.NET OpenCL path is kernels-first. The hand-authored kernels cover the BERT-family
    // encoder, DistilBERT's classifier head, ModernBERT, and the Laya head that hangs off that
    // trunk. Kept separate from GpuModes because --silk's model scope is still narrower.
    internal static readonly Dictionary<string, string[]> SilkModes = new()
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

    const string NarrowFloatModels = "minilm, distilbert, distilbert_sst, modernbert, laya, smollm, qwen";

    // The dispatch selects the model's BFloat16/Half runner for these (model, mode) pairs, so a narrow
    // --precision is consumed exactly when this is true. 'synthetic' is the qwen benchmark shortcut,
    // which reaches a narrow runner without an explicit 'benchmark' token.
    // Canonical decision lives in SupportMatrix (single parity contract, #1833).
    static bool ConsumesNarrow(string model, string mode, bool synthetic, bool useSilk)
        => SupportMatrix.ConsumesNarrow(model, mode, synthetic, useSilk);

    static bool IsVisionModel(string model) => model is "mobilenet_v2" or "resnet18";

    // A vision model's mode is either a keyword or the path of an image that exists; every other model's
    // mode must be a keyword. The path check is what lets 'mobilenet_v2 picture.jpg' through while
    // rejecting a typo that the old code handed to RunImageInference (which printed "Image not found"
    // and exited 0).
    static bool IsSupportedMode(string model, string mode)
        => SupportedModes.ContainsKey(model)
           && (SupportedModes[model].Contains(mode) || (IsVisionModel(model) && mode.Length > 0 && File.Exists(mode)));

    static string ModeList(string model)
        => model == "qwen"
            ? "tools, distill, benchmark, or no mode (bare 'qwen' runs the tools demo)"
            : string.Join(", ", SupportedModes[model].Select(m => m.Length == 0 ? "default" : m));

    static int Main(string[] args)
    {
        if (args.Length > 0 && args[0] == "matrix")
        {
            // Deterministic markdown emission for README embedding.
            Console.Write(SupportMatrix.RenderMarkdown());
            return 0;
        }

        if (!args.Contains("--json"))
        {
            Console.WriteLine("=== Nivara HuggingFace Inference ===");
            Console.WriteLine();
        }

        string modelType = args.Length > 0 ? args[0] : "";
        string resolvedType = modelType switch
        {
            "smollm" => "smollm-135m",
            "qwen" => "qwen2.5-0.5b-instruct",
            _ => modelType
        };
        string precision = "f32";
        bool precisionSet = false;
        string mode = "";
        bool noKvCache = false;
        var flashDecodeMode = Nivara.Silk.SilkFlashDecodeMode.Off;
        bool flashDecodeModeSet = false;
        int flashDecodeKvChunkSize = 256;
        bool flashDecodeKvChunkSizeSet = false;
        bool force = false;
        bool plain = false;
        bool syntheticWeights = false;
        bool emitTokenIds = false;
        bool useSilk = false;
        bool useBlas = false;
        int blasThreads = 1;
        bool blasThreadsSet = false;
        int openBlasThreads = 1;
        bool openBlasThreadsSet = false;
        string? quantizationValue = null;
        bool quantizationSpecified = false;
        string engine = Decision.DefaultEngine;
        bool engineSet = false;
        string? urlArg = null;
        bool urlSet = false;
        string? modelArg = null;
        bool modelSet = false;
        int teacherExamples = 0;
        int seed = 42;
        bool teacherExamplesSet = false;
        bool seedSet = false;
        bool forceSet = false;
        string text = "";
        bool textSet = false;
        string? adapterPath = null;
        bool adapterSet = false;
        string? mergeAdapterPath = null;
        bool mergeAdapterSet = false;
        string? ggufPath = null;
        bool ggufSet = false;
        string? seqArg = null;
        string? warmupArg = null;
        string? itersArg = null;
        bool isQwen = modelType == "qwen";
        bool isSmolLM = modelType == "smollm";
        bool isLaya = modelType == "laya";
        for (int i = 1; i < args.Length; i++)
        {
            if (args[i] == "--precision")
            {
                if (i + 1 >= args.Length)
                {
                    Console.Error.WriteLine("--precision needs a value (f32|bf16|fp16|native).");
                    return 1;
                }

                precision = args[i + 1].ToLowerInvariant() switch
                {
                    "f32" or "float" => "f32",
                    "bf16" or "bfloat16" => "bf16",
                    "fp16" or "f16" or "half" => "fp16",
                    "native" => "native",
                    var other => other
                };

                if (precision is not ("f32" or "bf16" or "fp16" or "native"))
                {
                    Console.Error.WriteLine($"--precision expects f32, bf16, fp16 or native; got '{args[i + 1]}'.");
                    return 1;
                }
                precisionSet = true;
                i++;
            }
            else if (args[i] is "bf16" or "bfloat16")
            {
                precision = "bf16";
                precisionSet = true;
            }
            else if (args[i] is "fp16" or "f16" or "half")
            {
                precision = "fp16";
                precisionSet = true;
            }
            else if (args[i] == "--quantization")
            {
                if (i + 1 >= args.Length)
                {
                    Console.Error.WriteLine("--quantization needs a value (none|int8|int4).");
                    return 1;
                }

                quantizationValue = args[i + 1];
                quantizationSpecified = true;
                i++;
            }
            else if (args[i] == "--no-kv-cache")
                noKvCache = true;
            else if (args[i] == "--flash-decode")
            {
                if (i + 1 >= args.Length)
                {
                    Console.Error.WriteLine("--flash-decode needs a value (on|off).");
                    return 1;
                }

                string modeValue = args[i + 1].Trim().ToLowerInvariant();
                if (modeValue == "off") flashDecodeMode = Nivara.Silk.SilkFlashDecodeMode.Off;
                else if (modeValue == "on") flashDecodeMode = Nivara.Silk.SilkFlashDecodeMode.On;
                else
                {
                    Console.Error.WriteLine($"--flash-decode expects on or off; got '{args[i + 1]}'.");
                    return 1;
                }
                flashDecodeModeSet = true;
                i++;
            }
            else if (args[i] == "--flash-decode-kv-chunk")
            {
                if (i + 1 >= args.Length)
                {
                    Console.Error.WriteLine("--flash-decode-kv-chunk needs a positive integer value.");
                    return 1;
                }

                if (!int.TryParse(args[i + 1], NumberStyles.Integer, CultureInfo.InvariantCulture, out int chunk) || chunk <= 0)
                {
                    Console.Error.WriteLine($"--flash-decode-kv-chunk expects a positive integer; got '{args[i + 1]}'.");
                    return 1;
                }

                flashDecodeKvChunkSize = chunk;
                flashDecodeKvChunkSizeSet = true;
                i++;
            }
            else if (args[i] == "--force")
            {
                force = true;
                forceSet = true;
            }
            else if (args[i] is "--teacher-examples" or "--seed")
            {
                // The value is consumed even when it is nonsense, so the flag's value can never
                // fall through to the positional-mode branch below and be read as a mode name.
                if (i + 1 >= args.Length)
                {
                    Console.Error.WriteLine($"{args[i]} needs a value.");
                    return 1;
                }

                if (!TryParseCount(args[i + 1], out int parsed))
                {
                    Console.Error.WriteLine($"{args[i]} expects an integer; got '{args[i + 1]}'.");
                    return 1;
                }

                if (args[i] == "--teacher-examples") { teacherExamples = parsed; teacherExamplesSet = true; }
                else { seed = parsed; seedSet = true; }
                i++;
            }
            else if (args[i] == "--plain")
                plain = true;
            else if (args[i] == "--synthetic-weights")
                syntheticWeights = true;
            else if (args[i] == "--emit-token-ids")
                emitTokenIds = true;
            else if (args[i] == "--tolerance")
            {
                // Vision --silk compare gate bound (scaled residual). The value is consumed and
                // validated here so a bad flag can never fall through to the positional mode.
                if (i + 1 >= args.Length)
                {
                    Console.Error.WriteLine("--tolerance needs a value (positive number).");
                    return 1;
                }

                if (!double.TryParse(args[i + 1], NumberStyles.Float, CultureInfo.InvariantCulture,
                        out double parsedTolerance) || !double.IsFinite(parsedTolerance) || parsedTolerance <= 0)
                {
                    Console.Error.WriteLine($"--tolerance expects a positive finite number; got '{args[i + 1]}'.");
                    return 1;
                }

                _visionTolerance = parsedTolerance;
                i++;
            }
            else if (args[i] == "--json")
                _visionJson = true;
            else if (args[i] == "--silk")
                useSilk = true;
            else if (args[i] == "--blas")
                useBlas = true;
            else if (args[i] == "--threads")
            {
                if (i + 1 >= args.Length)
                {
                    Console.Error.WriteLine("--threads needs a value.");
                    return 1;
                }
                if (!TryParseCount(args[i + 1], out blasThreads) || blasThreads < 1)
                {
                    Console.Error.WriteLine($"--threads expects a positive integer; got '{args[i + 1]}'.");
                    return 1;
                }
                blasThreadsSet = true;
                i++;
            }
            else if (args[i] == "--blas-threads")
            {
                if (i + 1 >= args.Length)
                {
                    Console.Error.WriteLine("--blas-threads needs a value.");
                    return 1;
                }
                if (!TryParseCount(args[i + 1], out openBlasThreads) || openBlasThreads < 1)
                {
                    Console.Error.WriteLine($"--blas-threads expects a positive integer; got '{args[i + 1]}'.");
                    return 1;
                }
                openBlasThreadsSet = true;
                i++;
            }
            else if (args[i] == "--url")
            {
                // A required value, validated here because every other value-taking flag in this CLI
                // validates its own. Required rather than optional matters for parsing: an optional
                // value is a non-flag token that can be mistaken for the mode, which is how a
                // well-formed 'decision ollama benchmark' ends up rejected as a bad URL. A flag that
                // names its own value leaves the mode slot to the mode alone.
                if (i + 1 >= args.Length)
                {
                    Console.Error.WriteLine("--url needs a value.");
                    return 1;
                }

                urlArg = args[i + 1];
                if (!Uri.TryCreate(urlArg, UriKind.Absolute, out Uri? endpoint) ||
                    (endpoint.Scheme != Uri.UriSchemeHttp && endpoint.Scheme != Uri.UriSchemeHttps))
                {
                    Console.Error.WriteLine($"--url expects an absolute http(s) URL; got '{urlArg}'.");
                    return 1;
                }
                urlSet = true;
                i++;
            }
            else if (args[i] == "--model")
            {
                // The value is consumed even when the flag is last, so a missing value can never
                // fall through to the positional-mode branch below and be read as a mode name.
                if (i + 1 >= args.Length)
                {
                    Console.Error.WriteLine("--model needs a value.");
                    return 1;
                }

                modelArg = args[i + 1];
                if (string.IsNullOrWhiteSpace(modelArg))
                {
                    Console.Error.WriteLine("--model expects a non-empty model name.");
                    return 1;
                }
                modelSet = true;
                i++;
            }
            else if (args[i] is "--seq" or "--warmup" or "--iters")
            {
                // The value is consumed here even when it is nonsense, so a flag's value can never
                // fall through to the positional-mode branch below and be read as a mode name.
                if (i + 1 >= args.Length)
                {
                    Console.Error.WriteLine($"{args[i]} needs a value.");
                    return 1;
                }

                string value = args[i + 1];
                if (args[i] == "--seq") seqArg = value;
                else if (args[i] == "--warmup") warmupArg = value;
                else itersArg = value;
                i++;
            }
            else if (args[i] == "--text")
            {
                // The value is consumed even when the flag is last, so a missing value can never
                // fall through to the positional-mode branch below and be read as a mode name.
                if (i + 1 >= args.Length)
                {
                    Console.Error.WriteLine("--text needs a value.");
                    return 1;
                }

                text = args[i + 1];
                textSet = true;
                i++;
            }
            else if (args[i] == "--adapter")
            {
                if (i + 1 >= args.Length)
                {
                    Console.Error.WriteLine("--adapter needs a value (path to a .nva adapter, PEFT adapter directory, or .gguf).");
                    return 1;
                }
                adapterPath = args[i + 1];
                adapterSet = true;
                i++;
            }
            else if (args[i] == "--merge-adapter")
            {
                if (i + 1 >= args.Length)
                {
                    Console.Error.WriteLine("--merge-adapter needs a value (path to a .nva adapter, PEFT adapter directory, or .gguf).");
                    return 1;
                }
                mergeAdapterPath = args[i + 1];
                mergeAdapterSet = true;
                i++;
            }
            else if (args[i] == "--gguf")
            {
                if (i + 1 >= args.Length)
                {
                    Console.Error.WriteLine("--gguf needs a value (path to a .gguf model file).");
                    return 1;
                }
                ggufPath = args[i + 1];
                if (string.IsNullOrWhiteSpace(ggufPath))
                {
                    Console.Error.WriteLine("--gguf expects a non-empty .gguf path.");
                    return 1;
                }
                ggufSet = true;
                i++;
            }
            else if (modelType == "decision" && !engineSet && Decision.IsEngine(args[i]))
            {
                // The first positional of a 'decision' run names the engine. A token that is not an
                // engine name falls through to the mode below, so 'decision benchmark' and
                // 'decision ollama benchmark' both parse — the two token sets are disjoint, which
                // is what makes one positional slot safe for both. engineSet keeps a *second* engine
                // token from being re-read as an engine, so 'decision ollama ollaya' reaches the
                // mode allow-list and is rejected there instead of silently keeping the first one.
                engine = args[i];
                engineSet = true;
            }
            else if (mode.Length == 0)
                mode = args[i];
        }

        // SmolLM and Qwen default to their snapshot dtype: BF16 weights stay BF16 in memory and the
        // kernels widen them in-register, so a bare run never holds a widened F32 copy of the
        // checkpoint. Qwen distill is the exception (gradients need widened F32; see guard below).
        // Laya's in-process decision engine uses the same native contract (F16 storage / F32 compute).
        if ((isSmolLM || isQwen || isLaya || (modelType == "decision" && engine == "nivara")) && !precisionSet)
            precision = "native";

        if (string.IsNullOrEmpty(modelType) || modelType is "-h" or "--help")
        {
            Console.WriteLine("Usage: NivaraInference <mobilenet_v2|resnet18|minilm|distilbert|distilbert_sst|modernbert|laya|smollm|qwen|embeddinggemma2|decision|matrix> [--precision f32|bf16|fp16|native] [--silk] [benchmark|similarity|predict|generate|tools|distill|verify|image-path]");
            Console.WriteLine("       NivaraInference matrix   Print the precision/mode/device support matrix (markdown) to stdout");
            Console.WriteLine();
            Console.WriteLine("Modes:");
            Console.WriteLine("  benchmark         Run timed passes and report median timing");
            Console.WriteLine("  predict           Interactive sentiment REPL (distilbert_sst)");
            Console.WriteLine("  generate          Greedy causal-LM generation (smollm)");
            Console.WriteLine("  ab                A/B scalar vs widen comparison (smollm only)");
            Console.WriteLine("  tools             Native Qwen2.5 function calling (getWeather tool loop)");
            Console.WriteLine("  distill           Teacher distillation into a tiny sentiment classifier");
            Console.WriteLine("  compare           Vision (mobilenet_v2/resnet18): CPU↔Torch numeric oracle; with --silk also compares CPU↔Silk");
            Console.WriteLine("                    (maxAbs/maxRel/argmax + GATE PASS/FAIL); exits non-zero on FAIL");
            Console.WriteLine("  <image-path>      Run inference on a single image");
            Console.WriteLine();
            Console.WriteLine("Decision (no checkpoint; calls a decision-model engine over HTTP or in-process):");
            Console.WriteLine("  decision [engine] [mode]   engine: ollaya (default) | ollama | nivara (in-process); mode: default | benchmark | verify.");
            Console.WriteLine("                    Remote engines expose the SystemOne /v1/systemone API. Defaults per engine:");
            Console.WriteLine("                    Ollaya http://localhost:11435 laya:en, Ollama http://localhost:11434 tev1:0.8b.");
            Console.WriteLine("      e.g. 'decision'                   news assessment on Ollaya");
            Console.WriteLine("           'decision ollama'            news assessment on Ollama");
            Console.WriteLine("           'decision ollama benchmark'  timed assessments on Ollama");
            Console.WriteLine("           'decision nivara'            in-process assessment (native F16 storage / F32 compute)");
            Console.WriteLine("           'decision nivara benchmark'  timed in-process assessments");
            Console.WriteLine("           'decision nivara verify'     in-process vs an HTTP engine (Ollaya by default)");
            Console.WriteLine("                    'decision nivara' honors --precision f32|bf16|fp16|native (default: native).");
            Console.WriteLine("  decision benchmark  1 warmup + 3 timed passes per news item, median reported (--warmup N /");
            Console.WriteLine("                    --iters N raise them; defaults keep the 1 + 3 protocol). A sample is a");
            Console.WriteLine("                    full HTTP round trip, so these numbers are not comparable with 'laya");
            Console.WriteLine("                    benchmark' (in-process forward passes).");
            Console.WriteLine("  --url <url>       Engine endpoint instead of the default; must be an absolute http(s) URL.");
            Console.WriteLine("  --model <name>    Decision model to load on that engine; e.g. 'decision ollama --model tev1:0.8b'.");
            Console.WriteLine("                    Not every model an engine holds is a decision model; the engine rejects the others.");
            Console.WriteLine();
            Console.WriteLine("GPU (modernbert / laya):");
            Console.WriteLine("  --silk             Run on the OpenCL GPU through the hand-authored Silk.NET kernel");
            Console.WriteLine("                     stack (src/Nivara.Extensions/Silk/SilkKernels.cs). 'minilm' /");
            Console.WriteLine("                     'distilbert' / 'distilbert_sst' / 'modernbert' / 'laya', F32-only,");
            Console.WriteLine("                     model-supported modes (incl. compare/compare_diag where implemented); 'qwen' adds tools/distill. Competing");
            Console.WriteLine("                     BF16 weights on ModernBERT; fp16 supported there too. (Issue #1019)");
            Console.WriteLine("                     'smollm' / 'qwen' default to BF16 storage / F32 compute on Silk (native).");
            Console.WriteLine("  --tolerance <x>   Vision compare scaled-residual bound (|a-ref|/(1+|ref|)).");
            Console.WriteLine("                     Positive finite number; defaults F32 2e-4, BF16 0.5, FP16 0.05.");
            Console.WriteLine("  --json            Emit machine-readable JSON for vision compare modes.");
            Console.WriteLine();
            Console.WriteLine("BLAS (all models):");
            Console.WriteLine("  --blas             Register the OpenBLAS GEMM provider (opt-in). Default off;");
            Console.WriteLine("                     managed path remains the fallback.");
            Console.WriteLine("  --threads N        Nivara row-block count for --blas. Optional, default 1.");
            Console.WriteLine("  --blas-threads N   OpenBLAS pool size (openblas_set_num_threads). Optional,");
            Console.WriteLine("                     default 1. Not a rename of --threads.");
            Console.WriteLine("ModernBERT benchmark options (both paths, 'benchmark' mode only):");
            Console.WriteLine("  --seq N[,N...]   Sequence lengths to time, ascending and de-duplicated. Defaults to");
            Console.WriteLine("                   128,256 on CPU and 128,512,2048,4096 on --silk. The CPU path no");
            Console.WriteLine("                   longer builds a dense [L, L] mask (#476), so it has no dense-mask cap; a");
            Console.WriteLine("                   length above max_position_embeddings is skipped. A length below the");
            Console.WriteLine("                   sentence truncates it. (--seq is modernbert-only; --warmup / --iters");
            Console.WriteLine("                   below also take 'decision benchmark' — #676).");
            Console.WriteLine("  --warmup N       Untimed passes before timing (default 1)");
            Console.WriteLine("  --iters N        Timed passes; the median is reported (default 3)");
            Console.WriteLine();
            Console.WriteLine("Qwen options:");
            Console.WriteLine("  --text \"...\"      Override the default user prompt (tools or plain mode; default: Paris weather)");
            Console.WriteLine("  --plain           Plain (no-tools) prompt surface. With 'benchmark': run the plain-prompt");
            Console.WriteLine("                    decode benchmark; bare (no mode): single-shot plain chat demo.");

            Console.WriteLine("  --no-kv-cache      Disable the KV cache (re-run full forward each token)");
            Console.WriteLine("  --quantization <mode>  Canonical quantization knob: none (default), int8, int4 (experimental). smollm/qwen only. int4 requires --silk. Env NIVARA_QUANT_INT8=1|true promotes unspecified to int8 (explicit --quantization wins).");
            Console.WriteLine("  --flash-decode on|off       Silk decode attention knob (#1497): off=split (default), on=kv-split flash-decode. smollm/qwen --silk only; impossible/unsound configs fail loudly.");
            Console.WriteLine("  --flash-decode-kv-chunk N   Kv chunk size for --flash-decode on (positive integer, default 256). Bad gear knocks: no silent ignore/coercion/fallback.");
            Console.WriteLine("  --synthetic-weights  Run the synthetic (fabricated-weights) decode benchmark without a checkpoint (qwen/smollm/laya).");
            Console.WriteLine("  --teacher-examples N  Distill: annotate the first N train sentences (default: all)");
            Console.WriteLine("  --force            Distill: ignore the resumable teacher-label cache and recompute");
            Console.WriteLine("  --seed N           Distill: init seed, default 42 (same seed reproduces the run)");
            Console.WriteLine("  (--teacher-examples / --seed / --force are 'qwen distill' only; any other model or mode rejects them)");
            Console.WriteLine("  (--plain / --text / --no-kv-cache are 'qwen' options only; --no-kv-cache is the 'qwen tools' path only)");
            Console.WriteLine();
            Console.WriteLine("GGUF options (qwen, CPU only):");
            Console.WriteLine("  --gguf <path>         Load Qwen weights from a GGUF model file (Q4_K_M/Qwen2.5 GGUF). Reuses HF tokenizer/config from samples/data/qwen2.5-0.5b-instruct (D2). No silent fallback.");
            Console.WriteLine();
            Console.WriteLine("LoRA adapter options (smollm / qwen):");
            Console.WriteLine("  --adapter <path>       Apply a LoRA adapter before inference (canonical .nva, PEFT adapter directory, or .gguf).");
            Console.WriteLine("  --merge-adapter <path> Load adapter then merge into base weights (deployment path).");
            Console.WriteLine("                         With --silk the adapter is merged into Silk runtime weight buffers natively (no whole-model CPU materialization).");
            Console.WriteLine("                         INT8/INT4 quantized base weights are not supported for merge. No silent CPU fallback during inference.");
            Console.WriteLine("  Supported: smollm (default/benchmark/generate/profile), qwen (default/tools/benchmark/profile/plain).");
            Console.WriteLine("  Not supported: smollm ab, --synthetic-weights, qwen distill. Unsupported adapter configs fail loudly.");
            Console.WriteLine();
            Console.WriteLine("Precision (narrow-float models only — the vision models have no bf16/fp16 path):");
            Console.WriteLine("  --precision native  The checkpoint's own dtype with F32 compute: the weights stay exactly as");
            Console.WriteLine("                    shipped and every kernel widens them in-register. Default for smollm (BF16");
            Console.WriteLine("                    weights, ~269 MB resident instead of ~1.05 GB), qwen (BF16) and laya (F16,");
            Console.WriteLine("                    ~843 MB resident instead of ~1.69 GB); rejected for every other model.");
            Console.WriteLine("  --precision f32   Full float32 weights (qwen widened-at-load path; Silk F32 device path with --precision f32).");
            Console.WriteLine("  --precision bf16  BFloat16 (half weight memory). Bare 'bf16' also accepted.");
            Console.WriteLine("  --precision fp16  Half / fp16 (half weight memory). Bare 'fp16'|'half' also accepted.");
            Console.WriteLine("                    (rejected for qwen fp16 - Half range/precision insufficient for Qwen2.5-0.5B;");
            Console.WriteLine("                     qwen bf16 on Silk is the BF16 device path (BF16 storage / F32 compute);");
            Console.WriteLine("                     laya's default is now F16 storage / F32 compute, so fp16 stays the pure-Half");
            Console.WriteLine("                     compute opt-in; rejected where the run is F32-only: the vision models)");
            Console.WriteLine();
            Console.WriteLine("SIMD (narrow-float models: minilm / distilbert / distilbert_sst / modernbert / laya):");
            Console.WriteLine("  Narrow runs (bf16/fp16) are auto-widened to F32 SIMD; no toggle required.");
            Console.WriteLine("  A/B evidence: 'smollm ab' (compares the hidden opt-out vs. default).");
            return 1;
        }

        if (blasThreadsSet && !useBlas)
        {
            Console.Error.WriteLine("--threads is an option of '--blas' only; add --blas or drop --threads.");
            return 1;
        }

        if (openBlasThreadsSet && !useBlas)
        {
            Console.Error.WriteLine("--blas-threads is an option of '--blas' only; add --blas or drop --blas-threads.");
            return 1;
        }

        if (useBlas)
        {
            if (Nivara.Extensions.Blas.NivaraBlas.UseBlas(blasThreads, openBlasThreads))
            {
                Console.WriteLine($"BLAS: enabled ({blasThreads} row-block{(blasThreads == 1 ? "" : "s")}, {openBlasThreads} OpenBLAS thread{(openBlasThreads == 1 ? "" : "s")})");
                if (blasThreads > 1 && openBlasThreads > 1)
                    Console.WriteLine("BLAS: row-blocks and OpenBLAS threads are both above 1 (two pools).");
            }
            else
            {
                Console.Error.WriteLine($"BLAS: requested via --blas but provider could not be registered: {Nivara.Extensions.Blas.NivaraBlas.LastDiagnostic ?? "unknown reason"}");
                return 1;
            }
        }

        int[]? seqLengths = null;
        int warmup = ModernBert.DefaultWarmup;
        int iterations = ModernBert.DefaultIterations;
        string got = $"{modelType}{(mode.Length > 0 ? " " + mode : "")}";

        // Every guard below runs before the first disk touch: a bad option is a typo, and a typo should
        // cost a second rather than a 1.5 GB safetensors read. It also lets the gate in tests/Nivara.Tests
        // prove each reject on a machine that has no weights installed.

        if (!SupportedModes.ContainsKey(modelType))
        {
            Console.Error.WriteLine($"Unknown model type: {modelType}");
            return 1;
        }

        if (seqArg is not null || warmupArg is not null || itersArg is not null)
        {
            // Model scope: --seq is a shape parameter and stays modernbert-only; --warmup/--iters
            // parameterize the sampling protocol of both 'modernbert benchmark' (in-process passes)
            // and 'decision benchmark' (HTTP round trips), which is what #676 opens up.
            if (seqArg is not null && modelType != "modernbert")
            {
                Console.Error.WriteLine("--seq is an option of 'modernbert benchmark' only; no other model's benchmark takes it.");
                return 1;
            }

            if ((warmupArg is not null || itersArg is not null) && modelType is not ("modernbert" or "decision" or "minilm"))
            {
                Console.Error.WriteLine("--warmup / --iters are options of 'modernbert benchmark', 'minilm benchmark', and 'decision benchmark' only; no other model's benchmark takes them.");
                return 1;
            }

            // Mode scope: whichever of the flags above the run takes, it needs the benchmark mode
            // — a warmup count means nothing for a one-shot 'modernbert' or 'decision' run.
            if (mode != "benchmark")
            {
                string flags = modelType == "decision" ? "--warmup / --iters" : "--seq / --warmup / --iters";
                Console.Error.WriteLine($"{flags} need the 'benchmark' mode; got '{got}'. Drop the flag or add 'benchmark'.");
                return 1;
            }

            if (seqArg is not null && !TryParseSeqLengths(seqArg, out seqLengths, out string seqError))
            {
                Console.Error.WriteLine(seqError);
                return 1;
            }

            if (warmupArg is not null && (!TryParseCount(warmupArg, out warmup) || warmup < 1))
            {
                Console.Error.WriteLine($"--warmup expects a positive integer; got '{warmupArg}'.");
                return 1;
            }

            if (itersArg is not null && (!TryParseCount(itersArg, out iterations) || iterations < 1))
            {
                Console.Error.WriteLine($"--iters expects a positive integer; got '{itersArg}'.");
                return 1;
            }
        }

        if (_visionTolerance.HasValue && !(IsVisionModel(modelType) && mode == "compare"))
        {
            Console.Error.WriteLine($"--tolerance is an option of vision compare modes only ('mobilenet_v2 compare', 'mobilenet_v2 --silk compare', 'resnet18 compare', 'resnet18 --silk compare'); got '{got}'.");
            return 1;
        }

        if (_visionJson && !(IsVisionModel(modelType) && mode == "compare"))
        {
            Console.Error.WriteLine($"--json is an option of vision compare modes only ('mobilenet_v2 compare', 'mobilenet_v2 --silk compare', 'resnet18 compare', 'resnet18 --silk compare'); got '{got}'.");
            return 1;
        }

        if (useSilk && !SilkModes.ContainsKey(modelType))
        {
            Console.Error.WriteLine($"--silk is not supported for '{modelType}' (Silk models: {string.Join(", ", SilkModes.Keys)}).");
            return 1;
        }

        if (flashDecodeModeSet || flashDecodeKvChunkSizeSet)
        {
            if (!useSilk)
            {
                Console.Error.WriteLine("--flash-decode/--flash-decode-kv-chunk require --silk (Silk decode attention path only).");
                return 1;
            }

            if (modelType is not ("smollm" or "qwen"))
            {
                Console.Error.WriteLine($"--flash-decode/--flash-decode-kv-chunk are supported only for 'smollm' and 'qwen' on --silk; got '{modelType}'.");
                return 1;
            }

            if (flashDecodeKvChunkSizeSet && !flashDecodeModeSet)
            {
                Console.Error.WriteLine("--flash-decode-kv-chunk requires --flash-decode on|off to be set explicitly; refusing silent default.");
                return 1;
            }

            if (flashDecodeMode == Nivara.Silk.SilkFlashDecodeMode.Off && flashDecodeKvChunkSizeSet)
            {
                Console.Error.WriteLine("--flash-decode-kv-chunk was set but --flash-decode is off; refusing silent ignore. Set --flash-decode on or drop --flash-decode-kv-chunk.");
                return 1;
            }
        }

        try
        {
            _quantization = QuantizationKnob.Resolve(quantizationValue, quantizationSpecified);
        }
        catch (ArgumentException ex)
        {
            Console.Error.WriteLine(ex.Message);
            return 1;
        }

        _emitTokenIds = emitTokenIds;
        if (_emitTokenIds && modelType is not ("smollm" or "qwen"))
        {
            Console.Error.WriteLine("--emit-token-ids is supported only for 'smollm' and 'qwen' generation modes.");
            return 1;
        }

        if (_quantization != SilkWeightQuantization.None)
        {
            if (modelType is not ("smollm" or "qwen"))
            {
                Console.Error.WriteLine($"--quantization is supported only for 'smollm' and 'qwen'; got '{modelType}'. No silent fallback.");
                return 1;
            }

            if (_quantization == SilkWeightQuantization.Int4Block32 && !useSilk)
            {
                Console.Error.WriteLine("--quantization int4 requires --silk (CPU int4 is not supported). No silent fallback.");
                return 1;
            }
        }

        // Same reasoning as --seq: a flag scoped to one model's mode is a typo elsewhere, and a typo
        // should cost a second rather than a 1.5 GB safetensors read.
        if ((teacherExamplesSet || seedSet || forceSet) && modelType != "qwen")
        {
            Console.Error.WriteLine("--teacher-examples / --seed / --force are options of 'qwen distill' only; no other model takes them.");
            return 1;
        }

        if ((teacherExamplesSet || seedSet || forceSet) && mode != "distill")
        {
            Console.Error.WriteLine($"--teacher-examples / --seed / --force need the 'distill' mode; got '{got}'. Drop the flag or add 'distill'.");
            return 1;
        }

        // #580: the last options parsed for every model but consumed on one path. Same reasoning as
        // #571: a flag scoped to one model's mode is a typo elsewhere, and a typo should cost a
        // second rather than a 1.5 GB safetensors read.
        if (plain && !isQwen)
        {
            Console.Error.WriteLine("--plain is a 'qwen' option only: no other model has a plain-prompt surface.");
            return 1;
        }

        if (syntheticWeights && !isQwen && !isSmolLM && !isLaya)
        {
            Console.Error.WriteLine("--synthetic-weights is a 'qwen'/'smollm'/'laya' option only: no other model has a synthetic-weights path.");
            return 1;
        }

        if (plain && isQwen && mode.Length > 0 && mode != "benchmark" && mode != "profile")
        {
            Console.Error.WriteLine($"--plain is only valid with the default single-shot run, 'benchmark', or 'profile'; got '{got}'.");
            return 1;
        }

        if (syntheticWeights && (isQwen || isSmolLM || isLaya) && mode.Length > 0 && mode != "benchmark" && mode != "train" && mode != "profile")
        {
            Console.Error.WriteLine($"--synthetic-weights is only valid with the default single-shot run, 'benchmark', or 'profile'; got '{got}'.");
            return 1;
        }

        if (isSmolLM && !syntheticWeights && mode == "profile")
        {
            Console.Error.WriteLine("--profile is not supported for real-weights smollm runs. Use --benchmark for throughput or omit --benchmark for generation.");
            return 1;
        }

        // --text and --no-kv-cache ride the qwen prompt paths: RunPlain / RunTools are reached for
        // 'qwen', 'qwen tools' and any other mode that is not 'distill' / 'benchmark'; RunTools is
        // the only consumer of the KV-cache switch.
        bool qwenPromptPath = isQwen && mode is not ("distill" or "benchmark");

        if (textSet && !qwenPromptPath)
        {
            Console.Error.WriteLine($"--text is a 'qwen' / 'qwen tools' prompt option only; got '{got}'.");
            return 1;
        }

        if (noKvCache && (!qwenPromptPath || plain))
        {
            Console.Error.WriteLine($"--no-kv-cache is the 'qwen tools' path only; got '{got}'.");
            return 1;
        }

        // --url and --model parameterize the engine the 'decision' demo talks to; no other run
        // reads them, so reject them loudly rather than let an invocation look like it did
        // something. The engine positional needs no guard of its own: for any other model it is
        // simply a mode, and the allow-list below rejects it.
        if (urlSet && modelType != "decision")
        {
            Console.Error.WriteLine($"--url is a 'decision' option only; got '{got}'.");
            return 1;
        }

        if (urlSet && modelType == "decision" && engine == "nivara")
        {
            Console.Error.WriteLine("--url is not supported for the in-process 'nivara' engine.");
            return 1;
        }

        // --model picks which model on that engine to load; same reasoning as --url.
        if (modelSet && modelType != "decision")
        {
            Console.Error.WriteLine($"--model is a 'decision' option only; got '{got}'.");
            return 1;
        }

        if (modelSet && modelType == "decision" && engine == "nivara" && mode == "verify")
        {
            Console.Error.WriteLine("--model is not supported for 'decision nivara verify'.");
            return 1;
        }

        if (modelSet && modelType == "decision" && engine == "nivara" && mode != "verify"
            && modelArg != "convaiinnovations/laya")
        {
            Console.Error.WriteLine("--model must name 'convaiinnovations/laya' for the 'nivara' engine.");
            return 1;
        }

        // The mode allow-list (#587). An unrecognised mode used to fall through to the model's default
        // runner: the vision models printed "Image not found" and exited 0, and qwen ran the tools demo.
        if (!IsSupportedMode(modelType, mode))
        {
            Console.Error.WriteLine(IsVisionModel(modelType)
                ? $"Unsupported mode or image '{mode}' for '{modelType}'; supported: benchmark, compare, compare_diag, or the path of an existing image."
                : $"Unsupported mode '{mode}' for '{modelType}'; supported: {ModeList(modelType)}.");
            return 1;
        }

        if (useSilk && !SilkModes[modelType].Contains(mode))
        {
            var silkModes = string.Join(", ", SilkModes[modelType].Select(m => m.Length == 0 ? "default" : m));
            Console.Error.WriteLine($"--silk does not support mode '{(mode.Length > 0 ? mode : "default")}' for '{modelType}' (Silk modes: {silkModes}).");
            return 1;
        }

        bool benchmark = mode == "benchmark";
        bool compare = mode == "compare";
        bool compareDiag = mode == "compare_diag";
        bool fp16 = precision == "fp16";
        bool bf16 = precision == "bf16";
        bool native = precision == "native";

        if (modelType == "decision" && engine != "nivara" && precisionSet)
        {
            Console.Error.WriteLine($"--precision is supported only for the in-process 'decision nivara' engine (same Laya contract: f32|bf16|fp16|native); '{engine}' is an HTTP engine and does not load local weights.");
            return 1;
        }

        // Precision/native contract (#1833): single authoritative decision in SupportMatrix.
        // Keep user-facing messages stable (pinned by InferenceCliArgumentTests).
        var precisionKind = native ? PrecisionKind.Native
            : bf16 ? PrecisionKind.Bf16
            : fp16 ? PrecisionKind.Fp16
            : PrecisionKind.F32;
        var deviceKind = useSilk ? DeviceKind.Silk : DeviceKind.Cpu;
        bool isDecisionNivara = modelType == "decision" && engine == "nivara";

        // Native-model restriction is checked before gguf/adapter (original precedence).
        if (native && !SupportMatrix.IsNativePrecisionModel(modelType, isDecisionNivara))
        {
            Console.Error.WriteLine(SupportMatrix.ValidatePrecisionSelection(modelType, mode, deviceKind, precisionKind, synthetic: syntheticWeights, isDecisionNivara: isDecisionNivara));
            return 1;
        }

        bool layaNative = native && isLaya;
        bool layaNativeCpu = layaNative && !useSilk;

        if (ggufSet)
        {
            if (_quantization != SilkWeightQuantization.None)
            {
                Console.Error.WriteLine("--quantization / NIVARA_QUANT_INT8 does not apply to --gguf (GGUF quantization is determined by the GGUF file/Q4K path). Remove --quantization or unset NIVARA_QUANT_INT8.");
                return 1;
            }
            if (!isQwen)
            {
                Console.Error.WriteLine($"--gguf is a 'qwen' option only; got '{got}'.");
                return 1;
            }
            if (syntheticWeights)
            {
                Console.Error.WriteLine("--gguf cannot be combined with --synthetic-weights (choose one weight source).");
                return 1;
            }
            if (mode == "distill")
            {
                Console.Error.WriteLine("--gguf is not supported for 'qwen distill' yet (distill expects the safetensors teacher path).");
                return 1;
            }
            if (mode == "profile" && !useSilk)
            {
                Console.Error.WriteLine("--profile is not supported for GGUF CPU runs yet; add --silk to profile the Silk decode path.");
                return 1;
            }
            if (!File.Exists(ggufPath))
            {
                Console.Error.WriteLine($"GGUF model file not found: '{ggufPath}'.");
                return 1;
            }
        }

        if (adapterSet || mergeAdapterSet)
        {
            if (modelType is not ("smollm" or "qwen"))
            {
                Console.Error.WriteLine($"--adapter/--merge-adapter are supported only for 'smollm' and 'qwen' (Llama-family LoRA); got '{modelType}'.");
                return 1;
            }
            if (syntheticWeights)
            {
                Console.Error.WriteLine("--adapter/--merge-adapter are not supported with --synthetic-weights (no checkpoint-backed base model to adapt).");
                return 1;
            }
            if (isSmolLM && mode == "ab")
            {
                Console.Error.WriteLine("--adapter/--merge-adapter are not supported for 'smollm ab' (kernel microbenchmark, not a generation path).");
                return 1;
            }
            if (isQwen && mode == "distill")
            {
                Console.Error.WriteLine("--adapter/--merge-adapter are not supported for 'qwen distill' (distill trains an F32 student from a base teacher; adapting the teacher is out of scope).");
                return 1;
            }
            // CPU adapter apply/merge requires float compute type (same as NivaraChat).
            // Silk runtime adapter load and merge are supported; merge is applied into Silk runtime weight buffers natively.
            if (!useSilk && (bf16 || fp16))
            {
                Console.Error.WriteLine($"--adapter/--merge-adapter require float compute on CPU (use --precision f32 or --precision native for smollm/qwen); got --precision {precision}.");
                return 1;
            }
            if (adapterSet && !File.Exists(adapterPath) && !Directory.Exists(adapterPath))
            {
                Console.Error.WriteLine($"Adapter not found: '{adapterPath}'. Expected a .nva adapter file, a PEFT adapter directory, or a .gguf file.");
                return 1;
            }
            if (mergeAdapterSet && !File.Exists(mergeAdapterPath) && !Directory.Exists(mergeAdapterPath))
            {
                Console.Error.WriteLine($"Adapter not found: '{mergeAdapterPath}'. Expected a .nva adapter file, a PEFT adapter directory, or a .gguf file.");
                return 1;
            }
            if (adapterSet && mergeAdapterSet)
                Console.Error.WriteLine("Warning: both --adapter and --merge-adapter were set; using --merge-adapter (merged path wins).");
        }

        // Remaining precision/native checks run after adapter/gguf guards (original precedence).
        if (!(native && !SupportMatrix.IsNativePrecisionModel(modelType, isDecisionNivara)))
        {
            string? precisionError = SupportMatrix.ValidatePrecisionSelection(modelType, mode, deviceKind, precisionKind, synthetic: syntheticWeights, isDecisionNivara: isDecisionNivara);
            if (precisionError is not null)
            {
                Console.Error.WriteLine(precisionError);
                return 1;
            }
        }

        // Qwen distill trains a small F32 student/baseline; the Qwen teacher is inference-only.
        // Teacher inference honors f32/bf16/native (Silk and CPU). fp16 remains rejected for Qwen.

        // The decision demo has no checkpoint: it calls a decision-model engine over HTTP, so it
        // dispatches here, before the model-file lookup below (which assumes a safetensors file).
        // warmup/iterations default to the same 1 + 3 the benchmark used before #676, so an
        // invocation that does not ask for more samples sees no change.
        if (modelType == "decision" && mode == "verify" && engine != "nivara")
        {
            Console.Error.WriteLine("'verify' requires the 'nivara' engine.");
            return 1;
        }

        if (modelType == "decision")
            return mode switch
            {
                "benchmark" => Decision.Benchmark(engine, urlArg, modelArg, warmup, iterations, precision).GetAwaiter().GetResult(),
                "verify" => Decision.Verify(engine, urlArg, modelArg, precision).GetAwaiter().GetResult(),
                _ => Decision.Run(engine, urlArg, modelArg, precision).GetAwaiter().GetResult(),
            };

        if (isQwen && syntheticWeights)
        {
            if (mode == "profile")
            {
                if (useSilk)
                    return Qwen.RunSyntheticProfileSilk(plain, bf16 || native);

                if (native)
                    return Qwen.RunSyntheticProfile<float, BFloat16>(plain);
                if (bf16)
                    return Qwen.RunSyntheticProfile<BFloat16, BFloat16>(plain);
                return Qwen.RunSyntheticProfile<float, float>(plain);
            }

            if (useSilk)
                return Qwen.RunSyntheticBenchmarkSilk(plain, bf16 || native);

            if (native)
                return Qwen.RunSyntheticBenchmark<float, BFloat16>(plain);
            if (bf16)
                return Qwen.RunSyntheticBenchmark<BFloat16, BFloat16>(plain);
            return Qwen.RunSyntheticBenchmark<float, float>(plain);
        }

        if (isSmolLM && syntheticWeights)
        {
            if (mode == "profile")
            {
                if (useSilk)
                    return RunSmolLMSyntheticProfileSilk(bf16 || native, flashDecodeMode, flashDecodeKvChunkSize);

                if (native)
                    return RunSmolLMSyntheticProfile<float, BFloat16>();
                if (bf16)
                    return RunSmolLMSyntheticProfile<BFloat16, BFloat16>();
                return RunSmolLMSyntheticProfile<float, float>();
            }

            if (useSilk)
                return RunSmolLMSyntheticBenchmarkSilk(bf16 || native, flashDecodeMode, flashDecodeKvChunkSize);

            if (native)
                return RunSmolLMSyntheticBenchmark<float, BFloat16>();
            if (bf16)
                return RunSmolLMSyntheticBenchmark<BFloat16, BFloat16>();
            return RunSmolLMSyntheticBenchmark<float, float>();
        }

        if (isLaya && syntheticWeights)
        {
            if (mode == "train")
            {
                var synthTensors = Laya.SynthesizeTensors<float>(LayaSyntheticConfig, LayaSyntheticAgent);
                var synthModelDir = Laya.CreateSyntheticModelDir(LayaSyntheticConfig, LayaSyntheticAgent);
                if (useSilk) return Laya.RunTrainGpu(synthTensors, synthModelDir);
                return Laya.RunTrain(synthTensors, synthModelDir);
            }
            string syntheticModelDir = Laya.CreateSyntheticModelDir(LayaSyntheticConfig, LayaSyntheticAgent);

            if (useSilk)
            {
                if (native)
                {
                    var t = Laya.SynthesizeTensors<Half>(LayaSyntheticConfig, LayaSyntheticAgent);
                    if (mode == "benchmark") return Laya.RunBenchmarkGpu(t, syntheticModelDir, Nivara.AI.GpuSeamFactories.LayaFp16);
                    return Laya.RunGpu(t, syntheticModelDir);
                }
                if (bf16)
                {
                    var t = Laya.SynthesizeTensors<System.Numerics.BFloat16>(LayaSyntheticConfig, LayaSyntheticAgent);
                    var widened = WidenBFloat16Tensors(t);
                    if (mode == "benchmark") return Laya.RunBenchmarkGpu(widened, syntheticModelDir, Nivara.AI.GpuSeamFactories.Laya);
                    return Laya.RunGpu(widened, syntheticModelDir, Nivara.AI.GpuSeamFactories.Laya);
                }
                var ft = Laya.SynthesizeTensors<float>(LayaSyntheticConfig, LayaSyntheticAgent);
                if (mode == "benchmark") return Laya.RunBenchmarkGpu(ft, syntheticModelDir, Nivara.AI.GpuSeamFactories.Laya);
                return Laya.RunGpu(ft, syntheticModelDir, Nivara.AI.GpuSeamFactories.Laya);
            }

            if (native)
            {
                var t = Laya.SynthesizeTensors<Half>(LayaSyntheticConfig, LayaSyntheticAgent);
                return Laya.Run<float, Half>(t, syntheticModelDir, mode, "native (F16 storage, F32 compute)");
            }
            if (bf16)
            {
                var t = Laya.SynthesizeTensors<System.Numerics.BFloat16>(LayaSyntheticConfig, LayaSyntheticAgent);
                return Laya.Run<System.Numerics.BFloat16, System.Numerics.BFloat16>(t, syntheticModelDir, mode, "BFloat16");
            }
            if (fp16)
            {
                var t = Laya.SynthesizeTensors<Half>(LayaSyntheticConfig, LayaSyntheticAgent);
                return Laya.Run<Half, Half>(t, syntheticModelDir, mode, "Half");
            }
            var f32t = Laya.SynthesizeTensors<float>(LayaSyntheticConfig, LayaSyntheticAgent);
            return Laya.Run<float, float>(f32t, syntheticModelDir, mode, "F32");
        }

        string modelDir = Path.Combine("samples", "data", resolvedType);
        string modelPath = Path.Combine(modelDir, "model.safetensors");

        if (modelType == "embeddinggemma2")
            return RunEmbeddingGemma2(modelDir, useSilk, benchmark, warmup, iterations);

        if (!ggufSet)
        {
            if (!File.Exists(modelPath))
            {
                Console.Error.WriteLine($"Model file not found: {modelPath}");
                return 1;
            }

            if (!_visionJson)
                Console.WriteLine($"Loading weights ({precision}) from {Path.GetFileName(modelPath)}...");
        }

        // Exactly one dtype is read per run. The F32 map is loaded on first use, so a run that
        // consumes bf16/Half weights never holds a widened duplicate of the same checkpoint.
        // Exception: vision Silk narrow paths (mobilenet_v2/resnet18 --silk --bf16/--fp16) load
        // F32 and down-convert because the vision GPU runners are constructed from the F32 map;
        // skip the unused narrow-dtype file read in that case to keep one dtype read per run.
        bool visionSilkNarrow = useSilk
            && modelType is "mobilenet_v2" or "resnet18"
            && (bf16 || fp16);

        Dictionary<string, (float[] Data, int[] Shape)>? tensorsF32 = null;
        Dictionary<string, (float[] Data, int[] Shape)> F32()
        {
            if (tensorsF32 is not null) return tensorsF32;

            var loadSwF32 = Stopwatch.StartNew();
            tensorsF32 = SafeTensorsLoader.Read(modelPath);
            loadSwF32.Stop();
            if (!_visionJson)
            {
                Console.WriteLine($"  SafeTensors parse (F32): {loadSwF32.ElapsedMilliseconds} ms ({tensorsF32.Count} tensors)");
                Console.WriteLine();
            }
            return tensorsF32;
        }

        Dictionary<string, (BFloat16[] Data, int[] Shape)> tensorsBf16 = null!;
        if (!ggufSet && (bf16 || (native && !layaNative)) && !visionSilkNarrow)
        {
            var loadSwBf16 = Stopwatch.StartNew();
            tensorsBf16 = SafeTensorsLoader.Read<BFloat16>(modelPath);
            loadSwBf16.Stop();
            Console.WriteLine($"  SafeTensors parse (BFloat16): {loadSwBf16.ElapsedMilliseconds} ms ({tensorsBf16.Count} tensors)");
            Console.WriteLine();
        }

        Dictionary<string, (Half[] Data, int[] Shape)> tensorsHalf = null!;
        if (!ggufSet && (fp16 || layaNative) && !visionSilkNarrow)
        {
            var loadSwFp16 = Stopwatch.StartNew();
            tensorsHalf = SafeTensorsLoader.Read<Half>(modelPath);
            loadSwFp16.Stop();
            Console.WriteLine($"  SafeTensors parse (Half): {loadSwFp16.ElapsedMilliseconds} ms ({tensorsHalf.Count} tensors)");
            Console.WriteLine();
        }

        switch (modelType)
        {
            case "mobilenet_v2":
                if (useSilk)
                {
                    _visionNarrowBf16 = bf16;
                    _visionNarrowFp16 = fp16;
                    var mobSilkTensors = F32();
                    if (benchmark) return RunMobileNetV2SilkBenchmark(mobSilkTensors);
                    if (compare) return RunMobileNetV2SilkCompare(mobSilkTensors);
                    if (compareDiag) return InferenceCompare.VisionCompareDiag(F32(), "mobilenet_v2");
                    return RunMobileNetV2SilkInference(mobSilkTensors, mode);
                }
                if (compareDiag) return InferenceCompare.VisionCompareDiag(F32(), "mobilenet_v2");
                if (compare) return InferenceCompare.VisionCompare(F32(), "mobilenet_v2", _visionTolerance, _visionJson);
                return benchmark ? RunMobileNetV2Benchmark(F32()) : RunMobileNetV2Inference(F32(), mode);
            case "resnet18":
                if (useSilk)
                {
                    _visionNarrowBf16 = bf16;
                    _visionNarrowFp16 = fp16;
                    var resSilkTensors = F32();
                    if (benchmark) return RunResNet18SilkBenchmark(resSilkTensors);
                    if (compare) return RunResNet18SilkCompare(resSilkTensors);
                    if (compareDiag) return InferenceCompare.VisionCompareDiag(F32(), "resnet18");
                    return RunResNet18SilkInference(resSilkTensors, mode);
                }
                if (compareDiag) return InferenceCompare.VisionCompareDiag(F32(), "resnet18");
                if (compare) return InferenceCompare.VisionCompare(F32(), "resnet18", _visionTolerance, _visionJson);
                return benchmark ? RunResNet18Benchmark(F32()) : RunResNet18Inference(F32(), mode);
            case "minilm":
                if (useSilk)
                {
                    if (bf16)
                    {
                        if (mode == "similarity") return RunMiniLmSilkSimilarityBf16(tensorsBf16);
                        if (benchmark) return BenchmarkMiniLmSilkBf16(tensorsBf16, warmup, iterations);
                        if (compare) return RunMiniLmSilkCompareBf16(tensorsBf16);
                        return RunMiniLmSilkInferenceBf16(tensorsBf16);
                    }
                    if (fp16)
                    {
                        if (mode == "similarity") return RunMiniLmSilkSimilarityFp16(tensorsHalf);
                        if (benchmark) return BenchmarkMiniLmSilkFp16(tensorsHalf, warmup, iterations);
                        if (compare) return RunMiniLmSilkCompareFp16(tensorsHalf);
                        return RunMiniLmSilkInferenceFp16(tensorsHalf);
                    }
                    var miniSilkTensors = F32();
                    if (mode == "similarity") return RunMiniLmSilkSimilarity(miniSilkTensors);
                    if (benchmark) return BenchmarkMiniLmSilk(miniSilkTensors, warmup, iterations);
                    if (compare) return RunMiniLmSilkCompare(miniSilkTensors);
                    return RunMiniLmSilkInference(miniSilkTensors);
                }
                if (bf16) return benchmark ? BenchmarkMiniLM(tensorsBf16, "BFloat16") : RunMiniLMBFloat16(tensorsBf16);
                if (fp16) return benchmark ? BenchmarkMiniLM(tensorsHalf, "Half") : RunMiniLMHalf(tensorsHalf);
                if (compare) return RunMiniLMCompare(F32());
                return mode == "similarity" ? RunMiniLMSimilarity(F32()) : benchmark ? BenchmarkMiniLM(F32(), "F32") : RunMiniLMInference(F32());
            case "distilbert":
                if (useSilk)
                {
                    if (bf16)
                    {
                        if (benchmark) return BenchmarkDistilBertSilkBf16(tensorsBf16);
                        if (compare) return RunDistilBertSilkCompareBf16(tensorsBf16);
                        return RunDistilBertSilkInferenceBf16(tensorsBf16);
                    }
                    if (fp16)
                    {
                        if (benchmark) return BenchmarkDistilBertSilkFp16(tensorsHalf);
                        if (compare) return RunDistilBertSilkCompareFp16(tensorsHalf);
                        return RunDistilBertSilkInferenceFp16(tensorsHalf);
                    }
                    var distSilkTensors = F32();
                    if (compare) return RunDistilBertSilkCompare(distSilkTensors);
                    return benchmark ? BenchmarkDistilBertSilk(distSilkTensors) : RunDistilBertSilkInference(distSilkTensors);
                }
                if (bf16) return benchmark ? BenchmarkDistilBert(tensorsBf16, "BFloat16") : RunDistilBertBFloat16(tensorsBf16);
                if (fp16) return benchmark ? BenchmarkDistilBert(tensorsHalf, "Half") : RunDistilBertHalf(tensorsHalf);
                if (compare) return RunDistilBertCompare(F32());
                return benchmark ? BenchmarkDistilBert(F32(), "F32") : RunDistilBertInference(F32());
            case "distilbert_sst":
                if (useSilk)
                {
                    if (bf16)
                    {
                        if (mode == "predict") return RunDistilBertSstSilkPredictBf16(tensorsBf16);
                        if (benchmark) return BenchmarkDistilBertSstSilkBf16(tensorsBf16);
                        if (compare) return RunDistilBertSstSilkCompareBf16(tensorsBf16);
                        return RunDistilBertSstSilkInferenceBf16(tensorsBf16);
                    }
                    if (fp16)
                    {
                        if (mode == "predict") return RunDistilBertSstSilkPredictFp16(tensorsHalf);
                        if (benchmark) return BenchmarkDistilBertSstSilkFp16(tensorsHalf);
                        if (compare) return RunDistilBertSstSilkCompareFp16(tensorsHalf);
                        return RunDistilBertSstSilkInferenceFp16(tensorsHalf);
                    }
                    var sstSilkTensors = F32();
                    if (mode == "predict") return RunDistilBertSstSilkPredict(sstSilkTensors);
                    if (benchmark) return BenchmarkDistilBertSstSilk(sstSilkTensors);
                    if (compare) return RunDistilBertSstSilkCompare(sstSilkTensors);
                    return RunDistilBertSstSilkInference(sstSilkTensors);
                }
                if (bf16) return benchmark ? BenchmarkDistilBertSst(tensorsBf16, "BFloat16") : RunDistilBertSstBFloat16(tensorsBf16);
                if (fp16) return benchmark ? BenchmarkDistilBertSst(tensorsHalf, "Half") : RunDistilBertSstHalf(tensorsHalf);
                if (compare) return RunDistilBertSstCompare(F32());
                if (mode == "predict") return RunDistilBertSstPredict(F32());
                return benchmark ? BenchmarkDistilBertSst(F32(), "F32") : RunDistilBertSstInference(F32());
            case "laya":
                if (useSilk)
                {
                    if (mode == "train")
                        return Laya.RunTrainGpu(F32(), modelDir);
                    if (bf16)
                    {
                        if (benchmark) return Laya.RunBenchmarkGpu(tensorsBf16, modelDir, Nivara.AI.GpuSeamFactories.LayaBf16);
                        if (compare) return Laya.CompareGpu(tensorsBf16, modelDir, Nivara.AI.GpuSeamFactories.LayaBf16);
                        return Laya.RunGpu(tensorsBf16, modelDir);
                    }
                    if (native || fp16)
                    {
                        if (benchmark) return Laya.RunBenchmarkGpu(tensorsHalf, modelDir, Nivara.AI.GpuSeamFactories.LayaFp16);
                        if (compare) return Laya.CompareGpu(tensorsHalf, modelDir, Nivara.AI.GpuSeamFactories.LayaFp16);
                        return Laya.RunGpu(tensorsHalf, modelDir);
                    }
                    Nivara.AI.OpenLayaSession open = Nivara.AI.GpuSeamFactories.Laya;
                    if (benchmark) return Laya.RunBenchmarkGpu(F32(), modelDir, open);
                    if (compare) return Laya.CompareGpu(F32(), modelDir, open);
                    return Laya.RunGpu(F32(), modelDir, open);
                }
                if (mode == "train") return Laya.RunTrain(F32(), modelDir);
                if (compare)
                {
                    if (bf16) return Laya.Compare<BFloat16, BFloat16>(tensorsBf16, modelDir, "BFloat16");
                    if (layaNativeCpu) return Laya.Compare<float, Half>(tensorsHalf, modelDir, "native (F16 storage, F32 compute)");
                    if (fp16) return Laya.Compare<Half, Half>(tensorsHalf, modelDir, "Half");
                    return Laya.Compare<float, float>(F32(), modelDir, "F32");
                }
                if (bf16) return Laya.Run<BFloat16, BFloat16>(tensorsBf16, modelDir, mode, "BFloat16");
                if (layaNativeCpu) return Laya.Run<float, Half>(tensorsHalf, modelDir, mode, "native (F16 storage, F32 compute)");
                if (fp16) return Laya.Run<Half, Half>(tensorsHalf, modelDir, mode, "Half");
                return Laya.Run<float, float>(F32(), modelDir, mode, "F32");
            case "modernbert":
                if (useSilk)
                {
                    if (bf16)
                    {
                        if (mode == "train-head") return ModernBert.RunTrainHeadGpu(tensorsBf16, modelDir);
                        if (benchmark) return ModernBert.BenchmarkGpu(tensorsBf16, modelDir, seqLengths, warmup, iterations, Nivara.AI.GpuSeamFactories.ModernBertBf16);
                        if (compare) return ModernBert.CompareGpu(tensorsBf16, modelDir, Nivara.AI.GpuSeamFactories.ModernBertBf16);
                        // compare_diag is F32-only (reference fixture is float32); guard rejects narrow before dispatch.
                        return ModernBert.RunGpu(tensorsBf16, modelDir);
                    }
                    if (fp16)
                    {
                        if (mode == "train-head") return ModernBert.RunTrainHeadGpu(tensorsHalf, modelDir);
                        if (benchmark) return ModernBert.BenchmarkGpu(tensorsHalf, modelDir, seqLengths, warmup, iterations, Nivara.AI.GpuSeamFactories.ModernBertFp16);
                        if (compare) return ModernBert.CompareGpu(tensorsHalf, modelDir, Nivara.AI.GpuSeamFactories.ModernBertFp16);
                        // compare_diag is F32-only (reference fixture is float32); guard rejects narrow before dispatch.
                        return ModernBert.RunGpu(tensorsHalf, modelDir);
                    }
                    OpenModernBertSession open = Nivara.AI.GpuSeamFactories.ModernBert;
                    var mbSilkTensors = F32();
                    if (mode == "train-head") return ModernBert.RunTrainHeadGpu(mbSilkTensors, modelDir, open);
                    if (benchmark) return ModernBert.BenchmarkGpu(mbSilkTensors, modelDir, seqLengths, warmup, iterations, open);
                    if (compare) return ModernBert.CompareGpu(mbSilkTensors, modelDir, open);
                    if (compareDiag) return ModernBert.CompareDiag(F32(), modelDir);
                    return ModernBert.RunGpu(mbSilkTensors, modelDir, open);
                }
                if (mode == "train-head")
                {
                    if (bf16) return ModernBert.RunTrainHead<BFloat16, BFloat16>(tensorsBf16, modelDir, "BFloat16");
                    if (fp16) return ModernBert.RunTrainHead<Half, Half>(tensorsHalf, modelDir, "Half");
                    return ModernBert.RunTrainHead<float, float>(F32(), modelDir, "F32");
                }
                if (compareDiag) return ModernBert.CompareDiag(F32(), modelDir);
                if (compare) return ModernBert.Compare(F32(), modelDir);
                if (bf16) return ModernBert.Run<BFloat16, BFloat16>(tensorsBf16, modelDir, mode, "BFloat16", seqLengths, warmup, iterations);
                if (fp16) return ModernBert.Run<Half, Half>(tensorsHalf, modelDir, mode, "Half", seqLengths, warmup, iterations);
                return ModernBert.Run<float, float>(F32(), modelDir, mode, "F32", seqLengths, warmup, iterations);
            case "smollm":
                if (useSilk)
                {
                    if (bf16 || native)
                    {
                        if (benchmark) return BenchmarkSmolLMSilk(tensorsBf16, flashDecodeMode, flashDecodeKvChunkSize, adapterPath, mergeAdapterPath);
                        return RunSmolLMSilk(tensorsBf16, flashDecodeMode, flashDecodeKvChunkSize, adapterPath, mergeAdapterPath);
                    }
                    if (benchmark) return BenchmarkSmolLMSilk(F32(), flashDecodeMode, flashDecodeKvChunkSize, adapterPath, mergeAdapterPath);
                    return RunSmolLMSilk(F32(), flashDecodeMode, flashDecodeKvChunkSize, adapterPath, mergeAdapterPath);
                }
                if (mode == "ab")
                {
                    if (bf16) return SmolLMAb(tensorsBf16);
                    if (fp16) return SmolLMAb(tensorsHalf);
                    return SmolLMAb(F32());
                }
                if (native) return benchmark ? BenchmarkSmolLMNative(tensorsBf16, adapterPath, mergeAdapterPath) : RunSmolLMNative(tensorsBf16, adapterPath, mergeAdapterPath);
                if (bf16) return benchmark ? BenchmarkSmolLM(tensorsBf16, adapterPath, mergeAdapterPath) : RunSmolLM(tensorsBf16, adapterPath, mergeAdapterPath);
                if (fp16) return benchmark ? BenchmarkSmolLM(tensorsHalf, adapterPath, mergeAdapterPath) : RunSmolLM(tensorsHalf, adapterPath, mergeAdapterPath);
                return benchmark ? BenchmarkSmolLM(F32(), adapterPath, mergeAdapterPath) : RunSmolLM(F32(), adapterPath, mergeAdapterPath);
            case "qwen":
                if (ggufSet)
                {
                    // GGUF path (D2): weights from GGUF, tokenizer/config dir reused from HF model dir.
                    if (useSilk)
                    {
                        if (adapterPath is not null || mergeAdapterPath is not null)
                        {
                            Console.Error.WriteLine("--adapter/--merge-adapter are not supported for GGUF+Silk yet.");
                            return 1;
                        }
                        if (mode == "benchmark" || mode == "profile")
                            return plain
                                ? Qwen.RunPlainBenchmarkSilkFromGguf(ggufPath!, modelDir, text, flashDecodeMode, flashDecodeKvChunkSize, profile: mode == "profile")
                                : Qwen.RunBenchmarkSilkFromGguf(ggufPath!, modelDir, flashDecodeMode, flashDecodeKvChunkSize, profile: mode == "profile");
                        if (plain)
                            return Qwen.RunPlainSilkFromGguf(ggufPath!, modelDir, text, flashDecodeMode, flashDecodeKvChunkSize);
                        return Qwen.RunToolsSilkFromGguf(ggufPath!, modelDir, useKvCache: !noKvCache, text, flashDecodeMode, flashDecodeKvChunkSize);
                    }
                    if (mode == "benchmark" || mode == "profile")
                    {
                        if (native || bf16)
                            return plain
                                ? Qwen.RunPlainBenchmarkFromGguf<float, BFloat16>(ggufPath!, modelDir, adapterPath, mergeAdapterPath)
                                : Qwen.RunBenchmarkFromGguf<float, BFloat16>(ggufPath!, modelDir, adapterPath, mergeAdapterPath);
                        return plain
                            ? Qwen.RunPlainBenchmarkFromGguf<float, float>(ggufPath!, modelDir, adapterPath, mergeAdapterPath)
                            : Qwen.RunBenchmarkFromGguf<float, float>(ggufPath!, modelDir, adapterPath, mergeAdapterPath);
                    }
                    if (plain)
                    {
                        if (native || bf16)
                            return Qwen.RunPlainFromGguf<float, BFloat16>(ggufPath!, modelDir, text, adapterPath, mergeAdapterPath);
                        return Qwen.RunPlainFromGguf<float, float>(ggufPath!, modelDir, text, adapterPath, mergeAdapterPath);
                    }
                    if (native || bf16)
                        return Qwen.RunToolsFromGguf<float, BFloat16>(ggufPath!, modelDir, useKvCache: !noKvCache, text, adapterPath, mergeAdapterPath);
                    return Qwen.RunToolsFromGguf<float, float>(ggufPath!, modelDir, useKvCache: !noKvCache, text, adapterPath, mergeAdapterPath);
                }
                if (useSilk)
                {
                    // Native (default) and explicit bf16 both keep BF16 weights on the device and
                    // widen in-register (F32 activations) -- the same BF16 device path (#1222).
                    // Distill trains a small F32 student; the Qwen teacher is inference-only and
                    // honors the selected precision. Adapter/merge-adapter not supported for distill (validated above).
                    if (mode == "distill")
                    {
                        if (bf16 || native)
                            return Qwen.RunDistillSilk(tensorsBf16, modelDir, teacherExamples, force, seed, flashDecodeMode, flashDecodeKvChunkSize);
                        return Qwen.RunDistillSilk(F32(), modelDir, teacherExamples, force, seed, flashDecodeMode, flashDecodeKvChunkSize);
                    }
                    if (bf16 || native)
                    {
                        if (mode == "benchmark" || mode == "profile") return Qwen.RunBenchmarkSilk(tensorsBf16, modelDir, flashDecodeMode, flashDecodeKvChunkSize, adapterPath, mergeAdapterPath);
                        if (plain) return Qwen.RunPlainSilk(tensorsBf16, modelDir, text, flashDecodeMode, flashDecodeKvChunkSize, adapterPath, mergeAdapterPath);
                        return Qwen.RunToolsSilk(tensorsBf16, modelDir, useKvCache: !noKvCache, text, flashDecodeMode, flashDecodeKvChunkSize, adapterPath, mergeAdapterPath);
                    }
                    if (mode == "benchmark" || mode == "profile") return Qwen.RunBenchmarkSilk(F32(), modelDir, flashDecodeMode, flashDecodeKvChunkSize, adapterPath, mergeAdapterPath);
                    if (plain) return Qwen.RunPlainSilk(F32(), modelDir, text, flashDecodeMode, flashDecodeKvChunkSize, adapterPath, mergeAdapterPath);
                    return Qwen.RunToolsSilk(F32(), modelDir, useKvCache: !noKvCache, text, flashDecodeMode, flashDecodeKvChunkSize, adapterPath, mergeAdapterPath);
                }
                if (mode == "distill")
                {
                    if (native) return Qwen.RunDistill<float, BFloat16>(tensorsBf16, modelDir, teacherExamples, force, seed);
                    if (bf16) return Qwen.RunDistill<BFloat16, BFloat16>(tensorsBf16, modelDir, teacherExamples, force, seed);
                    return Qwen.RunDistill<float, float>(F32(), modelDir, teacherExamples, force, seed);
                }
                if (mode == "benchmark" || mode == "profile")
                {
                    if (native) return plain ? Qwen.RunPlainBenchmark<float, BFloat16>(tensorsBf16, modelDir, adapterPath, mergeAdapterPath) : Qwen.RunBenchmark<float, BFloat16>(tensorsBf16, modelDir, adapterPath, mergeAdapterPath);
                    if (bf16) return plain ? Qwen.RunPlainBenchmark<BFloat16, BFloat16>(tensorsBf16, modelDir, adapterPath, mergeAdapterPath) : Qwen.RunBenchmark<BFloat16, BFloat16>(tensorsBf16, modelDir, adapterPath, mergeAdapterPath);
                    return plain ? Qwen.RunPlainBenchmark<float, float>(F32(), modelDir, adapterPath, mergeAdapterPath) : Qwen.RunBenchmark<float, float>(F32(), modelDir, adapterPath, mergeAdapterPath);
                }
                if (plain)
                {
                    if (native) return Qwen.RunPlain<float, BFloat16>(tensorsBf16, modelDir, text, adapterPath, mergeAdapterPath);
                    if (bf16) return Qwen.RunPlain<BFloat16, BFloat16>(tensorsBf16, modelDir, text, adapterPath, mergeAdapterPath);
                    return Qwen.RunPlain<float, float>(F32(), modelDir, text, adapterPath, mergeAdapterPath);
                }
                if (native) return Qwen.RunTools<float, BFloat16>(tensorsBf16, modelDir, useKvCache: !noKvCache, text, adapterPath, mergeAdapterPath);
                if (bf16) return Qwen.RunTools<BFloat16, BFloat16>(tensorsBf16, modelDir, useKvCache: !noKvCache, text, adapterPath, mergeAdapterPath);
                return Qwen.RunTools<float, float>(F32(), modelDir, useKvCache: !noKvCache, text, adapterPath, mergeAdapterPath);
            default:
                Console.Error.WriteLine($"Unknown model type: {modelType}");
                return 1;
        }
    }

    /// <summary>
    /// Parses an integer option value. The explicit culture is what makes the result the same on
    /// every machine: <c>NumberStyles.Integer</c> allows a leading sign, and the sign character
    /// comes from the culture's <c>NumberFormatInfo.PositiveSign</c> — <c>ar-SA</c> and <c>fa-IR</c>
    /// spell it <c>؎+</c>, so the parameterless <c>int.TryParse</c> rejects a plain <c>+12</c>
    /// there and accepts it here. Digits, surrounding whitespace and group separators behave
    /// identically either way.
    /// </summary>
    static bool TryParseCount(string raw, out int value)
        => int.TryParse(raw, NumberStyles.Integer, CultureInfo.InvariantCulture, out value);

    /// <summary>
    /// Parses a <c>--seq</c> value — one length or a comma-separated list — ascending and
    /// de-duplicated, so the printed table stays ordered however the list was typed. A token must
    /// be a positive integer, which also settles the <c>--seq 1,000</c> trap: the comma is the
    /// list separator, so that is the tokens <c>1</c> and <c>000</c>, and <c>000</c> is not a length.
    /// </summary>
    static bool TryParseSeqLengths(string raw, out int[] lengths, out string error)
    {
        var requested = new List<int>();
        foreach (string token in raw.Split(',', StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries))
        {
            if (!TryParseCount(token, out int length) || length <= 0)
            {
                lengths = [];
                error = $"--seq expects positive integers, one value or a comma-separated list; got '{token}' in \"{raw}\".";
                return false;
            }

            requested.Add(length);
        }

        if (requested.Count == 0)
        {
            lengths = [];
            error = $"--seq needs at least one sequence length; got \"{raw}\".";
            return false;
        }

        lengths = [.. requested.Distinct().Order()];
        error = "";
        return true;
    }

    static int RunMobileNetV2Benchmark(Dictionary<string, (float[] Data, int[] Shape)> tensors)
    {
        Console.WriteLine("=== MobileNetV2 Benchmark ===");
        Console.WriteLine($"Device: CPU (.NET {Environment.Version})");
        Console.WriteLine();

        var buildSw = Stopwatch.StartNew();
        var model = MobileNetV2.LoadWeights(tensors);
        buildSw.Stop();
        Console.WriteLine($"Model build: {buildSw.ElapsedMilliseconds} ms");

        int paramCount = MobileNetV2.CountParameters(tensors);
        Console.WriteLine($"Parameters: {paramCount:N0}");
        Console.WriteLine();

        int n = 1, c = 3, h = 224, w = 224;
        Console.WriteLine("Warmup (3 passes)...");
        for (int i = 0; i < 3; i++)
        {
            var dummy = CreateRandomInput(n, c, h, w);
            model.Forward(dummy);
        }
        Console.WriteLine();

        Console.WriteLine($"Benchmark: synthetic {w}x{h} input (10 passes)...");
        var times = new List<double>();
        for (int i = 0; i < 10; i++)
        {
            var input = CreateRandomInput(n, c, h, w);
            var sw = Stopwatch.StartNew();
            var output = model.Forward(input);
            sw.Stop();
            double ms = sw.ElapsedMilliseconds + sw.ElapsedTicks / (double)Stopwatch.Frequency * 1000.0;
            times.Add(ms);
            Console.WriteLine($"  Run {i + 1,2}: {ms:F1} ms");
        }
        Console.WriteLine($"  Average: {times.Average():F1} ms  (min={times.Min():F1}, max={times.Max():F1})");

        var lastInput = CreateRandomInput(n, c, h, w);
        var lastOutput = model.Forward(lastInput);
        PrintTopK(lastOutput);
        Console.WriteLine();

        RunImageBenchmarks(model);
        return 0;
    }

    static int RunResNet18Benchmark(Dictionary<string, (float[] Data, int[] Shape)> tensors)
    {
        Console.WriteLine("=== ResNet-18 Benchmark ===");
        Console.WriteLine($"Device: CPU (.NET {Environment.Version})");
        Console.WriteLine();

        var buildSw = Stopwatch.StartNew();
        var model = ResNet18.LoadWeights(tensors);
        buildSw.Stop();
        Console.WriteLine($"Model build: {buildSw.ElapsedMilliseconds} ms");

        int paramCount = ResNet18.CountParameters(tensors);
        Console.WriteLine($"Parameters: {paramCount:N0}");
        Console.WriteLine();

        int n = 1, c = 3, h = 224, w = 224;
        Console.WriteLine("Warmup (3 passes)...");
        for (int i = 0; i < 3; i++)
        {
            var dummy = CreateRandomInput(n, c, h, w);
            model.Forward(dummy);
        }
        Console.WriteLine();

        Console.WriteLine($"Benchmark: synthetic {w}x{h} input (10 passes)...");
        var times = new List<double>();
        for (int i = 0; i < 10; i++)
        {
            var input = CreateRandomInput(n, c, h, w);
            var sw = Stopwatch.StartNew();
            var output = model.Forward(input);
            sw.Stop();
            double ms = sw.ElapsedMilliseconds + sw.ElapsedTicks / (double)Stopwatch.Frequency * 1000.0;
            times.Add(ms);
            Console.WriteLine($"  Run {i + 1,2}: {ms:F1} ms");
        }
        Console.WriteLine($"  Average: {times.Average():F1} ms  (min={times.Min():F1}, max={times.Max():F1})");

        var lastInput = CreateRandomInput(n, c, h, w);
        var lastOutput = model.Forward(lastInput);
        PrintTopK(lastOutput);
        Console.WriteLine();

        RunImageBenchmarks(model);
        return 0;
    }

    static void RunImageBenchmarks(Module<float> model)
    {
        string imageDir = Path.Combine("samples", "data", "images");
        if (!Directory.Exists(imageDir))
        {
            Console.WriteLine("No images directory found, skipping image benchmarks.");
            return;
        }

        var imageFiles = Directory.GetFiles(imageDir, "*.jpg").OrderBy(f => f).ToArray();
        if (imageFiles.Length == 0)
        {
            Console.WriteLine("No .jpg images found, skipping image benchmarks.");
            return;
        }

        Console.WriteLine($"Benchmark: real images ({imageFiles.Length} images)...");
        foreach (var path in imageFiles)
        {
            using var img = new Bitmap(path);
            var sw = Stopwatch.StartNew();
            var input = PreprocessImage(img, 224);
            var output = model.Forward(input);
            sw.Stop();
            double ms = sw.ElapsedMilliseconds + sw.ElapsedTicks / (double)Stopwatch.Frequency * 1000.0;
            Console.WriteLine($"  {Path.GetFileName(path)} ({img.Width}x{img.Height}): {ms:F1} ms");
            PrintTopK(output, k: 3);
            Console.WriteLine();
        }
    }

    static int RunMobileNetV2Inference(
        Dictionary<string, (float[] Data, int[] Shape)> tensors, string mode)
    {
        Console.WriteLine("Building MobileNetV2 model...");
        var sw = Stopwatch.StartNew();
        var model = MobileNetV2.LoadWeights(tensors);
        sw.Stop();
        Console.WriteLine($"Model built in {sw.ElapsedMilliseconds} ms");
        Console.WriteLine();

        if (string.IsNullOrEmpty(mode))
        {
            RunInference(model);
            return 0;
        }
        return RunImageInference(model, mode);
    }


    static int RunMobileNetV2SilkInference(Dictionary<string, (float[] Data, int[] Shape)> tensors, string mode)
    {
        Console.WriteLine("Building MobileNetV2 (Silk)...");
        using var runtime = new Nivara.Silk.SilkRuntime();
        var runner = _visionNarrowBf16
            ? new Nivara.Silk.SilkMobileNetV2GpuRunner(runtime, ToBFloat16VisionTensors(tensors))
            : _visionNarrowFp16
                ? new Nivara.Silk.SilkMobileNetV2GpuRunner(runtime, ToHalfVisionTensors(tensors))
                : new Nivara.Silk.SilkMobileNetV2GpuRunner(runtime, tensors);
        Console.WriteLine($"Device: runtime.DeviceDescription");
        Console.WriteLine();

        float[] input;
        if (string.IsNullOrEmpty(mode))
        {
            var t = CreateRandomInput(1, 3, 224, 224);
            t.Data.TryGetSpan(out var sp);
            input = sp.ToArray();
        }
        else
        {
            if (!File.Exists(mode))
            {
                Console.Error.WriteLine($"Image not found: {mode}");
                return 1;
            }
            using var img = new Bitmap(mode);
            var tt = PreprocessImage(img, 224);
            tt.Data.TryGetSpan(out var sp);
            input = sp.ToArray();
        }

        var sw = Stopwatch.StartNew();
        var logits = runner.Forward(input);
        sw.Stop();
        Console.WriteLine($"Forward pass: {sw.ElapsedMilliseconds} ms");
        Console.WriteLine($"Output: {logits.Length} logits");
        PrintTopK(ReverseGradTensor<float>.FromArray(logits));
        return 0;
    }

    static int RunMobileNetV2SilkBenchmark(Dictionary<string, (float[] Data, int[] Shape)> tensors)
    {
        Console.WriteLine("=== MobileNetV2 Silk Benchmark ===");
        using var runtime = new Nivara.Silk.SilkRuntime();
        Console.WriteLine($"Device: {runtime.DeviceDescription}");
        Console.WriteLine();
        var runner = _visionNarrowBf16
            ? new Nivara.Silk.SilkMobileNetV2GpuRunner(runtime, ToBFloat16VisionTensors(tensors))
            : _visionNarrowFp16
                ? new Nivara.Silk.SilkMobileNetV2GpuRunner(runtime, ToHalfVisionTensors(tensors))
                : new Nivara.Silk.SilkMobileNetV2GpuRunner(runtime, tensors);

        Console.WriteLine("Warmup (3 passes)...");
        for (int i = 0; i < 3; i++)
        {
            var dummy = CreateRandomInput(1, 3, 224, 224);
            dummy.Data.TryGetSpan(out var sp);
            runner.Forward(sp.ToArray());
        }
        Console.WriteLine();

        Console.WriteLine("Benchmark: synthetic 224x224 input (10 passes)...");
        var times = new List<double>();
        for (int i = 0; i < 10; i++)
        {
            var input = CreateRandomInput(1, 3, 224, 224);
            input.Data.TryGetSpan(out var sp);
            var sw = Stopwatch.StartNew();
            var output = runner.Forward(sp.ToArray());
            sw.Stop();
            double ms = sw.ElapsedMilliseconds + sw.ElapsedTicks / (double)Stopwatch.Frequency * 1000.0;
            times.Add(ms);
            Console.WriteLine($"  Run {i + 1,2}: {ms:F1} ms");
        }
        Console.WriteLine($"  Average: {times.Average():F1} ms  (min={times.Min():F1}, max={times.Max():F1})");
        return 0;
    }

    static int VisionSilkCompare(
        Dictionary<string, (float[] Data, int[] Shape)> tensors,
        string modelType,
        Func<float[], float[]> silkForward,
        Func<Dictionary<string, (float[] Data, int[] Shape)>, Module<float>> loadCpu)
    {
        string inputPath = Path.Combine("samples", "data", "compare_input.bin");
        if (!File.Exists(inputPath))
        {
            Console.Error.WriteLine($"Input file not found: {inputPath}");
            Console.Error.WriteLine("Run: python samples/NivaraInference/Python/generate_input.py");
            return 1;
        }

        var rawBytes = File.ReadAllBytes(inputPath);
        float[] inputData = new float[rawBytes.Length / 4];
        Buffer.BlockCopy(rawBytes, 0, inputData, 0, rawBytes.Length);

        string precision = _visionNarrowBf16 ? "bf16" : _visionNarrowFp16 ? "fp16" : "f32";
        double tolerance = _visionTolerance ?? precision switch
        {
            "bf16" => VisionParity.Bf16MaxScaledResidual,
            "fp16" => VisionParity.Fp16MaxScaledResidual,
            _ => VisionParity.F32MaxScaledResidual,
        };

        if (!_visionJson)
        {
            Console.WriteLine($"CPU↔Silk numeric parity oracle: {modelType} ({precision})");
            Console.WriteLine($"Tolerance (scaled residual): {tolerance:E3}");
            Console.WriteLine("Running CPU and Silk forward passes...");
        }
        var cpu = VisionParity.CpuLogits(loadCpu(tensors), inputData);
        var sw = Stopwatch.StartNew();
        var silk = silkForward(inputData);
        sw.Stop();

        if (!_visionJson)
        {
            Console.WriteLine($"Silk forward pass: {sw.ElapsedMilliseconds} ms");
            Console.WriteLine($"Output: {silk.Length} logits");
            Console.Write("  [");
            for (int i = 0; i < Math.Min(10, silk.Length); i++)
            {
                Console.Write($"{silk[i]:F6}");
                if (i < 9) Console.Write(", ");
            }
            Console.WriteLine("]");
        }

        var stats = VisionParity.Compare(silk, cpu);
        int cpuArgmax = VisionParity.ArgMax(cpu);
        int silkArgmax = VisionParity.ArgMax(silk);

        VisionParity.Stats? torchStats = null;
        int? torchArgmax = null;
        string fixturePath = Path.Combine("samples", "data", "torch-comparison", $"vision_{modelType}_logits.bin");
        if (File.Exists(fixturePath))
        {
            var fixtureBytes = File.ReadAllBytes(fixturePath);
            float[] torch = new float[fixtureBytes.Length / 4];
            Buffer.BlockCopy(fixtureBytes, 0, torch, 0, fixtureBytes.Length);
            if (torch.Length == silk.Length)
            {
                torchStats = VisionParity.Compare(silk, torch);
                torchArgmax = VisionParity.ArgMax(torch);
            }
        }

        bool pass = stats.MaxRel <= tolerance && stats.ArgmaxMismatches == 0;
        if (_visionJson)
        {
            Console.WriteLine(System.Text.Json.JsonSerializer.Serialize(new
            {
                model = modelType,
                mode = "silk-compare",
                precision,
                tolerance,
                maxAbs = stats.MaxAbs,
                maxRel = stats.MaxRel,
                argmaxMismatches = stats.ArgmaxMismatches,
                cpuArgmax,
                silkArgmax,
                torchMaxAbs = torchStats?.MaxAbs,
                torchMaxRel = torchStats?.MaxRel,
                torchArgmaxMismatches = torchStats?.ArgmaxMismatches,
                torchArgmax,
                pass
            }));
        }
        else
        {
            Console.WriteLine($"maxAbs={stats.MaxAbs:E3} maxRel={stats.MaxRel:E3} "
                + $"argmaxMismatches={stats.ArgmaxMismatches} "
                + $"(cpuArgmax={cpuArgmax}, silkArgmax={silkArgmax})");
            if (torchStats is { } ts)
                Console.WriteLine($"vs Torch fixture: maxAbs={ts.MaxAbs:E3} maxRel={ts.MaxRel:E3} "
                    + $"argmaxMismatches={ts.ArgmaxMismatches} (torchArgmax={torchArgmax})");
            else if (File.Exists(fixturePath))
                Console.WriteLine("vs Torch fixture: skipped (length mismatch)");
            Console.WriteLine(pass ? "GATE: PASS" : "GATE: FAIL");
        }
        return pass ? 0 : 1;
    }

    internal static int RunMobileNetV2SilkCompare(Dictionary<string, (float[] Data, int[] Shape)> tensors)
    {
        using var runtime = new Nivara.Silk.SilkRuntime();
        var runner = _visionNarrowBf16
            ? new Nivara.Silk.SilkMobileNetV2GpuRunner(runtime, ToBFloat16VisionTensors(tensors))
            : _visionNarrowFp16
                ? new Nivara.Silk.SilkMobileNetV2GpuRunner(runtime, ToHalfVisionTensors(tensors))
                : new Nivara.Silk.SilkMobileNetV2GpuRunner(runtime, tensors);
        return VisionSilkCompare(tensors, "mobilenet_v2", runner.Forward, t => MobileNetV2.LoadWeights(t));
    }

    static int RunResNet18SilkInference(Dictionary<string, (float[] Data, int[] Shape)> tensors, string mode)
    {
        Console.WriteLine("Building ResNet-18 (Silk)...");
        using var runtime = new Nivara.Silk.SilkRuntime();
        var runner = _visionNarrowBf16
            ? new Nivara.Silk.SilkResNet18GpuRunner(runtime, ToBFloat16VisionTensors(tensors))
            : _visionNarrowFp16
                ? new Nivara.Silk.SilkResNet18GpuRunner(runtime, ToHalfVisionTensors(tensors))
                : new Nivara.Silk.SilkResNet18GpuRunner(runtime, tensors);
        Console.WriteLine($"Device: runtime.DeviceDescription");
        Console.WriteLine();

        float[] input;
        if (string.IsNullOrEmpty(mode))
        {
            var t = CreateRandomInput(1, 3, 224, 224);
            t.Data.TryGetSpan(out var sp);
            input = sp.ToArray();
        }
        else
        {
            if (!File.Exists(mode))
            {
                Console.Error.WriteLine($"Image not found: {mode}");
                return 1;
            }
            using var img = new Bitmap(mode);
            var tt = PreprocessImage(img, 224);
            tt.Data.TryGetSpan(out var sp);
            input = sp.ToArray();
        }

        var sw = Stopwatch.StartNew();
        var logits = runner.Forward(input);
        sw.Stop();
        Console.WriteLine($"Forward pass: {sw.ElapsedMilliseconds} ms");
        Console.WriteLine($"Output: {logits.Length} logits");
        PrintTopK(ReverseGradTensor<float>.FromArray(logits));
        return 0;
    }

    static int RunResNet18SilkBenchmark(Dictionary<string, (float[] Data, int[] Shape)> tensors)
    {
        Console.WriteLine("=== ResNet-18 Silk Benchmark ===");
        using var runtime = new Nivara.Silk.SilkRuntime();
        var runner = _visionNarrowBf16
            ? new Nivara.Silk.SilkResNet18GpuRunner(runtime, ToBFloat16VisionTensors(tensors))
            : _visionNarrowFp16
                ? new Nivara.Silk.SilkResNet18GpuRunner(runtime, ToHalfVisionTensors(tensors))
                : new Nivara.Silk.SilkResNet18GpuRunner(runtime, tensors);

        Console.WriteLine("Warmup (3 passes)...");
        for (int i = 0; i < 3; i++)
        {
            var dummy = CreateRandomInput(1, 3, 224, 224);
            dummy.Data.TryGetSpan(out var sp);
            runner.Forward(sp.ToArray());
        }
        Console.WriteLine();

        Console.WriteLine("Benchmark: synthetic 224x224 input (10 passes)...");
        var times = new List<double>();
        for (int i = 0; i < 10; i++)
        {
            var input = CreateRandomInput(1, 3, 224, 224);
            input.Data.TryGetSpan(out var sp);
            var sw = Stopwatch.StartNew();
            var output = runner.Forward(sp.ToArray());
            sw.Stop();
            double ms = sw.ElapsedMilliseconds + sw.ElapsedTicks / (double)Stopwatch.Frequency * 1000.0;
            times.Add(ms);
            Console.WriteLine($"  Run {i + 1,2}: {ms:F1} ms");
        }
        Console.WriteLine($"  Average: {times.Average():F1} ms  (min={times.Min():F1}, max={times.Max():F1})");
        return 0;
    }

    internal static int RunResNet18SilkCompare(Dictionary<string, (float[] Data, int[] Shape)> tensors)
    {
        using var runtime = new Nivara.Silk.SilkRuntime();
        var runner = _visionNarrowBf16
            ? new Nivara.Silk.SilkResNet18GpuRunner(runtime, ToBFloat16VisionTensors(tensors))
            : _visionNarrowFp16
                ? new Nivara.Silk.SilkResNet18GpuRunner(runtime, ToHalfVisionTensors(tensors))
                : new Nivara.Silk.SilkResNet18GpuRunner(runtime, tensors);
        return VisionSilkCompare(tensors, "resnet18", runner.Forward, t => ResNet18.LoadWeights(t));
    }

    static int RunResNet18Inference(
        Dictionary<string, (float[] Data, int[] Shape)> tensors, string mode)
    {
        Console.WriteLine("Building ResNet-18 model...");
        var sw = Stopwatch.StartNew();
        var model = ResNet18.LoadWeights(tensors);
        sw.Stop();
        Console.WriteLine($"Model built in {sw.ElapsedMilliseconds} ms");
        Console.WriteLine();

        if (string.IsNullOrEmpty(mode))
        {
            RunInference(model);
            return 0;
        }
        return RunImageInference(model, mode);
    }

    static void RunInference(Module<float> model)
    {
        var input = CreateRandomInput(1, 3, 224, 224);

        Console.WriteLine($"Running forward pass with input [1,3,224,224]...");
        var sw = Stopwatch.StartNew();
        var output = model.Forward(input);
        sw.Stop();
        Console.WriteLine($"Forward pass completed in {sw.ElapsedMilliseconds} ms");
        Console.WriteLine($"Output shape: [{string.Join(", ", output.Shape)}]");

        PrintTopK(output);
    }

    static int RunImageInference(Module<float> model, string imagePath)
    {
        // Unreachable from the guard-validated CLI (the mode allow-list requires the path to exist),
        // but the path can disappear between the check and here; a missing image is an error, not a
        // silent success.
        if (!File.Exists(imagePath))
        {
            Console.Error.WriteLine($"Image not found: {imagePath}");
            return 1;
        }

        Console.WriteLine($"Loading image: {imagePath}");
        using var img = new Bitmap(imagePath);
        Console.WriteLine($"  Original size: {img.Width}x{img.Height}");

        var input = PreprocessImage(img, 224);
        Console.WriteLine($"  Preprocessed to [1,3,224,224]");

        Console.WriteLine($"Running forward pass...");
        var sw = Stopwatch.StartNew();
        var output = model.Forward(input);
        sw.Stop();
        Console.WriteLine($"Forward pass completed in {sw.ElapsedMilliseconds} ms");
        Console.WriteLine($"Output shape: [{string.Join(", ", output.Shape)}]");

        PrintTopK(output);
        return 0;
    }

    static ReverseGradTensor<float> CreateRandomInput(int n, int c, int h, int w)
    {
        int total = n * c * h * w;
        var data = new float[total];
        var rng = new Random(42);
        for (int i = 0; i < total; i++)
            data[i] = rng.NextSingle() * 2f - 1f;

        var input = ReverseGradTensor<float>.FromMatrix(data, n, c * h * w);
        input.Reshape(n, c, h, w);
        return input;
    }

    static ReverseGradTensor<float> PreprocessImage(Bitmap img, int size)
    {
        using var resized = new Bitmap(img, new Size(size, size));

        float[] mean = [0.485f, 0.456f, 0.406f];
        float[] std = [0.229f, 0.224f, 0.225f];
        var data = new float[3 * size * size];

        for (int y = 0; y < size; y++)
        {
            for (int x = 0; x < size; x++)
            {
                var pixel = resized.GetPixel(x, y);
                int spatialIdx = y * size + x;
                data[0 * size * size + spatialIdx] = (pixel.R / 255.0f - mean[0]) / std[0];
                data[1 * size * size + spatialIdx] = (pixel.G / 255.0f - mean[1]) / std[1];
                data[2 * size * size + spatialIdx] = (pixel.B / 255.0f - mean[2]) / std[2];
            }
        }

        var input = ReverseGradTensor<float>.FromMatrix(data, 1, 3 * size * size);
        input.Reshape(1, 3, size, size);
        return input;
    }

    static void SaveDiag(string diagDir, string name, ReverseGradTensor<float> tensor)
    {
        int total = tensor.Length;
        var data = new float[total];
        tensor.Data.TryGetSpan(out var span);
        if (!span.IsEmpty)
            span.Slice(0, total).CopyTo(data);
        else
            tensor.Data.CopyTo(data, 0);

        string path = Path.Combine(diagDir, $"{name}.bin");
        using var fs = File.Create(path);
        fs.Write(MemoryMarshal.AsBytes(data.AsSpan()));

        double mean = TensorPrimitives.Average(data.AsSpan());
        float min = TensorPrimitives.Min(data.AsSpan()), max = TensorPrimitives.Max(data.AsSpan());
        string shapeStr = string.Join("x", tensor.Shape);
        Console.WriteLine($"  {name}: [{shapeStr}], mean={mean:F6}, min={min:F6}, max={max:F6}");
        Console.Write($"    first9: [");
        for (int i = 0; i < Math.Min(9, total); i++)
        {
            Console.Write($"{data[i]:F6}");
            if (i < Math.Min(9, total) - 1) Console.Write(", ");
        }
        Console.WriteLine("]");
    }

    internal static void RunResNet18Diag(
        Dictionary<string, (float[] Data, int[] Shape)> tensors,
        ReverseGradTensor<float> input,
        string diagDir)
    {
        Console.WriteLine("=== ResNet-18 Step-by-Step Diagnostics ===");
        Console.WriteLine();

        var stemConv = new Conv2d<float>(3, 64, 7, stride: 2, padding: 3, bias: false);
        var stemBn = new BatchNorm2d<float>(64);
        var stemPool = new MaxPool2d<float>(kernelSize: 3, stride: 2, padding: 1);

        ResNet18.LoadConv(stemConv,
            tensors["resnet.embedder.embedder.convolution.weight"].Data,
            tensors["resnet.embedder.embedder.convolution.weight"].Shape);
        ResNet18.LoadBn(stemBn,
            tensors.TryGetValue("resnet.embedder.embedder.normalization.weight", out var sw0) ? sw0.Data : null,
            tensors.TryGetValue("resnet.embedder.embedder.normalization.bias", out var sb0) ? sb0.Data : null,
            tensors.TryGetValue("resnet.embedder.embedder.normalization.running_mean", out var sm0) ? sm0.Data : null,
            tensors.TryGetValue("resnet.embedder.embedder.normalization.running_var", out var sv0) ? sv0.Data : null);
        stemBn.Eval();

        Console.WriteLine("--- Step 1: Stem Conv ---");
        var x = stemConv.Forward(input);
        SaveDiag(diagDir, "cs_step1_stem_conv", x);
        Console.WriteLine();

        Console.WriteLine("--- Step 2: Stem BN (eval) ---");
        x = stemBn.Forward(x);
        SaveDiag(diagDir, "cs_step2_stem_bn", x);
        Console.WriteLine();

        Console.WriteLine("--- Step 3: Stem ReLU ---");
        x = ReverseGradOperations.Relu(x);
        SaveDiag(diagDir, "cs_step3_stem_relu", x);
        Console.WriteLine();

        Console.WriteLine("--- Step 4: Stem Pool ---");
        x = stemPool.Forward(x);
        SaveDiag(diagDir, "cs_step4_stem_pool", x);
        Console.WriteLine();

        string[] stagePrefixes = [
            "resnet.encoder.stages.0.layers.0",
            "resnet.encoder.stages.0.layers.1",
            "resnet.encoder.stages.1.layers.0",
            "resnet.encoder.stages.1.layers.1",
            "resnet.encoder.stages.2.layers.0",
            "resnet.encoder.stages.2.layers.1",
            "resnet.encoder.stages.3.layers.0",
            "resnet.encoder.stages.3.layers.1",
        ];
        int[] inChannels = [64, 64, 64, 128, 128, 256, 256, 512];
        int[] outChannels = [64, 64, 128, 128, 256, 256, 512, 512];
        int[] strides = [1, 1, 2, 1, 2, 1, 2, 1];

        for (int i = 0; i < 8; i++)
        {
            bool hasDownsample = inChannels[i] != outChannels[i] || strides[i] != 1;

            var conv1 = new Conv2d<float>(inChannels[i], outChannels[i], 3, stride: strides[i], padding: 1, bias: false);
            var bn1 = new BatchNorm2d<float>(outChannels[i]);
            var conv2 = new Conv2d<float>(outChannels[i], outChannels[i], 3, padding: 1, bias: false);
            var bn2 = new BatchNorm2d<float>(outChannels[i]);

            Conv2d<float>? dsConv = null;
            BatchNorm2d<float>? dsBn = null;
            if (hasDownsample)
            {
                dsConv = new Conv2d<float>(inChannels[i], outChannels[i], 1, stride: strides[i], bias: false);
                dsBn = new BatchNorm2d<float>(outChannels[i]);
            }

            ResNet18.LoadConv(conv1, tensors[$"{stagePrefixes[i]}.layer.0.convolution.weight"].Data,
                tensors[$"{stagePrefixes[i]}.layer.0.convolution.weight"].Shape);
            ResNet18.LoadBn(bn1,
                tensors.TryGetValue($"{stagePrefixes[i]}.layer.0.normalization.weight", out var w1) ? w1.Data : null,
                tensors.TryGetValue($"{stagePrefixes[i]}.layer.0.normalization.bias", out var b1) ? b1.Data : null,
                tensors.TryGetValue($"{stagePrefixes[i]}.layer.0.normalization.running_mean", out var m1) ? m1.Data : null,
                tensors.TryGetValue($"{stagePrefixes[i]}.layer.0.normalization.running_var", out var v1) ? v1.Data : null);

            ResNet18.LoadConv(conv2, tensors[$"{stagePrefixes[i]}.layer.1.convolution.weight"].Data,
                tensors[$"{stagePrefixes[i]}.layer.1.convolution.weight"].Shape);
            ResNet18.LoadBn(bn2,
                tensors.TryGetValue($"{stagePrefixes[i]}.layer.1.normalization.weight", out var w2) ? w2.Data : null,
                tensors.TryGetValue($"{stagePrefixes[i]}.layer.1.normalization.bias", out var b2) ? b2.Data : null,
                tensors.TryGetValue($"{stagePrefixes[i]}.layer.1.normalization.running_mean", out var m2) ? m2.Data : null,
                tensors.TryGetValue($"{stagePrefixes[i]}.layer.1.normalization.running_var", out var v2) ? v2.Data : null);

            if (hasDownsample && dsConv != null && dsBn != null)
            {
                ResNet18.LoadConv(dsConv, tensors[$"{stagePrefixes[i]}.shortcut.convolution.weight"].Data,
                    tensors[$"{stagePrefixes[i]}.shortcut.convolution.weight"].Shape);
                ResNet18.LoadBn(dsBn,
                    tensors.TryGetValue($"{stagePrefixes[i]}.shortcut.normalization.weight", out var sw) ? sw.Data : null,
                    tensors.TryGetValue($"{stagePrefixes[i]}.shortcut.normalization.bias", out var sb) ? sb.Data : null,
                    tensors.TryGetValue($"{stagePrefixes[i]}.shortcut.normalization.running_mean", out var sm) ? sm.Data : null,
                    tensors.TryGetValue($"{stagePrefixes[i]}.shortcut.normalization.running_var", out var sv) ? sv.Data : null);
            }

            conv1.Eval(); bn1.Eval(); conv2.Eval(); bn2.Eval();
            dsConv?.Eval(); dsBn?.Eval();

            Console.WriteLine($"--- Stage {i / 2}, Block {i % 2} (conv1) ---");
            var cx = conv1.Forward(x);
            SaveDiag(diagDir, $"cs_stage{i}_conv1", cx);

            Console.WriteLine($"--- Stage {i / 2}, Block {i % 2} (bn1) ---");
            cx = bn1.Forward(cx);
            SaveDiag(diagDir, $"cs_stage{i}_bn1", cx);

            Console.WriteLine($"--- Stage {i / 2}, Block {i % 2} (relu1) ---");
            cx = ReverseGradOperations.Relu(cx);
            SaveDiag(diagDir, $"cs_stage{i}_relu1", cx);

            Console.WriteLine($"--- Stage {i / 2}, Block {i % 2} (conv2) ---");
            cx = conv2.Forward(cx);
            SaveDiag(diagDir, $"cs_stage{i}_conv2", cx);

            Console.WriteLine($"--- Stage {i / 2}, Block {i % 2} (bn2) ---");
            cx = bn2.Forward(cx);
            SaveDiag(diagDir, $"cs_stage{i}_bn2", cx);

            var residual = hasDownsample && dsConv != null && dsBn != null
                ? dsBn.Forward(dsConv.Forward(x))
                : x;

            Console.WriteLine($"--- Stage {i / 2}, Block {i % 2} (residual) ---");
            SaveDiag(diagDir, $"cs_stage{i}_residual", residual);

            cx = cx + residual;
            cx = ReverseGradOperations.Relu(cx);
            x = cx;

            Console.WriteLine($"--- After stage {i} ---");
            SaveDiag(diagDir, $"cs_step{5 + i}_stage{i / 2}{'a' + i % 2}", x);
            Console.WriteLine();
        }

        var avgPool = new AdaptiveAvgPool2d<float>(1);
        avgPool.Eval();
        x = avgPool.Forward(x);
        SaveDiag(diagDir, "cs_step9_avgpool", x);

        int n = x.Shape[0], c = x.Shape[1];
        x.Reshape(n, c);
        SaveDiag(diagDir, "cs_step9b_flattened", x);

        var fc = new Linear<float>(512, 1000, bias: true);
        ResNet18.LoadLinear(fc,
            tensors["classifier.1.weight"].Data,
            tensors["classifier.1.weight"].Shape,
            tensors.TryGetValue("classifier.1.bias", out var bias) ? bias.Data : null);
        fc.Eval();
        x = fc.Forward(x);
        SaveDiag(diagDir, "cs_step10_logits", x);
    }

    internal static void RunMobileNetV2Diag(
        Dictionary<string, (float[] Data, int[] Shape)> tensors,
        ReverseGradTensor<float> input,
        string diagDir)
    {
        Console.WriteLine("=== MobileNetV2 Step-by-Step Diagnostics ===");
        Console.WriteLine();

        var model = MobileNetV2.LoadWeights(tensors);
        var x = model.Forward(input);
        SaveDiag(diagDir, "cs_final_logits", x);
    }

    internal static void PrintTopK(Nivara.AutoDiff.ReverseGradTensor<float> output, int k = 5)
    {
        int numClasses = output.Shape[^1];
        k = Math.Min(k, numClasses);
        var scores = new float[numClasses];
        output.Data.TryGetSpan(out var outSpan);
        if (!outSpan.IsEmpty)
            outSpan.CopyTo(scores);

        var topIndices = Enumerable.Range(0, numClasses)
            .OrderByDescending(i => scores[i])
            .Take(k)
            .ToArray();

        Console.WriteLine($"Top-{k} predictions:");
        for (int i = 0; i < k; i++)
        {
            int idx = topIndices[i];
            Console.WriteLine($"  #{i + 1}: class {idx,5}  score={scores[idx]:F6}");
        }
    }

    static int RunMiniLMInference(Dictionary<string, (float[] Data, int[] Shape)> tensors)
    {
        Console.WriteLine("=== MiniLM Inference ===");
        Console.WriteLine($"Device: CPU (.NET {Environment.Version})");
        Console.WriteLine();

        var config = BertConfig.FromJson(File.ReadAllText(Path.Combine("samples", "data", "minilm", "config.json")));

        var buildSw = Stopwatch.StartNew();
        var model = MiniLMDistilled<float>.LoadWeights(tensors, config);
        buildSw.Stop();
        Console.WriteLine($"Model build: {buildSw.ElapsedMilliseconds} ms");

        int totalParams = tensors.Values.Sum(t => t.Data.Length);
        Console.WriteLine($"Parameters: {totalParams:N0}");
        Console.WriteLine();

        var tokenizer = MiniLMTokenizer.Load(Path.Combine("samples", "data", "minilm", "vocab.txt"));
        string text = "This is a test sentence.";
        var (input, mask) = MiniLMTokenizer.TokenizeWithMask(tokenizer, text, maxLen: 128);

        Console.WriteLine($"Input text: \"{text}\"");
        var inputData = new float[input.Length];
        input.Data.TryGetSpan(out var inSpan);
        if (!inSpan.IsEmpty) inSpan.CopyTo(inputData);
        Console.WriteLine($"Input tokens (first 10): [{string.Join(", ", inputData.Take(10).Select(x => (int)x))}] (seqLen={input.Length})");

        model.Eval();
        var fwdSw = Stopwatch.StartNew();
        var output = mask != null ? model.ForwardWithMask(input, mask) : model.Forward(input);
        fwdSw.Stop();

        var outputData = new float[output.Length];
        output.Data.TryGetSpan(out var outSpan);
        if (!outSpan.IsEmpty) outSpan.CopyTo(outputData);

        Console.WriteLine($"Forward: {fwdSw.ElapsedMilliseconds} ms");
        Console.WriteLine($"Output shape: [{output.Shape[^1]}]");
        Console.WriteLine($"Output stats: min={TensorPrimitives.Min(outputData.AsSpan()):F6}, max={TensorPrimitives.Max(outputData.AsSpan()):F6}, mean={TensorPrimitives.Average(outputData.AsSpan()):F6}");
        Console.Write("Output[:10]: [");
        for (int i = 0; i < Math.Min(10, outputData.Length); i++)
        {
            Console.Write($"{outputData[i]:F6}");
            if (i < Math.Min(10, outputData.Length) - 1) Console.Write(", ");
        }
        Console.WriteLine("]");

        float norm = TensorPrimitives.Norm(outputData.AsSpan());
        Console.WriteLine($"L2 norm: {norm:F6} (should be ~1.0 for normalized embeddings)");
        Console.WriteLine();

        return 0;
    }

    internal static int RunMiniLMCompare(Dictionary<string, (float[] Data, int[] Shape)> tensors)
    {
        Console.WriteLine("=== MiniLM Compare ===");
        Console.WriteLine($"Device: CPU (.NET {Environment.Version})");
        Console.WriteLine();

        var config = BertConfig.FromJson(File.ReadAllText(Path.Combine("samples", "data", "minilm", "config.json")));

        var buildSw = Stopwatch.StartNew();
        var model = MiniLMDistilled<float>.LoadWeights(tensors, config);
        buildSw.Stop();
        Console.WriteLine($"Model build: {buildSw.ElapsedMilliseconds} ms");

        int totalParams = tensors.Values.Sum(t => t.Data.Length);
        Console.WriteLine($"Parameters: {totalParams:N0}");
        Console.WriteLine();

        var tokenizer = MiniLMTokenizer.Load(Path.Combine("samples", "data", "minilm", "vocab.txt"));

        var sentences = new[]
        {
            "This is a cat.",
            "This is a dog.",
            "I love programming.",
            "The weather is nice today.",
            "I love coding."
        };

        Console.WriteLine($"Sentences ({sentences.Length}):");
        for (int i = 0; i < sentences.Length; i++)
            Console.WriteLine($"  [{i}] {sentences[i]}");
        Console.WriteLine();

        model.Eval();

        var embeddings = new float[sentences.Length][];
        var fwdSw = Stopwatch.StartNew();
        for (int s = 0; s < sentences.Length; s++)
        {
            var (input, mask) = MiniLMTokenizer.TokenizeWithMask(tokenizer, sentences[s], maxLen: 128);
            var output = mask != null ? model.ForwardWithMask(input, mask) : model.Forward(input);
            var outputData = new float[output.Length];
            output.Data.TryGetSpan(out var outSpan);
            if (!outSpan.IsEmpty) outSpan.CopyTo(outputData);
            embeddings[s] = outputData;
        }
        fwdSw.Stop();

        double avgMs = fwdSw.ElapsedMilliseconds / (double)sentences.Length;
        Console.WriteLine($"Forward total: {fwdSw.ElapsedMilliseconds} ms across {sentences.Length} sentences ({avgMs:F1} ms/sentence)");
        Console.WriteLine();

        for (int i = 0; i < sentences.Length; i++)
        {
            var emb = embeddings[i];
            float norm = TensorPrimitives.Norm(emb.AsSpan());

            Console.WriteLine($"[{i}] {sentences[i]}");
            Console.Write($"    first 10: [");
            for (int j = 0; j < Math.Min(10, emb.Length); j++)
            {
                Console.Write($"{emb[j]:F6}");
                if (j < Math.Min(10, emb.Length) - 1) Console.Write(", ");
            }
            Console.WriteLine("]");
            Console.WriteLine($"    stats: min={TensorPrimitives.Min(emb.AsSpan()):F6}, max={TensorPrimitives.Max(emb.AsSpan()):F6}, mean={TensorPrimitives.Average(emb.AsSpan()):F6}, L2 norm={norm:F6}");
            Console.WriteLine();
        }

        Console.WriteLine("Cosine Similarity Matrix:");
        Console.Write("       ");
        for (int i = 0; i < sentences.Length; i++)
            Console.Write($"  [{i}]   ");
        Console.WriteLine();
        for (int i = 0; i < sentences.Length; i++)
        {
            Console.Write($"  [{i}]  ");
            for (int j = 0; j < sentences.Length; j++)
            {
                float sim = TensorPrimitives.CosineSimilarity(embeddings[i].AsSpan(), embeddings[j].AsSpan());
                Console.Write($"{sim,7:F4} ");
            }
            Console.WriteLine();
        }
        Console.WriteLine();

        var savePath = Path.Combine("samples", "data", "compare_minilm_embeddings_cs.bin");
        using (var fs = File.Create(savePath))
        {
            int totalFloats = embeddings.Length * embeddings[0].Length;
            byte[] raw = new byte[totalFloats * 4];
            int offset = 0;
            for (int i = 0; i < embeddings.Length; i++)
            {
                Buffer.BlockCopy(embeddings[i], 0, raw, offset, embeddings[i].Length * 4);
                offset += embeddings[i].Length * 4;
            }
            fs.Write(raw);
        }
        Console.WriteLine($"Saved embeddings to {savePath}");

        return 0;
    }

    /// <summary>Creates a backend's encoder runner together with the device object whose lifetime
    /// it borrows, so the BERT-family entry points below are written once against
    /// <see cref="Nivara.AI.IBertEncoderRunner"/> and pick ILGPU or Silk at construction. <c>naming</c> selects
    /// the checkpoint's weight-key style (MiniLM's BERT-style keys, DistilBERT's <c>distilbert.*</c>),
    /// so the same opener serves every BERT-family model.</summary>
    delegate BertEncoderBackend OpenEncoder<TWeight>(BertConfig config, Dictionary<string, (TWeight[] Data, int[] Shape)> tensors, BertGpuNaming naming)
        where TWeight : struct, IFloatingPointIeee754<TWeight>;

    /// <summary>
    /// An <see cref="Nivara.AI.IBertEncoderRunner"/> plus the device it borrows. Disposal is runner-then-device
    /// because the runner releases its buffers through the device.
    /// </summary>
    sealed class BertEncoderBackend : IDisposable
    {
        readonly IDisposable device;

        public Nivara.AI.IBertEncoderRunner Runner { get; }

        public BertEncoderBackend(IDisposable device, Nivara.AI.IBertEncoderRunner runner)
        {
            this.device = device;
            Runner = runner;
        }

        public void Dispose()
        {
            Runner.Dispose();
            device.Dispose();
        }
    }

    static BertEncoderBackend OpenSilkEncoder<TWeight>(BertConfig config, Dictionary<string, (TWeight[] Data, int[] Shape)> tensors, BertGpuNaming naming)
        where TWeight : struct, IFloatingPointIeee754<TWeight>
    {
        var runtime = new Nivara.Silk.SilkRuntime();
        try
        {
            Nivara.AI.IBertEncoderRunner runner = tensors switch
            {
                Dictionary<string, (float[] Data, int[] Shape)> f32 => new Nivara.Silk.SilkBertEncoderRunner(runtime, config, f32, naming),
                Dictionary<string, (BFloat16[] Data, int[] Shape)> bf16 => new Nivara.Silk.SilkBertEncoderRunner(runtime, config, bf16, naming),
                Dictionary<string, (Half[] Data, int[] Shape)> fp16 => new Nivara.Silk.SilkBertEncoderRunner(runtime, config, fp16, naming),
                _ => throw new NotSupportedException($"No Silk BERT encoder runner for weight type {typeof(TWeight).Name}.")
            };
            return new BertEncoderBackend(runtime, runner);
        }
        catch
        {
            runtime.Dispose();
            throw;
        }
    }

    static BertEncoderBackend OpenSilkEncoder(BertConfig config, Dictionary<string, (float[] Data, int[] Shape)> tensors, BertGpuNaming naming)
        => OpenSilkEncoder<float>(config, tensors, naming);

    static BertEncoderBackend OpenSilkEncoderBf16(BertConfig config, Dictionary<string, (BFloat16[] Data, int[] Shape)> tensors, BertGpuNaming naming)
        => OpenSilkEncoder<BFloat16>(config, tensors, naming);

    static BertEncoderBackend OpenSilkEncoderFp16(BertConfig config, Dictionary<string, (Half[] Data, int[] Shape)> tensors, BertGpuNaming naming)
        => OpenSilkEncoder<Half>(config, tensors, naming);

    static int RunMiniLmSilkInferenceBf16(Dictionary<string, (BFloat16[] Data, int[] Shape)> tensors)
    {
        Console.WriteLine("=== MiniLM Silk Inference ===");

        var config = BertConfig.FromJson(File.ReadAllText(Path.Combine("samples", "data", "minilm", "config.json")));
        var buildSw = Stopwatch.StartNew();
        using var session = OpenSilkEncoderBf16(config, tensors, BertGpuNaming.Bert);
        buildSw.Stop();
        var runner = session.Runner;

        Console.WriteLine($"Device: {runner.DeviceDescription}");
        Console.WriteLine();
        Console.WriteLine($"Config: dim={config.HiddenSize}, layers={config.NumHiddenLayers}, heads={config.NumAttentionHeads}, intermediate={config.IntermediateSize}");
        Console.WriteLine($"Model build (upload + JIT): {buildSw.ElapsedMilliseconds} ms");

        int totalParams = tensors.Values.Sum(t => t.Data.Length);
        Console.WriteLine($"Parameters: {totalParams:N0}");
        Console.WriteLine($"Weights: {totalParams * 2.0 / (1024.0 * 1024.0):F1} MB");
        Console.WriteLine();

        var tokenizer = MiniLMTokenizer.Load(Path.Combine("samples", "data", "minilm", "vocab.txt"));
        string text = "This is a test sentence.";
        var (tokenIds, attnMask, _) = MiniLMTokenizer.Encode(tokenizer, text, maxLen: 128);
        var intIds = Array.ConvertAll(tokenIds, x => (int)x);

        Console.WriteLine($"Input text: \"{text}\"");
        Console.WriteLine($"Input tokens (first 10): [{string.Join(", ", intIds.Take(10))}] (seqLen={intIds.Length})");
        Console.WriteLine();

        var fwdSw = Stopwatch.StartNew();
        var result = runner.Forward(intIds, attnMask, 1, intIds.Length);
        fwdSw.Stop();

        var embedding = MiniLmClsEmbeddings(result.Hidden, 1, intIds.Length, config.HiddenSize)[0];
        Console.WriteLine($"Forward: {fwdSw.ElapsedMilliseconds} ms");
        Console.WriteLine($"Output shape: [{config.HiddenSize}]");
        Console.WriteLine($"Output stats: min={TensorPrimitives.Min(embedding.AsSpan()):F6}, max={TensorPrimitives.Max(embedding.AsSpan()):F6}, mean={TensorPrimitives.Average(embedding.AsSpan()):F6}");
        Console.Write("Output[:10]: [");
        for (int i = 0; i < Math.Min(10, embedding.Length); i++)
        {
            Console.Write($"{embedding[i]:F6}");
            if (i < Math.Min(10, embedding.Length) - 1) Console.Write(", ");
        }
        Console.WriteLine("]");
        float norm = TensorPrimitives.Norm(embedding.AsSpan());
        Console.WriteLine($"L2 norm: {norm:F6} (should be ~1.0 for normalized embeddings)");
        Console.WriteLine();

        return 0;
    }

    static int RunMiniLmSilkInferenceFp16(Dictionary<string, (Half[] Data, int[] Shape)> tensors)
    {
        Console.WriteLine("=== MiniLM Silk Inference ===");

        var config = BertConfig.FromJson(File.ReadAllText(Path.Combine("samples", "data", "minilm", "config.json")));
        var buildSw = Stopwatch.StartNew();
        using var session = OpenSilkEncoderFp16(config, tensors, BertGpuNaming.Bert);
        buildSw.Stop();
        var runner = session.Runner;

        Console.WriteLine($"Device: {runner.DeviceDescription}");
        Console.WriteLine();
        Console.WriteLine($"Config: dim={config.HiddenSize}, layers={config.NumHiddenLayers}, heads={config.NumAttentionHeads}, intermediate={config.IntermediateSize}");
        Console.WriteLine($"Model build (upload + JIT): {buildSw.ElapsedMilliseconds} ms");

        int totalParams = tensors.Values.Sum(t => t.Data.Length);
        Console.WriteLine($"Parameters: {totalParams:N0}");
        Console.WriteLine($"Weights: {totalParams * 2.0 / (1024.0 * 1024.0):F1} MB");
        Console.WriteLine();

        var tokenizer = MiniLMTokenizer.Load(Path.Combine("samples", "data", "minilm", "vocab.txt"));
        string text = "This is a test sentence.";
        var (tokenIds, attnMask, _) = MiniLMTokenizer.Encode(tokenizer, text, maxLen: 128);
        var intIds = Array.ConvertAll(tokenIds, x => (int)x);

        Console.WriteLine($"Input text: \"{text}\"");
        Console.WriteLine($"Input tokens (first 10): [{string.Join(", ", intIds.Take(10))}] (seqLen={intIds.Length})");
        Console.WriteLine();

        var fwdSw = Stopwatch.StartNew();
        var result = runner.Forward(intIds, attnMask, 1, intIds.Length);
        fwdSw.Stop();

        var embedding = MiniLmClsEmbeddings(result.Hidden, 1, intIds.Length, config.HiddenSize)[0];
        Console.WriteLine($"Forward: {fwdSw.ElapsedMilliseconds} ms");
        Console.WriteLine($"Output shape: [{config.HiddenSize}]");
        Console.WriteLine($"Output stats: min={TensorPrimitives.Min(embedding.AsSpan()):F6}, max={TensorPrimitives.Max(embedding.AsSpan()):F6}, mean={TensorPrimitives.Average(embedding.AsSpan()):F6}");
        Console.Write("Output[:10]: [");
        for (int i = 0; i < Math.Min(10, embedding.Length); i++)
        {
            Console.Write($"{embedding[i]:F6}");
            if (i < Math.Min(10, embedding.Length) - 1) Console.Write(", ");
        }
        Console.WriteLine("]");
        float norm = TensorPrimitives.Norm(embedding.AsSpan());
        Console.WriteLine($"L2 norm: {norm:F6} (should be ~1.0 for normalized embeddings)");
        Console.WriteLine();

        return 0;
    }


    static int RunMiniLmSilkSimilarityBf16(Dictionary<string, (BFloat16[] Data, int[] Shape)> tensors)
    {
        Console.WriteLine("=== MiniLM Cosine Similarity Demo (Silk) ===");
        Console.WriteLine();

        string modelDir = Path.Combine("samples", "data", "minilm");
        var config = BertConfig.FromJson(File.ReadAllText(Path.Combine(modelDir, "config.json")));

        var buildSw = Stopwatch.StartNew();
        using var session = OpenSilkEncoderBf16(config, tensors, BertGpuNaming.Bert);
        buildSw.Stop();
        var runner = session.Runner;
        Console.WriteLine($"Device: {runner.DeviceDescription}");
        Console.WriteLine($"Model build (upload + JIT): {buildSw.ElapsedMilliseconds} ms");
        Console.WriteLine();

        var sentences = new[]
        {
            "This is a cat.",
            "This is a dog.",
            "I love programming.",
            "The weather is nice today.",
            "I love coding."
        };

        Console.WriteLine($"Sentences ({sentences.Length}):");
        for (int i = 0; i < sentences.Length; i++)
            Console.WriteLine($"  [{i}] {sentences[i]}");
        Console.WriteLine();

        var tokenizer = MiniLMTokenizer.Load(Path.Combine(modelDir, "vocab.txt"));
        var embeddings = new float[sentences.Length][];
        const int maxLen = 128;
        for (int s = 0; s < sentences.Length; s++)
        {
            var (tokenIds, attnMask, _) = MiniLMTokenizer.Encode(tokenizer, sentences[s], maxLen);
            var intIds = Array.ConvertAll(tokenIds, x => (int)x);
            var result = runner.Forward(intIds, attnMask, 1, intIds.Length);
            var hidden = result.Hidden;

            var cls = new float[config.HiddenSize];
            Array.Copy(hidden, 0, cls, 0, config.HiddenSize);

            float norm = 0f;
            foreach (var x in cls) norm += x * x;
            norm = MathF.Sqrt(norm);
            if (norm > 1e-12f)
            {
                float inv = 1f / norm;
                for (int i = 0; i < cls.Length; i++) cls[i] *= inv;
            }
            embeddings[s] = cls;
        }

        Console.WriteLine("Cosine Similarity Matrix:");
        Console.Write("       ");
        for (int i = 0; i < sentences.Length; i++)
            Console.Write($"  [{i}]   ");
        Console.WriteLine();

        for (int i = 0; i < sentences.Length; i++)
        {
            Console.Write($"  [{i}]  ");
            for (int j = 0; j < sentences.Length; j++)
            {
                float sim = TensorPrimitives.CosineSimilarity(embeddings[i].AsSpan(), embeddings[j].AsSpan());
                Console.Write($"{sim,7:F4} ");
            }
            Console.WriteLine();
        }
        Console.WriteLine();

        return 0;
    }

    static int RunMiniLmSilkSimilarityFp16(Dictionary<string, (Half[] Data, int[] Shape)> tensors)
    {
        Console.WriteLine("=== MiniLM Cosine Similarity Demo (Silk) ===");
        Console.WriteLine();

        string modelDir = Path.Combine("samples", "data", "minilm");
        var config = BertConfig.FromJson(File.ReadAllText(Path.Combine(modelDir, "config.json")));

        var buildSw = Stopwatch.StartNew();
        using var session = OpenSilkEncoderFp16(config, tensors, BertGpuNaming.Bert);
        buildSw.Stop();
        var runner = session.Runner;
        Console.WriteLine($"Device: {runner.DeviceDescription}");
        Console.WriteLine($"Model build (upload + JIT): {buildSw.ElapsedMilliseconds} ms");
        Console.WriteLine();

        var sentences = new[]
        {
            "This is a cat.",
            "This is a dog.",
            "I love programming.",
            "The weather is nice today.",
            "I love coding."
        };

        Console.WriteLine($"Sentences ({sentences.Length}):");
        for (int i = 0; i < sentences.Length; i++)
            Console.WriteLine($"  [{i}] {sentences[i]}");
        Console.WriteLine();

        var tokenizer = MiniLMTokenizer.Load(Path.Combine(modelDir, "vocab.txt"));
        var embeddings = new float[sentences.Length][];
        const int maxLen = 128;
        for (int s = 0; s < sentences.Length; s++)
        {
            var (tokenIds, attnMask, _) = MiniLMTokenizer.Encode(tokenizer, sentences[s], maxLen);
            var intIds = Array.ConvertAll(tokenIds, x => (int)x);
            var result = runner.Forward(intIds, attnMask, 1, intIds.Length);
            var hidden = result.Hidden;

            var cls = new float[config.HiddenSize];
            Array.Copy(hidden, 0, cls, 0, config.HiddenSize);

            float norm = 0f;
            foreach (var x in cls) norm += x * x;
            norm = MathF.Sqrt(norm);
            if (norm > 1e-12f)
            {
                float inv = 1f / norm;
                for (int i = 0; i < cls.Length; i++) cls[i] *= inv;
            }
            embeddings[s] = cls;
        }

        Console.WriteLine("Cosine Similarity Matrix:");
        Console.Write("       ");
        for (int i = 0; i < sentences.Length; i++)
            Console.Write($"  [{i}]   ");
        Console.WriteLine();

        for (int i = 0; i < sentences.Length; i++)
        {
            Console.Write($"  [{i}]  ");
            for (int j = 0; j < sentences.Length; j++)
            {
                float sim = TensorPrimitives.CosineSimilarity(embeddings[i].AsSpan(), embeddings[j].AsSpan());
                Console.Write($"{sim,7:F4} ");
            }
            Console.WriteLine();
        }
        Console.WriteLine();

        return 0;
    }


    static int RunDistilBertSilkInferenceBf16(Dictionary<string, (BFloat16[] Data, int[] Shape)> tensors)
    {
        Console.WriteLine("=== DistilBERT Silk Inference ===");

        var config = DistilBertConfig.FromJson(File.ReadAllText(Path.Combine("samples", "data", "distilbert", "config.json")));
        Console.WriteLine($"Config: dim={config.Dim}, layers={config.NLayers}, heads={config.NHeads}, hidden={config.HiddenDim}");

        var buildSw = Stopwatch.StartNew();
        using var session = OpenSilkEncoderBf16(config.ToBertConfig(), tensors, BertGpuNaming.DistilBert);
        buildSw.Stop();
        var runner = session.Runner;
        var tokenizer = MiniLMTokenizer.Load(Path.Combine("samples", "data", "distilbert", "vocab.txt"));
        Console.WriteLine($"Device: {runner.DeviceDescription}");
        Console.WriteLine($"Model build (upload + JIT): {buildSw.ElapsedMilliseconds} ms");

        int totalParams = tensors.Values.Sum(t => t.Data.Length);
        Console.WriteLine($"Parameters: {totalParams:N0}");
        Console.WriteLine($"Weights: {totalParams * 2.0 / (1024.0 * 1024.0):F1} MB");
        Console.WriteLine();

        string text = "This is a test sentence.";
        var (tokenIds, attnMask, _) = MiniLMTokenizer.Encode(tokenizer, text, maxLen: 128);
        var intIds = Array.ConvertAll(tokenIds, x => (int)x);

        Console.WriteLine($"Input: \"{text}\" (seqLen={intIds.Length})");
        Console.WriteLine();

        var fwdSw = Stopwatch.StartNew();
        var result = runner.Forward(intIds, attnMask, 1, intIds.Length);
        fwdSw.Stop();
        Console.WriteLine($"Silk forward: {fwdSw.ElapsedMilliseconds} ms");
        Console.WriteLine();

        return 0;
    }

    static int RunDistilBertSilkInferenceFp16(Dictionary<string, (Half[] Data, int[] Shape)> tensors)
    {
        Console.WriteLine("=== DistilBERT Silk Inference ===");

        var config = DistilBertConfig.FromJson(File.ReadAllText(Path.Combine("samples", "data", "distilbert", "config.json")));
        Console.WriteLine($"Config: dim={config.Dim}, layers={config.NLayers}, heads={config.NHeads}, hidden={config.HiddenDim}");

        var buildSw = Stopwatch.StartNew();
        using var session = OpenSilkEncoderFp16(config.ToBertConfig(), tensors, BertGpuNaming.DistilBert);
        buildSw.Stop();
        var runner = session.Runner;
        var tokenizer = MiniLMTokenizer.Load(Path.Combine("samples", "data", "distilbert", "vocab.txt"));
        Console.WriteLine($"Device: {runner.DeviceDescription}");
        Console.WriteLine($"Model build (upload + JIT): {buildSw.ElapsedMilliseconds} ms");

        int totalParams = tensors.Values.Sum(t => t.Data.Length);
        Console.WriteLine($"Parameters: {totalParams:N0}");
        Console.WriteLine($"Weights: {totalParams * 2.0 / (1024.0 * 1024.0):F1} MB");
        Console.WriteLine();

        string text = "This is a test sentence.";
        var (tokenIds, attnMask, _) = MiniLMTokenizer.Encode(tokenizer, text, maxLen: 128);
        var intIds = Array.ConvertAll(tokenIds, x => (int)x);

        Console.WriteLine($"Input: \"{text}\" (seqLen={intIds.Length})");
        Console.WriteLine();

        var fwdSw = Stopwatch.StartNew();
        var result = runner.Forward(intIds, attnMask, 1, intIds.Length);
        fwdSw.Stop();
        Console.WriteLine($"Silk forward: {fwdSw.ElapsedMilliseconds} ms");
        Console.WriteLine();

        return 0;
    }


    static int RunDistilBertSstSilkInferenceBf16(Dictionary<string, (BFloat16[] Data, int[] Shape)> tensors)
    {
        Console.WriteLine("=== DistilBERT SST-2 Silk Inference ===");

        string modelDir = Path.Combine("samples", "data", "distilbert_sst");
        var config = DistilBertConfig.FromJson(File.ReadAllText(Path.Combine(modelDir, "config.json")));
        Console.WriteLine($"Config: dim={config.Dim}, layers={config.NLayers}, heads={config.NHeads}, hidden={config.HiddenDim}");

        var buildSw = Stopwatch.StartNew();
        using var session = OpenSilkEncoderBf16(config.ToBertConfig(), tensors, BertGpuNaming.DistilBert);
        buildSw.Stop();
        var runner = session.Runner;
        var tokenizer = DistilBertSst.LoadTokenizer(modelDir);
        Console.WriteLine($"Device: {runner.DeviceDescription}");
        Console.WriteLine($"Model build (upload + JIT): {buildSw.ElapsedMilliseconds} ms");

        int totalParams = tensors.Values.Sum(t => t.Data.Length);
        Console.WriteLine($"Parameters: {totalParams:N0}");
        Console.WriteLine($"Weights: {totalParams * 2.0 / (1024.0 * 1024.0):F1} MB");
        Console.WriteLine();

        for (int i = 0; i < DistilBertSst.CompareSentences.Length; i++)
        {
            var (tokenIds, attnMask, _) = MiniLMTokenizer.Encode(tokenizer, DistilBertSst.CompareSentences[i], maxLen: 128);
            var intIds = Array.ConvertAll(tokenIds, x => (int)x);
            var sw = Stopwatch.StartNew();
            var result = runner.Forward(intIds, attnMask, 1, intIds.Length);
            sw.Stop();
            var logits = result.Logits!;
            var (argMax, probs) = DistilBertSst.Softmax(logits.AsSpan());
            Console.WriteLine($"  [{i}] {DistilBertSst.Label(argMax),-8} {probs[argMax] * 100,5:F1}%   logits=[{logits[0]:F3}, {logits[1]:F3}]  {sw.ElapsedMilliseconds} ms");
        }
        Console.WriteLine();

        return 0;
    }

    static int RunDistilBertSstSilkInferenceFp16(Dictionary<string, (Half[] Data, int[] Shape)> tensors)
    {
        Console.WriteLine("=== DistilBERT SST-2 Silk Inference ===");

        string modelDir = Path.Combine("samples", "data", "distilbert_sst");
        var config = DistilBertConfig.FromJson(File.ReadAllText(Path.Combine(modelDir, "config.json")));
        Console.WriteLine($"Config: dim={config.Dim}, layers={config.NLayers}, heads={config.NHeads}, hidden={config.HiddenDim}");

        var buildSw = Stopwatch.StartNew();
        using var session = OpenSilkEncoderFp16(config.ToBertConfig(), tensors, BertGpuNaming.DistilBert);
        buildSw.Stop();
        var runner = session.Runner;
        var tokenizer = DistilBertSst.LoadTokenizer(modelDir);
        Console.WriteLine($"Device: {runner.DeviceDescription}");
        Console.WriteLine($"Model build (upload + JIT): {buildSw.ElapsedMilliseconds} ms");

        int totalParams = tensors.Values.Sum(t => t.Data.Length);
        Console.WriteLine($"Parameters: {totalParams:N0}");
        Console.WriteLine($"Weights: {totalParams * 2.0 / (1024.0 * 1024.0):F1} MB");
        Console.WriteLine();

        for (int i = 0; i < DistilBertSst.CompareSentences.Length; i++)
        {
            var (tokenIds, attnMask, _) = MiniLMTokenizer.Encode(tokenizer, DistilBertSst.CompareSentences[i], maxLen: 128);
            var intIds = Array.ConvertAll(tokenIds, x => (int)x);
            var sw = Stopwatch.StartNew();
            var result = runner.Forward(intIds, attnMask, 1, intIds.Length);
            sw.Stop();
            var logits = result.Logits!;
            var (argMax, probs) = DistilBertSst.Softmax(logits.AsSpan());
            Console.WriteLine($"  [{i}] {DistilBertSst.Label(argMax),-8} {probs[argMax] * 100,5:F1}%   logits=[{logits[0]:F3}, {logits[1]:F3}]  {sw.ElapsedMilliseconds} ms");
        }
        Console.WriteLine();

        return 0;
    }


    static int RunDistilBertSstSilkPredictBf16(Dictionary<string, (BFloat16[] Data, int[] Shape)> tensors)
    {
        Console.WriteLine("=== DistilBERT SST-2 Interactive Sentiment (Silk) ===");

        string modelDir = Path.Combine("samples", "data", "distilbert_sst");
        var config = DistilBertConfig.FromJson(File.ReadAllText(Path.Combine(modelDir, "config.json")));

        var buildSw = Stopwatch.StartNew();
        using var session = OpenSilkEncoderBf16(config.ToBertConfig(), tensors, BertGpuNaming.DistilBert);
        buildSw.Stop();
        var runner = session.Runner;
        var tokenizer = DistilBertSst.LoadTokenizer(modelDir);

        Console.WriteLine($"Device: {runner.DeviceDescription}");
        Console.WriteLine($"Model build (upload + JIT): {buildSw.ElapsedMilliseconds} ms");
        Console.WriteLine();
        Console.WriteLine("Type a movie review and press Enter (or 'quit' to exit).\n");

        string? line;
        while ((line = Console.ReadLine()) != null)
        {
            line = line.Trim();
            if (string.IsNullOrEmpty(line) || line.Equals("quit", StringComparison.OrdinalIgnoreCase))
                break;

            var (tokenIds, attnMask, _) = MiniLMTokenizer.Encode(tokenizer, line, maxLen: 128);
            var intIds = Array.ConvertAll(tokenIds, x => (int)x);

            var sw = Stopwatch.StartNew();
            var result = runner.Forward(intIds, attnMask, 1, intIds.Length);
            sw.Stop();

            var logits = result.Logits ?? Array.Empty<float>();
            var (argMax, probs) = DistilBertSst.Softmax(logits.AsSpan());
            Console.WriteLine($"  Sentiment: {DistilBertSst.Label(argMax)} ({probs[argMax] * 100:F1}%)  [{sw.ElapsedMilliseconds} ms]");
        }

        return 0;
    }

    static int RunDistilBertSstSilkPredictFp16(Dictionary<string, (Half[] Data, int[] Shape)> tensors)
    {
        Console.WriteLine("=== DistilBERT SST-2 Interactive Sentiment (Silk) ===");

        string modelDir = Path.Combine("samples", "data", "distilbert_sst");
        var config = DistilBertConfig.FromJson(File.ReadAllText(Path.Combine(modelDir, "config.json")));

        var buildSw = Stopwatch.StartNew();
        using var session = OpenSilkEncoderFp16(config.ToBertConfig(), tensors, BertGpuNaming.DistilBert);
        buildSw.Stop();
        var runner = session.Runner;
        var tokenizer = DistilBertSst.LoadTokenizer(modelDir);

        Console.WriteLine($"Device: {runner.DeviceDescription}");
        Console.WriteLine($"Model build (upload + JIT): {buildSw.ElapsedMilliseconds} ms");
        Console.WriteLine();
        Console.WriteLine("Type a movie review and press Enter (or 'quit' to exit).\n");

        string? line;
        while ((line = Console.ReadLine()) != null)
        {
            line = line.Trim();
            if (string.IsNullOrEmpty(line) || line.Equals("quit", StringComparison.OrdinalIgnoreCase))
                break;

            var (tokenIds, attnMask, _) = MiniLMTokenizer.Encode(tokenizer, line, maxLen: 128);
            var intIds = Array.ConvertAll(tokenIds, x => (int)x);

            var sw = Stopwatch.StartNew();
            var result = runner.Forward(intIds, attnMask, 1, intIds.Length);
            sw.Stop();

            var logits = result.Logits ?? Array.Empty<float>();
            var (argMax, probs) = DistilBertSst.Softmax(logits.AsSpan());
            Console.WriteLine($"  Sentiment: {DistilBertSst.Label(argMax)} ({probs[argMax] * 100:F1}%)  [{sw.ElapsedMilliseconds} ms]");
        }

        return 0;
    }


    static Dictionary<string, (float[] Data, int[] Shape)> WidenBFloat16Tensors(
        Dictionary<string, (BFloat16[] Data, int[] Shape)> src)
    {
        var result = new Dictionary<string, (float[] Data, int[] Shape)>(src.Count);
        foreach (var kv in src)
        {
            var data = kv.Value.Data;
            var u = System.Runtime.InteropServices.MemoryMarshal.Cast<BFloat16, ushort>(data.AsSpan());
            var dst = new float[data.Length];
            for (int i = 0; i < data.Length; i++)
                dst[i] = BitConverter.UInt32BitsToSingle((uint)u[i] << 16);
            result[kv.Key] = (dst, kv.Value.Shape);
        }
        return result;
    }

    static Dictionary<string, (BFloat16[] Data, int[] Shape)> ToBFloat16VisionTensors(
        Dictionary<string, (float[] Data, int[] Shape)> src)
        => VisionTensorConversion.ToBFloat16(src);

    static Dictionary<string, (Half[] Data, int[] Shape)> ToHalfVisionTensors(
        Dictionary<string, (float[] Data, int[] Shape)> src)
        => VisionTensorConversion.ToHalf(src);

    static Dictionary<string, (float[] Data, int[] Shape)> WidenHalfTensors(
        Dictionary<string, (Half[] Data, int[] Shape)> src)
    {
        var result = new Dictionary<string, (float[] Data, int[] Shape)>(src.Count);
        foreach (var kv in src)
        {
            var data = kv.Value.Data;
            var dst = new float[data.Length];
            for (int i = 0; i < data.Length; i++)
                dst[i] = (float)data[i];
            result[kv.Key] = (dst, kv.Value.Shape);
        }
        return result;
    }

    // MiniLM's GPU entry points go through Silk only (hand-authored OpenCL stack).

    static int RunMiniLmSilkSimilarity(Dictionary<string, (float[] Data, int[] Shape)> tensors)
    {
        Console.WriteLine("=== MiniLM Cosine Similarity Demo (Silk) ===");
        Console.WriteLine();

        string modelDir = Path.Combine("samples", "data", "minilm");
        var config = BertConfig.FromJson(File.ReadAllText(Path.Combine(modelDir, "config.json")));

        var buildSw = Stopwatch.StartNew();
        using var session = OpenSilkEncoder(config, tensors, BertGpuNaming.Bert);
        buildSw.Stop();
        var runner = session.Runner;
        Console.WriteLine($"Device: {runner.DeviceDescription}");
        Console.WriteLine($"Model build (upload + JIT): {buildSw.ElapsedMilliseconds} ms");
        Console.WriteLine();

        var sentences = new[]
        {
            "This is a cat.",
            "This is a dog.",
            "I love programming.",
            "The weather is nice today.",
            "I love coding."
        };

        Console.WriteLine($"Sentences ({sentences.Length}):");
        for (int i = 0; i < sentences.Length; i++)
            Console.WriteLine($"  [{i}] {sentences[i]}");
        Console.WriteLine();

        var tokenizer = MiniLMTokenizer.Load(Path.Combine(modelDir, "vocab.txt"));
        var embeddings = new float[sentences.Length][];
        const int maxLen = 128;
        for (int s = 0; s < sentences.Length; s++)
        {
            var (tokenIds, attnMask, _) = MiniLMTokenizer.Encode(tokenizer, sentences[s], maxLen);
            var intIds = Array.ConvertAll(tokenIds, x => (int)x);
            var result = runner.Forward(intIds, attnMask, 1, intIds.Length);
            var hidden = result.Hidden;

            var cls = new float[config.HiddenSize];
            Array.Copy(hidden, 0, cls, 0, config.HiddenSize);

            float norm = 0f;
            foreach (var x in cls) norm += x * x;
            norm = MathF.Sqrt(norm);
            if (norm > 1e-12f)
            {
                float inv = 1f / norm;
                for (int i = 0; i < cls.Length; i++) cls[i] *= inv;
            }
            embeddings[s] = cls;
        }

        Console.WriteLine("Cosine Similarity Matrix:");
        Console.Write("       ");
        for (int i = 0; i < sentences.Length; i++)
            Console.Write($"  [{i}]   ");
        Console.WriteLine();

        for (int i = 0; i < sentences.Length; i++)
        {
            Console.Write($"  [{i}]  ");
            for (int j = 0; j < sentences.Length; j++)
            {
                float sim = TensorPrimitives.CosineSimilarity(embeddings[i].AsSpan(), embeddings[j].AsSpan());
                Console.Write($"{sim,7:F4} ");
            }
            Console.WriteLine();
        }
        Console.WriteLine();

        return 0;
    }

    static int RunMiniLmSilkInference(Dictionary<string, (float[] Data, int[] Shape)> tensors)
        => RunMiniLmInference("Silk", OpenSilkEncoder, tensors);

    static int RunMiniLmInference(string backend, OpenEncoder<float> open, Dictionary<string, (float[] Data, int[] Shape)> tensors)
    {
        Console.WriteLine($"=== MiniLM {backend} Inference ===");

        var config = BertConfig.FromJson(File.ReadAllText(Path.Combine("samples", "data", "minilm", "config.json")));
        var buildSw = Stopwatch.StartNew();
        using var session = open(config, tensors, BertGpuNaming.Bert);
        buildSw.Stop();
        var runner = session.Runner;

        Console.WriteLine($"Device: {runner.DeviceDescription}");
        Console.WriteLine();
        Console.WriteLine($"Config: dim={config.HiddenSize}, layers={config.NumHiddenLayers}, heads={config.NumAttentionHeads}, intermediate={config.IntermediateSize}");
        Console.WriteLine($"Model build (upload + JIT): {buildSw.ElapsedMilliseconds} ms");

        int totalParams = tensors.Values.Sum(t => t.Data.Length);
        Console.WriteLine($"Parameters: {totalParams:N0}");
        Console.WriteLine($"Weights: {totalParams * 4.0 / (1024.0 * 1024.0):F1} MB");
        Console.WriteLine();

        var tokenizer = MiniLMTokenizer.Load(Path.Combine("samples", "data", "minilm", "vocab.txt"));
        string text = "This is a test sentence.";
        var (tokenIds, attnMask, _) = MiniLMTokenizer.Encode(tokenizer, text, maxLen: 128);
        var intIds = Array.ConvertAll(tokenIds, x => (int)x);

        Console.WriteLine($"Input text: \"{text}\"");
        Console.WriteLine($"Input tokens (first 10): [{string.Join(", ", intIds.Take(10))}] (seqLen={intIds.Length})");
        Console.WriteLine();

        var fwdSw = Stopwatch.StartNew();
        var result = runner.Forward(intIds, attnMask, 1, intIds.Length);
        fwdSw.Stop();

        var embedding = MiniLmClsEmbeddings(result.Hidden, 1, intIds.Length, config.HiddenSize)[0];
        Console.WriteLine($"Forward: {fwdSw.ElapsedMilliseconds} ms");
        Console.WriteLine($"Output shape: [{config.HiddenSize}]");
        Console.WriteLine($"Output stats: min={TensorPrimitives.Min(embedding.AsSpan()):F6}, max={TensorPrimitives.Max(embedding.AsSpan()):F6}, mean={TensorPrimitives.Average(embedding.AsSpan()):F6}");
        Console.Write("Output[:10]: [");
        for (int i = 0; i < Math.Min(10, embedding.Length); i++)
        {
            Console.Write($"{embedding[i]:F6}");
            if (i < Math.Min(10, embedding.Length) - 1) Console.Write(", ");
        }
        Console.WriteLine("]");
        float norm = TensorPrimitives.Norm(embedding.AsSpan());
        Console.WriteLine($"L2 norm: {norm:F6} (should be ~1.0 for normalized embeddings)");
        Console.WriteLine();

        return 0;
    }

    static int BenchmarkMiniLmSilk(Dictionary<string, (float[] Data, int[] Shape)> tensors, int warmup = 3, int iters = 10)
        => BenchmarkMiniLm<float>("Silk", OpenSilkEncoder, tensors, "F32", warmup, iters);

    static int BenchmarkMiniLmSilkBf16(Dictionary<string, (BFloat16[] Data, int[] Shape)> tensors, int warmup = 3, int iters = 10)
        => BenchmarkMiniLm<BFloat16>("Silk", OpenSilkEncoderBf16, tensors, "BF16", warmup, iters);

    static int BenchmarkMiniLmSilkFp16(Dictionary<string, (Half[] Data, int[] Shape)> tensors, int warmup = 3, int iters = 10)
        => BenchmarkMiniLm<Half>("Silk", OpenSilkEncoderFp16, tensors, "FP16", warmup, iters);

    static int BenchmarkMiniLm<TWeight>(string backend, OpenEncoder<TWeight> open, Dictionary<string, (TWeight[] Data, int[] Shape)> tensors, string precision, int warmup = 3, int iters = 10)
        where TWeight : struct, IFloatingPointIeee754<TWeight>
    {
        Console.WriteLine($"=== MiniLM {backend} Benchmark ({precision}) ===");

        var config = BertConfig.FromJson(File.ReadAllText(Path.Combine("samples", "data", "minilm", "config.json")));
        var buildSw = Stopwatch.StartNew();
        using var session = open(config, tensors, BertGpuNaming.Bert);
        buildSw.Stop();
        var runner = session.Runner;

        Console.WriteLine($"Device: {runner.DeviceDescription}");
        Console.WriteLine();
        Console.WriteLine($"Model build: {buildSw.ElapsedMilliseconds} ms");

        int totalParams = tensors.Values.Sum(t => t.Data.Length);
        Console.WriteLine($"Parameters: {totalParams:N0}");
        Console.WriteLine($"Weights: {totalParams * (double)Unsafe.SizeOf<TWeight>() / (1024.0 * 1024.0):F1} MB ({precision})");
        Console.WriteLine();

        var tokenizer = MiniLMTokenizer.Load(Path.Combine("samples", "data", "minilm", "vocab.txt"));
        string text = "This is a long test sentence that will be tokenized to demonstrate the performance of the MiniLM model inference across multiple tokens for benchmarking purposes.";
        var (tokenIds, attnMask, _) = MiniLMTokenizer.Encode(tokenizer, text, maxLen: 128);
        var intIds = Array.ConvertAll(tokenIds, x => (int)x);

        Console.WriteLine($"Input text length: {text.Split(' ').Length} words");
        Console.WriteLine($"Input tokens: {intIds.Length}");
        Console.WriteLine();

        if (runner is Nivara.Silk.SilkBertEncoderRunner silkRunner)
        {
            Console.WriteLine("Pooled CLS path (ForwardClsPooled, downloads batch*hiddenDim):");
            ReportGpuTiming(() => silkRunner.ForwardClsPooled(intIds, attnMask, 1, intIds.Length), warmup, iters);
            Console.WriteLine("Full hidden path (Forward, downloads batch*seqLen*hiddenDim):");
            ReportGpuTiming(() => runner.Forward(intIds, attnMask, 1, intIds.Length), warmup, iters);
            var pooled = silkRunner.ForwardClsPooled(intIds, attnMask, 1, intIds.Length);
            float rawNorm = TensorPrimitives.Norm(pooled.AsSpan());
            if (rawNorm > 1e-12f)
            {
                float inv = 1f / rawNorm;
                for (int i = 0; i < pooled.Length; i++) pooled[i] *= inv;
            }
            float norm = TensorPrimitives.Norm(pooled.AsSpan());
            Console.WriteLine($"Last pass CLS embedding L2 norm: {norm:F6} (raw {rawNorm:F6})");
        }
        else
        {
            ReportGpuTiming(() => runner.Forward(intIds, attnMask, 1, intIds.Length), warmup, iters);

            var result = runner.Forward(intIds, attnMask, 1, intIds.Length);
            var embedding = MiniLmClsEmbeddings(result.Hidden, 1, intIds.Length, config.HiddenSize)[0];
            float norm = TensorPrimitives.Norm(embedding.AsSpan());
            Console.WriteLine($"Last pass embedding L2 norm: {norm:F6}");
        }
        Console.WriteLine();

        return 0;
    }

    internal static int RunMiniLmSilkCompare(Dictionary<string, (float[] Data, int[] Shape)> tensors)
        => RunMiniLmCompare<float>("Silk", OpenSilkEncoder, tensors, "F32");

    static int RunMiniLmSilkCompareBf16(Dictionary<string, (BFloat16[] Data, int[] Shape)> tensors)
        => RunMiniLmCompare<BFloat16>("Silk", OpenSilkEncoderBf16, tensors, "BF16");

    static int RunMiniLmSilkCompareFp16(Dictionary<string, (Half[] Data, int[] Shape)> tensors)
        => RunMiniLmCompare<Half>("Silk", OpenSilkEncoderFp16, tensors, "FP16");

    static int RunMiniLmCompare<TWeight>(string backend, OpenEncoder<TWeight> open, Dictionary<string, (TWeight[] Data, int[] Shape)> tensors, string precision)
        where TWeight : struct, IFloatingPointIeee754<TWeight>
    {
        Console.WriteLine($"=== MiniLM {backend} vs CPU/PyTorch Gate ({precision}) ===");

        var config = BertConfig.FromJson(File.ReadAllText(Path.Combine("samples", "data", "minilm", "config.json")));
        var tokenizer = MiniLMTokenizer.Load(Path.Combine("samples", "data", "minilm", "vocab.txt"));

        var sentences = new[]
        {
            "This is a cat.",
            "This is a dog.",
            "I love programming.",
            "The weather is nice today.",
            "I love coding."
        };
        int n = sentences.Length;

        static float[] ToFloat<T>(ReverseGradTensor<T> tensor) where T : struct, IFloatingPointIeee754<T>
        {
            var data = new float[tensor.Length];
            tensor.Data.TryGetSpan(out var span);
            if (!span.IsEmpty)
            {
                for (int i = 0; i < span.Length; i++) data[i] = float.CreateChecked(span[i]);
            }
            else
            {
                var tmp = new T[tensor.Length];
                tensor.Data.CopyTo(tmp.AsSpan(), default(T)!);
                for (int i = 0; i < tmp.Length; i++) data[i] = float.CreateChecked(tmp[i]);
            }
            return data;
        }

        static ReverseGradTensor<T> ToTensor<T>(ReverseGradTensor<float> tensor) where T : struct, IFloatingPointIeee754<T>
        {
            if (typeof(T) == typeof(float))
                return (ReverseGradTensor<T>)(object)tensor;
            var data = new T[tensor.Length];
            tensor.Data.TryGetSpan(out var span);
            if (!span.IsEmpty)
            {
                for (int i = 0; i < span.Length; i++) data[i] = T.CreateChecked(span[i]);
            }
            else
            {
                var tmp = new float[tensor.Length];
                tensor.Data.CopyTo(tmp.AsSpan(), 0f);
                for (int i = 0; i < tmp.Length; i++) data[i] = T.CreateChecked(tmp[i]);
            }
            var result = ReverseGradTensor<T>.FromArray(data, requiresGrad: false);
            result.Reshape(tensor.Shape);
            return result;
        }

        var cpuSw = Stopwatch.StartNew();
        var model = MiniLMDistilled<TWeight>.LoadWeights(tensors, config);
        model.Eval();
        var cpuHidden = new float[n][];
        var cpuEmbeddings = new float[n][];
        for (int s = 0; s < n; s++)
        {
            var (inputF, maskF) = MiniLMTokenizer.TokenizeWithMask(tokenizer, sentences[s], maxLen: 128);
            var input = ToTensor<TWeight>(inputF);
            var mask = maskF is null ? null : ToTensor<TWeight>(maskF);
            var outHidden = model.encoder.ForwardWithMask(input, mask);
            cpuHidden[s] = ToFloat(outHidden);

            var outEmb = mask != null ? model.ForwardWithMask(input, mask) : model.Forward(input);
            cpuEmbeddings[s] = ToFloat(outEmb);
        }
        cpuSw.Stop();
        Console.WriteLine($"CPU reference ({n} sentences): {cpuSw.ElapsedMilliseconds} ms");
        Console.WriteLine();

        var buildSw = Stopwatch.StartNew();
        using var session = open(config, tensors, BertGpuNaming.Bert);
        buildSw.Stop();
        var runner = session.Runner;

        Console.WriteLine($"Device: {runner.DeviceDescription}");
        Console.WriteLine($"{backend} model build: {buildSw.ElapsedMilliseconds} ms");
        Console.WriteLine();

        var gpuHidden = new float[n][];
        var gpuEmbeddings = new float[n][];
        double worstCosine = 1.0;
        for (int s = 0; s < n; s++)
        {
            var (tokenIds, attnMask, _) = MiniLMTokenizer.Encode(tokenizer, sentences[s], maxLen: 128);
            var intIds = Array.ConvertAll(tokenIds, x => (int)x);
            var sw = Stopwatch.StartNew();
            var result = runner.Forward(intIds, attnMask, 1, intIds.Length);
            sw.Stop();
            gpuHidden[s] = result.Hidden;
            gpuEmbeddings[s] = MiniLmClsEmbeddings(result.Hidden, 1, intIds.Length, config.HiddenSize)[0];

            var hiddenStats = ParityStats(result.Hidden, cpuHidden[s]);
            var embStats = ParityStats(gpuEmbeddings[s], cpuEmbeddings[s]);
            double cosine = TensorPrimitives.CosineSimilarity(gpuEmbeddings[s].AsSpan(), cpuEmbeddings[s].AsSpan());
            if (cosine < worstCosine) worstCosine = cosine;
            Console.WriteLine($"  [{s}] \"{sentences[s]}\"  cosine({backend},CPU)={cosine:F6}  hiddenMaxRel={hiddenStats.MaxRel:E3}  embMaxRel={embStats.MaxRel:E3}  {sw.ElapsedMilliseconds} ms");
        }
        Console.WriteLine();

        var hiddenAll = gpuHidden.SelectMany(x => x).ToArray();
        var cpuHiddenAll = cpuHidden.SelectMany(x => x).ToArray();
        var embAll = gpuEmbeddings.SelectMany(x => x).ToArray();
        var cpuEmbAll = cpuEmbeddings.SelectMany(x => x).ToArray();
        ReportParity(hiddenAll, cpuHiddenAll, $"hidden ({backend} vs CPU, all sentences)");
        ReportParity(embAll, cpuEmbAll, $"pooled embeddings ({backend} vs CPU, all sentences)");
        Console.WriteLine($"  pooled-embedding cosine min ({backend} vs CPU): {worstCosine:F6} (target >= 0.9999)");
        Console.WriteLine();

        string pyPath = Path.Combine("samples", "data", "compare_minilm_embeddings_py.bin");
        if (File.Exists(pyPath))
        {
            var rawBytes = File.ReadAllBytes(pyPath);
            float[] pyData = new float[rawBytes.Length / 4];
            Buffer.BlockCopy(rawBytes, 0, pyData, 0, rawBytes.Length);
            var pyEmbAll = new float[n * config.HiddenSize];
            Array.Copy(pyData, pyEmbAll, Math.Min(pyData.Length, pyEmbAll.Length));
            ReportParity(embAll, pyEmbAll, $"pooled embeddings ({backend} vs PyTorch)");
        }
        else
        {
            Console.WriteLine($"  (PyTorch fixture compare_minilm_embeddings_py.bin not found; {backend}-vs-CPU gate only)");
        }
        Console.WriteLine();

        var gate = ParityStats(hiddenAll, cpuHiddenAll);
        var embGate = ParityStats(embAll, cpuEmbAll);
        Console.WriteLine($"GATE: {GateVerdict(gate)} | pooled: {GateVerdict(embGate)} (cosine min {worstCosine:F6})");
        return 0;
    }

    /// <summary>Replicates MiniLMDistilled.ForwardWithMask pooling exactly: row 0 (CLS token) of
    /// each batch segment of the [batch*seqLen, hiddenDim] hidden state, L2-normalized — matches
    /// Python/minilm_compare.py. Host-side; the runner stays GPU-pure.</summary>
    static float[][] MiniLmClsEmbeddings(float[] hidden, int batch, int seqLen, int hiddenDim)
    {
        var result = new float[batch][];
        for (int b = 0; b < batch; b++)
        {
            var embedding = new float[hiddenDim];
            Array.Copy(hidden, b * seqLen * hiddenDim, embedding, 0, hiddenDim);
            float norm = 0f;
            for (int i = 0; i < hiddenDim; i++)
                norm += embedding[i] * embedding[i];
            norm = MathF.Sqrt(norm);
            if (norm > 1e-12f)
            {
                float inv = 1f / norm;
                for (int i = 0; i < hiddenDim; i++)
                    embedding[i] *= inv;
            }
            result[b] = embedding;
        }
        return result;
    }

    static void ReportTiming<T>(Func<ReverseGradTensor<T>> forward, int warmup = 3, int passes = 10)
        where T : struct, IFloatingPointIeee754<T>
    {
        Console.WriteLine($"Warmup ({warmup} passes)...");
        for (int i = 0; i < warmup; i++)
            forward();

        Console.WriteLine($"Benchmarking ({passes} passes)...");
        var times = new List<long>();
        for (int i = 0; i < passes; i++)
        {
            var sw = Stopwatch.StartNew();
            forward();
            sw.Stop();
            times.Add(sw.ElapsedMilliseconds);
        }

        Console.WriteLine($"  Average: {times.Average():F1} ms");
        Console.WriteLine($"  Min:     {times.Min()} ms");
        Console.WriteLine($"  Max:     {times.Max()} ms");
        Console.WriteLine();
    }

    static int BenchmarkMiniLM<T>(Dictionary<string, (T[] Data, int[] Shape)> tensors, string precision)
        where T : struct, IFloatingPointIeee754<T>
    {
        Console.WriteLine("=== MiniLM Benchmark ===");
        Console.WriteLine($"Device: CPU (.NET {Environment.Version})  Precision: {precision}");
        Console.WriteLine();

        var config = BertConfig.FromJson(File.ReadAllText(Path.Combine("samples", "data", "minilm", "config.json")));
        var model = MiniLMDistilled<T>.LoadWeights(tensors, config);

        int totalParams = tensors.Values.Sum(t => t.Data.Length);
        Console.WriteLine($"Parameters: {totalParams:N0}");
        Console.WriteLine($"Weights: {totalParams * Unsafe.SizeOf<T>() / (1024.0 * 1024.0):F1} MB");
        Console.WriteLine();

        var tokenizer = MiniLMTokenizer.Load(Path.Combine("samples", "data", "minilm", "vocab.txt"));
        string text = "This is a long test sentence that will be tokenized to demonstrate the performance of the MiniLM model inference across multiple tokens for benchmarking purposes.";
        var (tokenIds, attnMask, _) = MiniLMTokenizer.Encode(tokenizer, text, maxLen: 128);
        var intIds = Array.ConvertAll(tokenIds, x => (int)x);
        var mask = GradientUtils.Constant(Array.ConvertAll(attnMask, x => T.CreateChecked(x)));
        model.Eval();

        Console.WriteLine($"Input text length: {text.Split(' ').Length} words");
        Console.WriteLine($"Input tokens: {intIds.Length}");
        Console.WriteLine();

        ReportTiming<T>(() => model.ForwardWithMask(intIds, mask));
        return 0;
    }

    static int RunDistilBertInference(Dictionary<string, (float[] Data, int[] Shape)> tensors)
    {
        Console.WriteLine("=== DistilBERT Inference ===");
        Console.WriteLine($"Device: CPU (.NET {Environment.Version})");
        Console.WriteLine();

        var config = DistilBertConfig.FromJson(File.ReadAllText(Path.Combine("samples", "data", "distilbert", "config.json")));
        Console.WriteLine($"Config: dim={config.Dim}, layers={config.NLayers}, heads={config.NHeads}, hidden={config.HiddenDim}");

        var buildSw = Stopwatch.StartNew();
        var encoder = DistilBertLoader.LoadEncoder(tensors, config.ToBertConfig());
        buildSw.Stop();
        Console.WriteLine($"Model build: {buildSw.ElapsedMilliseconds} ms");

        int totalParams = tensors.Values.Sum(t => t.Data.Length);
        double weightMb = tensors.Values.Sum(t => t.Data.Length * 4.0) / (1024.0 * 1024.0);
        Console.WriteLine($"Parameters: {totalParams:N0}");
        Console.WriteLine($"Weights: {weightMb:F1} MB");
        Console.WriteLine();

        var tokenizer = MiniLMTokenizer.Load(Path.Combine("samples", "data", "distilbert", "vocab.txt"));
        string text = "This is a test sentence.";
        var (input, mask) = MiniLMTokenizer.TokenizeWithMask(tokenizer, text, maxLen: 128);

        Console.WriteLine($"Input text: \"{text}\"");
        var inputData = new float[input.Length];
        input.Data.TryGetSpan(out var inSpan);
        if (!inSpan.IsEmpty) inSpan.CopyTo(inputData);
        Console.WriteLine($"Input tokens (first 10): [{string.Join(", ", inputData.Take(10).Select(x => (int)x))}] (seqLen={input.Length})");

        encoder.Eval();
        var fwdSw = Stopwatch.StartNew();
        var output = mask != null ? encoder.ForwardWithMask(input, mask) : encoder.Forward(input);
        fwdSw.Stop();

        var outputData = new float[output.Length];
        output.Data.TryGetSpan(out var outSpan);
        if (!outSpan.IsEmpty) outSpan.CopyTo(outputData);

        Console.WriteLine($"Forward: {fwdSw.ElapsedMilliseconds} ms");
        Console.WriteLine($"Output shape: [{string.Join(", ", output.Shape)}]");
        Console.WriteLine($"Output stats: min={TensorPrimitives.Min(outputData.AsSpan()):F6}, max={TensorPrimitives.Max(outputData.AsSpan()):F6}, mean={TensorPrimitives.Average(outputData.AsSpan()):F6}, std={StdDev(outputData):F6}");
        Console.Write("Output[:10]: [");
        for (int i = 0; i < Math.Min(10, outputData.Length); i++)
        {
            Console.Write($"{outputData[i]:F6}");
            if (i < Math.Min(10, outputData.Length) - 1) Console.Write(", ");
        }
        Console.WriteLine("]");

        return 0;
    }

    static int BenchmarkDistilBert<T>(Dictionary<string, (T[] Data, int[] Shape)> tensors, string precision)
        where T : struct, IFloatingPointIeee754<T>
    {
        Console.WriteLine("=== DistilBERT Benchmark ===");
        Console.WriteLine($"Device: CPU (.NET {Environment.Version})  Precision: {precision}");
        Console.WriteLine();

        var config = DistilBertConfig.FromJson(File.ReadAllText(Path.Combine("samples", "data", "distilbert", "config.json")));
        var buildSw = Stopwatch.StartNew();
        var encoder = new BertEncoder<T>(config.ToBertConfig(), includeTokenTypeEmbedding: false);
        DistilBertLoader.LoadEncoderWeights<T, T>(encoder, tensors, "distilbert");
        encoder.Eval();
        buildSw.Stop();
        Console.WriteLine($"Model build: {buildSw.ElapsedMilliseconds} ms");

        int totalParams = tensors.Values.Sum(t => t.Data.Length);
        Console.WriteLine($"Parameters: {totalParams:N0}");
        Console.WriteLine($"Weights: {totalParams * Unsafe.SizeOf<T>() / (1024.0 * 1024.0):F1} MB");
        Console.WriteLine();

        var tokenizer = MiniLMTokenizer.Load(Path.Combine("samples", "data", "distilbert", "vocab.txt"));
        string text = "This is a long test sentence that will be tokenized to demonstrate the performance of the DistilBERT model inference across multiple tokens for benchmarking purposes.";
        var (tokenIds, attnMask, _) = MiniLMTokenizer.Encode(tokenizer, text, maxLen: 128);
        var intIds = Array.ConvertAll(tokenIds, x => (int)x);
        var mask = GradientUtils.Constant(Array.ConvertAll(attnMask, x => T.CreateChecked(x)));

        Console.WriteLine($"Input text length: {text.Split(' ').Length} words");
        Console.WriteLine($"Input tokens: {intIds.Length}");
        Console.WriteLine();

        ReportTiming<T>(() => encoder.ForwardWithMask(intIds, mask));
        return 0;
    }

    static double StdDev(float[] data)
    {
        if (data.Length == 0) return 0;
        double mean = TensorPrimitives.Average(data.AsSpan());
        var diff = new float[data.Length];
        TensorPrimitives.Add(data.AsSpan(), (float)-mean, diff);
        double sumSq = TensorPrimitives.Dot(diff, diff);
        return Math.Sqrt(sumSq / data.Length);
    }

    internal static int RunDistilBertCompare(Dictionary<string, (float[] Data, int[] Shape)> tensors)
    {
        string refPath = Path.Combine("samples", "data", "distilbert", "last_hidden_state_py.bin");
        if (!File.Exists(refPath))
        {
            Console.Error.WriteLine($"Reference file not found: {refPath}");
            Console.Error.WriteLine("Run: python samples/NivaraInference/Python/distilbert_compare.py");
            return 1;
        }

        Console.WriteLine("=== DistilBERT Compare ===");
        Console.WriteLine($"Device: CPU (.NET {Environment.Version})");
        Console.WriteLine();

        var config = DistilBertConfig.FromJson(File.ReadAllText(Path.Combine("samples", "data", "distilbert", "config.json")));
        var encoder = DistilBertLoader.LoadEncoder(tensors, config.ToBertConfig());

        var tokenizer = MiniLMTokenizer.Load(Path.Combine("samples", "data", "distilbert", "vocab.txt"));
        string text = "This is a test sentence.";
        var (input, mask) = MiniLMTokenizer.TokenizeWithMask(tokenizer, text, maxLen: 128);

        encoder.Eval();
        var output = mask != null ? encoder.ForwardWithMask(input, mask) : encoder.Forward(input);

        var outputData = new float[output.Length];
        output.Data.TryGetSpan(out var outSpan);
        if (!outSpan.IsEmpty) outSpan.CopyTo(outputData);

        var rawBytes = File.ReadAllBytes(refPath);
        float[] refData = new float[rawBytes.Length / 4];
        Buffer.BlockCopy(rawBytes, 0, refData, 0, rawBytes.Length);

        int len = Math.Min(outputData.Length, refData.Length);
        var outputSpan = outputData.AsSpan(0, len);
        var refSpan = refData.AsSpan(0, len);

        var diffArr = new float[len];
        TensorPrimitives.Subtract(outputSpan, refSpan, diffArr);
        var absDiff = new float[len];
        TensorPrimitives.Abs(diffArr.AsSpan(), absDiff);
        float maxAbs = TensorPrimitives.Max(absDiff);
        float sumAbs = TensorPrimitives.Sum(absDiff);
        float cosineSim = TensorPrimitives.CosineSimilarity(outputSpan, refSpan);

        Console.WriteLine($"Input text: \"{text}\"");
        Console.WriteLine($"Output shape: [{string.Join(", ", output.Shape)}]");
        Console.WriteLine($"  C# stats: min={TensorPrimitives.Min(outputData.AsSpan()):F6}, max={TensorPrimitives.Max(outputData.AsSpan()):F6}, mean={TensorPrimitives.Average(outputData.AsSpan()):F6}, std={StdDev(outputData):F6}");
        Console.WriteLine($"  Py stats: min={TensorPrimitives.Min(refData.AsSpan()):F6}, max={TensorPrimitives.Max(refData.AsSpan()):F6}, mean={TensorPrimitives.Average(refData.AsSpan()):F6}, std={StdDev(refData):F6}");
        Console.WriteLine($"  max abs diff: {maxAbs:F6}");
        Console.WriteLine($"  mean abs diff: {sumAbs / len:F8}");
        Console.WriteLine($"  cosine similarity: {cosineSim:F8}");
        Console.WriteLine();

        Console.Write("C# Output[:10]: [");
        for (int i = 0; i < Math.Min(10, len); i++)
        {
            Console.Write($"{outputData[i]:F6}");
            if (i < Math.Min(10, len) - 1) Console.Write(", ");
        }
        Console.WriteLine("]");
        Console.Write("Py Output[:10]: [");
        for (int i = 0; i < Math.Min(10, len); i++)
        {
            Console.Write($"{refData[i]:F6}");
            if (i < Math.Min(10, len) - 1) Console.Write(", ");
        }
        Console.WriteLine("]");

        return 0;
    }

    // DistilBERT's entry points are backend-agnostic, mirroring the MiniLM trio: the "GPU" label is
    // the incumbent ILGPU path and "Silk" is the hand-authored OpenCL stack. Both go through the same
    // body with DistilBert naming, so a fix to one cannot be forgotten in the other.


    static int RunDistilBertSilkInference(Dictionary<string, (float[] Data, int[] Shape)> tensors)
        => RunDistilBertBackendInference("Silk", OpenSilkEncoder, tensors);

    static int RunDistilBertBackendInference(string backend, OpenEncoder<float> open, Dictionary<string, (float[] Data, int[] Shape)> tensors)
    {
        Console.WriteLine($"=== DistilBERT {backend} Inference ===");

        var config = DistilBertConfig.FromJson(File.ReadAllText(Path.Combine("samples", "data", "distilbert", "config.json")));
        Console.WriteLine($"Config: dim={config.Dim}, layers={config.NLayers}, heads={config.NHeads}, hidden={config.HiddenDim}");

        var buildSw = Stopwatch.StartNew();
        using var session = open(config.ToBertConfig(), tensors, BertGpuNaming.DistilBert);
        buildSw.Stop();
        var runner = session.Runner;
        Console.WriteLine($"Device: {runner.DeviceDescription}");
        Console.WriteLine($"Model build (upload + JIT): {buildSw.ElapsedMilliseconds} ms");

        int totalParams = tensors.Values.Sum(t => t.Data.Length);
        Console.WriteLine($"Parameters: {totalParams:N0}");
        Console.WriteLine($"Weights: {totalParams * 4.0 / (1024.0 * 1024.0):F1} MB");
        Console.WriteLine();

        var tokenizer = MiniLMTokenizer.Load(Path.Combine("samples", "data", "distilbert", "vocab.txt"));
        string text = "This is a test sentence.";
        var (tokenIds, attnMask, _) = MiniLMTokenizer.Encode(tokenizer, text, maxLen: 128);
        var intIds = Array.ConvertAll(tokenIds, x => (int)x);

        Console.WriteLine($"Input text: \"{text}\"");
        Console.WriteLine($"Input tokens (first 10): [{string.Join(", ", intIds.Take(10))}] (seqLen={intIds.Length})");
        Console.WriteLine();

        var fwdSw = Stopwatch.StartNew();
        var result = runner.Forward(intIds, attnMask, 1, intIds.Length);
        fwdSw.Stop();

        Console.WriteLine($"Forward: {fwdSw.ElapsedMilliseconds} ms");
        Console.WriteLine($"Output shape: [{1 * intIds.Length}, {config.Dim}]");
        Console.WriteLine($"Output stats: min={TensorPrimitives.Min(result.Hidden.AsSpan()):F6}, max={TensorPrimitives.Max(result.Hidden.AsSpan()):F6}, mean={TensorPrimitives.Average(result.Hidden.AsSpan()):F6}, std={StdDev(result.Hidden):F6}");
        Console.Write("Output[:10]: [");
        for (int i = 0; i < Math.Min(10, result.Hidden.Length); i++)
        {
            Console.Write($"{result.Hidden[i]:F6}");
            if (i < Math.Min(10, result.Hidden.Length) - 1) Console.Write(", ");
        }
        Console.WriteLine("]");

        return 0;
    }


    static int BenchmarkDistilBertSilk(Dictionary<string, (float[] Data, int[] Shape)> tensors)
        => BenchmarkDistilBertBackend<float>("Silk", OpenSilkEncoder, tensors, "F32");

    static int BenchmarkDistilBertSilkBf16(Dictionary<string, (BFloat16[] Data, int[] Shape)> tensors)
        => BenchmarkDistilBertBackend<BFloat16>("Silk", OpenSilkEncoderBf16, tensors, "BF16");

    static int BenchmarkDistilBertSilkFp16(Dictionary<string, (Half[] Data, int[] Shape)> tensors)
        => BenchmarkDistilBertBackend<Half>("Silk", OpenSilkEncoderFp16, tensors, "FP16");

    static int BenchmarkDistilBertBackend<TWeight>(string backend, OpenEncoder<TWeight> open, Dictionary<string, (TWeight[] Data, int[] Shape)> tensors, string precision)
        where TWeight : struct, IFloatingPointIeee754<TWeight>
    {
        Console.WriteLine($"=== DistilBERT {backend} Benchmark ({precision}) ===");

        var config = DistilBertConfig.FromJson(File.ReadAllText(Path.Combine("samples", "data", "distilbert", "config.json")));
        var buildSw = Stopwatch.StartNew();
        using var session = open(config.ToBertConfig(), tensors, BertGpuNaming.DistilBert);
        buildSw.Stop();
        var runner = session.Runner;
        Console.WriteLine($"Device: {runner.DeviceDescription}");
        Console.WriteLine($"Model build: {buildSw.ElapsedMilliseconds} ms");

        int totalParams = tensors.Values.Sum(t => t.Data.Length);
        Console.WriteLine($"Parameters: {totalParams:N0}");
        Console.WriteLine($"Weights: {totalParams * (double)Unsafe.SizeOf<TWeight>() / (1024.0 * 1024.0):F1} MB ({precision})");
        Console.WriteLine();

        var tokenizer = MiniLMTokenizer.Load(Path.Combine("samples", "data", "distilbert", "vocab.txt"));
        string text = "This is a long test sentence that will be tokenized to demonstrate the performance of the DistilBERT model inference across multiple tokens for benchmarking purposes.";
        var (tokenIds, attnMask, _) = MiniLMTokenizer.Encode(tokenizer, text, maxLen: 128);
        var intIds = Array.ConvertAll(tokenIds, x => (int)x);

        Console.WriteLine($"Input text length: {text.Split(' ').Length} words");
        Console.WriteLine($"Input tokens: {intIds.Length}");
        Console.WriteLine();

        ReportGpuTiming(() => runner.Forward(intIds, attnMask, 1, intIds.Length));
        return 0;
    }


    static int RunDistilBertSstSilkPredict(Dictionary<string, (float[] Data, int[] Shape)> tensors)
    {
        Console.WriteLine("=== DistilBERT SST-2 Interactive Sentiment (Silk) ===");

        string modelDir = Path.Combine("samples", "data", "distilbert_sst");
        var config = DistilBertConfig.FromJson(File.ReadAllText(Path.Combine(modelDir, "config.json")));

        var buildSw = Stopwatch.StartNew();
        using var session = OpenSilkEncoder(config.ToBertConfig(), tensors, BertGpuNaming.DistilBert);
        buildSw.Stop();
        var runner = session.Runner;
        var tokenizer = DistilBertSst.LoadTokenizer(modelDir);

        Console.WriteLine($"Device: {runner.DeviceDescription}");
        Console.WriteLine($"Model build (upload + JIT): {buildSw.ElapsedMilliseconds} ms");
        Console.WriteLine();
        Console.WriteLine("Type a movie review and press Enter (or 'quit' to exit).\n");

        string? line;
        while ((line = Console.ReadLine()) != null)
        {
            line = line.Trim();
            if (string.IsNullOrEmpty(line) || line.Equals("quit", StringComparison.OrdinalIgnoreCase))
                break;

            var (tokenIds, attnMask, _) = MiniLMTokenizer.Encode(tokenizer, line, maxLen: 128);
            var intIds = Array.ConvertAll(tokenIds, x => (int)x);

            var sw = Stopwatch.StartNew();
            var result = runner.Forward(intIds, attnMask, 1, intIds.Length);
            sw.Stop();

            var logits = result.Logits ?? Array.Empty<float>();
            var (argMax, probs) = DistilBertSst.Softmax(logits.AsSpan());
            Console.WriteLine($"  Sentiment: {DistilBertSst.Label(argMax)} ({probs[argMax] * 100:F1}%)  [{sw.ElapsedMilliseconds} ms]");
        }

        return 0;
    }

    static int RunDistilBertSstSilkInference(Dictionary<string, (float[] Data, int[] Shape)> tensors)
        => RunDistilBertSstBackendInference("Silk", OpenSilkEncoder, tensors);

    static int RunDistilBertSstBackendInference(string backend, OpenEncoder<float> open, Dictionary<string, (float[] Data, int[] Shape)> tensors)
    {
        Console.WriteLine($"=== DistilBERT SST-2 {backend} Inference ===");

        string modelDir = Path.Combine("samples", "data", "distilbert_sst");
        var config = DistilBertConfig.FromJson(File.ReadAllText(Path.Combine(modelDir, "config.json")));
        Console.WriteLine($"Config: dim={config.Dim}, layers={config.NLayers}, heads={config.NHeads}, hidden={config.HiddenDim}");

        var buildSw = Stopwatch.StartNew();
        using var session = open(config.ToBertConfig(), tensors, BertGpuNaming.DistilBert);
        buildSw.Stop();
        var runner = session.Runner;
        var tokenizer = DistilBertSst.LoadTokenizer(modelDir);
        Console.WriteLine($"Device: {runner.DeviceDescription}");
        Console.WriteLine($"Model build (upload + JIT): {buildSw.ElapsedMilliseconds} ms");

        int totalParams = DistilBertSst.CountParameters(tensors);
        Console.WriteLine($"Parameters: {totalParams:N0}");
        Console.WriteLine($"Weights: {DistilBertSst.WeightMb(tensors):F1} MB");
        Console.WriteLine();

        Console.WriteLine($"Sentences ({DistilBertSst.CompareSentences.Length}):");
        for (int i = 0; i < DistilBertSst.CompareSentences.Length; i++)
            Console.WriteLine($"  [{i}] {DistilBertSst.CompareSentences[i]}");
        Console.WriteLine();

        for (int i = 0; i < DistilBertSst.CompareSentences.Length; i++)
        {
            var (tokenIds, attnMask, _) = MiniLMTokenizer.Encode(tokenizer, DistilBertSst.CompareSentences[i], maxLen: 128);
            var intIds = Array.ConvertAll(tokenIds, x => (int)x);
            var sw = Stopwatch.StartNew();
            var result = runner.Forward(intIds, attnMask, 1, intIds.Length);
            sw.Stop();
            var logits = result.Logits!;
            var (argMax, probs) = DistilBertSst.Softmax(logits.AsSpan());
            Console.WriteLine($"  [{i}] {DistilBertSst.Label(argMax),-8} {probs[argMax] * 100,5:F1}%   logits=[{logits[0]:F3}, {logits[1]:F3}]  {sw.ElapsedMilliseconds} ms");
        }
        Console.WriteLine();

        return 0;
    }


    static int BenchmarkDistilBertSstSilk(Dictionary<string, (float[] Data, int[] Shape)> tensors)
        => BenchmarkDistilBertSstBackend<float>("Silk", OpenSilkEncoder, tensors, "F32");

    static int BenchmarkDistilBertSstSilkBf16(Dictionary<string, (BFloat16[] Data, int[] Shape)> tensors)
        => BenchmarkDistilBertSstBackend<BFloat16>("Silk", OpenSilkEncoderBf16, tensors, "BF16");

    static int BenchmarkDistilBertSstSilkFp16(Dictionary<string, (Half[] Data, int[] Shape)> tensors)
        => BenchmarkDistilBertSstBackend<Half>("Silk", OpenSilkEncoderFp16, tensors, "FP16");

    static int BenchmarkDistilBertSstBackend<TWeight>(string backend, OpenEncoder<TWeight> open, Dictionary<string, (TWeight[] Data, int[] Shape)> tensors, string precision)
        where TWeight : struct, IFloatingPointIeee754<TWeight>
    {
        Console.WriteLine($"=== DistilBERT SST-2 {backend} Benchmark ({precision}) ===");

        string modelDir = Path.Combine("samples", "data", "distilbert_sst");
        var config = DistilBertConfig.FromJson(File.ReadAllText(Path.Combine(modelDir, "config.json")));
        var buildSw = Stopwatch.StartNew();
        using var session = open(config.ToBertConfig(), tensors, BertGpuNaming.DistilBert);
        buildSw.Stop();
        var runner = session.Runner;
        Console.WriteLine($"Device: {runner.DeviceDescription}");
        Console.WriteLine($"Model build: {buildSw.ElapsedMilliseconds} ms");

        int totalParams = DistilBertSst.CountParameters(tensors);
        Console.WriteLine($"Parameters: {totalParams:N0}");
        Console.WriteLine($"Weights: {totalParams * (double)Unsafe.SizeOf<TWeight>() / (1024.0 * 1024.0):F1} MB ({precision})");
        Console.WriteLine();

        string text = "This is a long test sentence that will be tokenized to demonstrate the performance of the DistilBERT SST-2 model inference across multiple tokens for benchmarking purposes.";
        Console.WriteLine($"Input text length: {text.Split(' ').Length} words");
        Console.WriteLine($"Input tokens: 128");
        Console.WriteLine();

        var tokenizer = DistilBertSst.LoadTokenizer(modelDir);
        var (tokenIds, attnMask, _) = MiniLMTokenizer.Encode(tokenizer, text, maxLen: 128);
        var intIds = Array.ConvertAll(tokenIds, x => (int)x);

        ReportGpuTiming(() => runner.Forward(intIds, attnMask, 1, intIds.Length));

        var result = runner.Forward(intIds, attnMask, 1, intIds.Length);
        var logits = result.Logits!;
        var (argMax, probs) = DistilBertSst.Softmax(logits.AsSpan());
        Console.WriteLine($"Last pass sentiment: {DistilBertSst.Label(argMax)} ({probs[argMax] * 100:F1}%)");
        Console.WriteLine();

        return 0;
    }

    static void ReportGpuTiming(Action forward, int warmup = 3, int passes = 10)
    {
        Console.WriteLine($"Warmup ({warmup} passes)...");
        for (int i = 0; i < warmup; i++)
            forward();

        Console.WriteLine($"Benchmarking ({passes} passes)...");
        var times = new List<long>();
        for (int i = 0; i < passes; i++)
        {
            var sw = Stopwatch.StartNew();
            forward();
            sw.Stop();
            times.Add(sw.ElapsedMilliseconds);
        }

        Console.WriteLine($"  Average: {times.Average():F1} ms");
        Console.WriteLine($"  Min:     {times.Min()} ms");
        Console.WriteLine($"  Max:     {times.Max()} ms");
        Console.WriteLine();
    }

    static (double MaxAbs, double MaxRel, int Violations, int Total) ParityStats(float[] gpu, float[] cpu)
    {
        int n = Math.Min(gpu.Length, cpu.Length);
        double maxAbs = 0, maxRel = 0;
        int violations = 0;
        for (int i = 0; i < n; i++)
        {
            double g = gpu[i], c = cpu[i];
            double abs = Math.Abs(g - c);
            double rel = abs / (1.0 + Math.Abs(c));
            if (abs > maxAbs) maxAbs = abs;
            if (rel > maxRel) maxRel = rel;
            if (rel > GateRelTol) violations++;
        }
        return (maxAbs, maxRel, violations, n);
    }

    static void ReportParity(float[] gpu, float[] reference, string what)
    {
        var stats = ParityStats(gpu, reference);
        Console.WriteLine($"  {what}: maxAbs={stats.MaxAbs:E3}  maxRel={stats.MaxRel:E3}  violations={stats.Violations}/{stats.Total}  (tol: |g−r| ≤ {GateRelTol}·(1+|r|))");
    }


    internal static int RunDistilBertSilkCompare(Dictionary<string, (float[] Data, int[] Shape)> tensors)
        => RunDistilBertBackendCompare<float>("Silk", OpenSilkEncoder, tensors, "F32");

    static int RunDistilBertSilkCompareBf16(Dictionary<string, (BFloat16[] Data, int[] Shape)> tensors)
        => RunDistilBertBackendCompare<BFloat16>("Silk", OpenSilkEncoderBf16, tensors, "BF16");

    static int RunDistilBertSilkCompareFp16(Dictionary<string, (Half[] Data, int[] Shape)> tensors)
        => RunDistilBertBackendCompare<Half>("Silk", OpenSilkEncoderFp16, tensors, "FP16");

    static int RunDistilBertBackendCompare<TWeight>(string backend, OpenEncoder<TWeight> open, Dictionary<string, (TWeight[] Data, int[] Shape)> tensors, string precision)
        where TWeight : struct, IFloatingPointIeee754<TWeight>
    {
        Console.WriteLine($"=== DistilBERT {backend} vs CPU/PyTorch Gate ({precision}) ===");

        var config = DistilBertConfig.FromJson(File.ReadAllText(Path.Combine("samples", "data", "distilbert", "config.json")));
        var tokenizer = MiniLMTokenizer.Load(Path.Combine("samples", "data", "distilbert", "vocab.txt"));
        string text = "This is a test sentence.";

        var (tokenIds, attnMask, _) = MiniLMTokenizer.Encode(tokenizer, text, maxLen: 128);
        var intIds = Array.ConvertAll(tokenIds, x => (int)x);
        Console.WriteLine($"Input: \"{text}\" (seqLen={intIds.Length})");
        Console.WriteLine();

        static float[] ToFloat<T>(ReverseGradTensor<T> tensor) where T : struct, IFloatingPointIeee754<T>
        {
            var data = new float[tensor.Length];
            tensor.Data.TryGetSpan(out var span);
            if (!span.IsEmpty)
            {
                for (int i = 0; i < span.Length; i++) data[i] = float.CreateChecked(span[i]);
            }
            else
            {
                var tmp = new T[tensor.Length];
                tensor.Data.CopyTo(tmp.AsSpan(), default(T)!);
                for (int i = 0; i < tmp.Length; i++) data[i] = float.CreateChecked(tmp[i]);
            }
            return data;
        }

        static ReverseGradTensor<T> ToTensor<T>(ReverseGradTensor<float> tensor) where T : struct, IFloatingPointIeee754<T>
        {
            if (typeof(T) == typeof(float))
                return (ReverseGradTensor<T>)(object)tensor;
            var data = new T[tensor.Length];
            tensor.Data.TryGetSpan(out var span);
            if (!span.IsEmpty)
            {
                for (int i = 0; i < span.Length; i++) data[i] = T.CreateChecked(span[i]);
            }
            else
            {
                var tmp = new float[tensor.Length];
                tensor.Data.CopyTo(tmp.AsSpan(), 0f);
                for (int i = 0; i < tmp.Length; i++) data[i] = T.CreateChecked(tmp[i]);
            }
            var result = ReverseGradTensor<T>.FromArray(data, requiresGrad: false);
            result.Reshape(tensor.Shape);
            return result;
        }

        var cpuSw = Stopwatch.StartNew();
        var encoder = DistilBertLoader.LoadEncoder<TWeight>(tensors, config.ToBertConfig());
        var (inputF, maskF) = MiniLMTokenizer.TokenizeWithMask(tokenizer, text, maxLen: 128);
        var input = ToTensor<TWeight>(inputF);
        var mask = maskF is null ? null : ToTensor<TWeight>(maskF);
        encoder.Eval();
        var cpuOutput = mask != null ? encoder.ForwardWithMask(input, mask) : encoder.Forward(input);
        var cpuHidden = ToFloat(cpuOutput);
        cpuSw.Stop();
        Console.WriteLine($"CPU reference forward: {cpuSw.ElapsedMilliseconds} ms");

        using var session = open(config.ToBertConfig(), tensors, BertGpuNaming.DistilBert);
        var runner = session.Runner;
        Console.WriteLine($"Device: {runner.DeviceDescription}");

        var fwdSw = Stopwatch.StartNew();
        var result = runner.Forward(intIds, attnMask, 1, intIds.Length);
        fwdSw.Stop();
        Console.WriteLine($"{backend} forward: {fwdSw.ElapsedMilliseconds} ms");
        Console.WriteLine();

        ReportParity(result.Hidden, cpuHidden, $"final hidden state ({backend} vs CPU, {precision})");

        string refPath = Path.Combine("samples", "data", "distilbert", "last_hidden_state_py.bin");
        if (File.Exists(refPath))
        {
            var rawBytes = File.ReadAllBytes(refPath);
            float[] refData = new float[rawBytes.Length / 4];
            Buffer.BlockCopy(rawBytes, 0, refData, 0, rawBytes.Length);
            ReportParity(result.Hidden, refData, $"final hidden state ({backend} vs PyTorch)");
        }
        else
        {
            Console.WriteLine($"  (PyTorch fixture last_hidden_state_py.bin not found; {backend}-vs-CPU gate only)");
        }
        Console.WriteLine();

        Console.WriteLine($"GATE: {GateVerdict(ParityStats(result.Hidden, cpuHidden))}");
        return 0;
    }


    internal static int RunDistilBertSstSilkCompare(Dictionary<string, (float[] Data, int[] Shape)> tensors)
        => RunDistilBertSstBackendCompare<float>("Silk", OpenSilkEncoder, tensors, "F32");

    static int RunDistilBertSstSilkCompareBf16(Dictionary<string, (BFloat16[] Data, int[] Shape)> tensors)
        => RunDistilBertSstBackendCompare<BFloat16>("Silk", OpenSilkEncoderBf16, tensors, "BF16");

    static int RunDistilBertSstSilkCompareFp16(Dictionary<string, (Half[] Data, int[] Shape)> tensors)
        => RunDistilBertSstBackendCompare<Half>("Silk", OpenSilkEncoderFp16, tensors, "FP16");

    static int RunDistilBertSstBackendCompare<TWeight>(string backend, OpenEncoder<TWeight> open, Dictionary<string, (TWeight[] Data, int[] Shape)> tensors, string precision)
        where TWeight : struct, IFloatingPointIeee754<TWeight>
    {
        Console.WriteLine($"=== DistilBERT SST-2 {backend} vs CPU/PyTorch Gate ({precision}) ===");

        string modelDir = Path.Combine("samples", "data", "distilbert_sst");
        var config = DistilBertConfig.FromJson(File.ReadAllText(Path.Combine(modelDir, "config.json")));
        var tokenizer = DistilBertSst.LoadTokenizer(modelDir);
        int n = DistilBertSst.CompareSentences.Length;

        var cpuSw = Stopwatch.StartNew();
        var model = DistilBertSst.Load<TWeight>(tensors, modelDir);
        model.Eval();
        var cpuLogits = new float[n * 2];
        for (int s = 0; s < n; s++)
        {
            var output = DistilBertSst.PredictLogits<TWeight>(model, tokenizer, DistilBertSst.CompareSentences[s], maxLen: 128);
            cpuLogits[s * 2] = float.CreateChecked(output.Data[0]);
            cpuLogits[s * 2 + 1] = float.CreateChecked(output.Data[1]);
        }
        cpuSw.Stop();
        Console.WriteLine($"CPU reference (8 sentences, {precision}): {cpuSw.ElapsedMilliseconds} ms");

        using var session = open(config.ToBertConfig(), tensors, BertGpuNaming.DistilBert);
        var runner = session.Runner;
        Console.WriteLine($"Device: {runner.DeviceDescription}");
        Console.WriteLine();

        var gpuLogits = new float[n * 2];
        int argmaxAgree = 0;
        var perSentence = new List<long>();
        for (int s = 0; s < n; s++)
        {
            var (tokenIds, attnMask, _) = MiniLMTokenizer.Encode(tokenizer, DistilBertSst.CompareSentences[s], maxLen: 128);
            var intIds = Array.ConvertAll(tokenIds, x => (int)x);
            var sw = Stopwatch.StartNew();
            var result = runner.Forward(intIds, attnMask, 1, intIds.Length);
            sw.Stop();
            perSentence.Add(sw.ElapsedMilliseconds);
            gpuLogits[s * 2] = result.Logits![0];
            gpuLogits[s * 2 + 1] = result.Logits![1];

            int gpuArg = gpuLogits[s * 2 + 1] > gpuLogits[s * 2] ? 1 : 0;
            int cpuArg = cpuLogits[s * 2 + 1] > cpuLogits[s * 2] ? 1 : 0;
            if (gpuArg == cpuArg) argmaxAgree++;
            Console.WriteLine($"  [{s}] {backend} {DistilBertSst.Label(gpuArg),-8}  CPU {DistilBertSst.Label(cpuArg),-8}  {(gpuArg == cpuArg ? "" : "<- MISMATCH")}  {sw.ElapsedMilliseconds} ms");
        }
        Console.WriteLine();

        var stats = ParityStats(gpuLogits, cpuLogits);
        ReportParity(gpuLogits, cpuLogits, $"logits ({backend} vs CPU, {precision})");
        Console.WriteLine($"  argmax agreement {backend}-vs-CPU: {argmaxAgree}/{n}");
        Console.WriteLine();

        string pyPath = Path.Combine("samples", "data", "compare_distilbert_sst_py.bin");
        if (File.Exists(pyPath))
        {
            var py = DistilBertSst.ReadCompareOutput(pyPath, n);
            if (py != null)
            {
                ReportParity(gpuLogits, py.Value.Logits, $"logits ({backend} vs PyTorch)");
                int pyAgree = 0;
                for (int s = 0; s < n; s++)
                {
                    int gpuArg = gpuLogits[s * 2 + 1] > gpuLogits[s * 2] ? 1 : 0;
                    int pyArg = py.Value.Logits[s * 2 + 1] > py.Value.Logits[s * 2] ? 1 : 0;
                    if (gpuArg == pyArg) pyAgree++;
                }
                Console.WriteLine($"  argmax agreement {backend}-vs-PyTorch: {pyAgree}/{n}");
            }
        }
        else
        {
            Console.WriteLine($"  (PyTorch fixture compare_distilbert_sst_py.bin not found; {backend}-vs-CPU gate only)");
        }
        Console.WriteLine();

        Console.WriteLine($"GATE: {GateVerdict(stats)} (argmax {argmaxAgree}/{n})");
        return 0;
    }

    static string GateVerdict((double MaxAbs, double MaxRel, int Violations, int Total) stats)
        => stats.Violations == 0 ? $"PASS (maxAbs {stats.MaxAbs:E3}, maxRel {stats.MaxRel:E3}, {stats.Violations} violations)" : $"FAIL ({stats.Violations} violations, maxRel {stats.MaxRel:E3})";

    static int RunDistilBertSstInference(Dictionary<string, (float[] Data, int[] Shape)> tensors)
    {
        Console.WriteLine("=== DistilBERT SST-2 Inference ===");
        Console.WriteLine($"Device: CPU (.NET {Environment.Version})");
        Console.WriteLine();

        string modelDir = Path.Combine("samples", "data", "distilbert_sst");
        var config = DistilBertConfig.FromJson(File.ReadAllText(Path.Combine(modelDir, "config.json")));
        Console.WriteLine($"Config: dim={config.Dim}, layers={config.NLayers}, heads={config.NHeads}, hidden={config.HiddenDim}");

        var buildSw = Stopwatch.StartNew();
        var model = DistilBertSst.Load(tensors, modelDir);
        var tokenizer = DistilBertSst.LoadTokenizer(modelDir);
        buildSw.Stop();
        Console.WriteLine($"Model build: {buildSw.ElapsedMilliseconds} ms");

        int totalParams = DistilBertSst.CountParameters(tensors);
        double weightMb = DistilBertSst.WeightMb(tensors);
        Console.WriteLine($"Parameters: {totalParams:N0}");
        Console.WriteLine($"Weights: {weightMb:F1} MB");
        Console.WriteLine();

        string text = "This is a test sentence.";
        Console.WriteLine($"Input text: \"{text}\"");

        model.Eval();
        var fwdSw = Stopwatch.StartNew();
        var logits = DistilBertSst.PredictLogits(model, tokenizer, text, maxLen: 128);
        fwdSw.Stop();
        var (argMax, probs) = DistilBertSst.Softmax(logits);

        Console.WriteLine($"Forward: {fwdSw.ElapsedMilliseconds} ms");
        Console.WriteLine($"Logits: [{logits.Data[0]:F6}, {logits.Data[1]:F6}]");
        Console.WriteLine($"Softmax: [NEGATIVE {probs[0] * 100:F1}%, POSITIVE {probs[1] * 100:F1}%]");
        Console.WriteLine($"Sentiment: {DistilBertSst.Label(argMax)} ({probs[argMax] * 100:F1}%)");
        Console.WriteLine();

        return 0;
    }

    static int RunDistilBertSstPredict(Dictionary<string, (float[] Data, int[] Shape)> tensors)
    {
        Console.WriteLine("=== DistilBERT SST-2 Interactive Sentiment ===");
        Console.WriteLine($"Device: CPU (.NET {Environment.Version})");
        Console.WriteLine();

        string modelDir = Path.Combine("samples", "data", "distilbert_sst");
        var buildSw = Stopwatch.StartNew();
        var model = DistilBertSst.Load(tensors, modelDir);
        var tokenizer = DistilBertSst.LoadTokenizer(modelDir);
        buildSw.Stop();
        Console.WriteLine($"Model build: {buildSw.ElapsedMilliseconds} ms");
        Console.WriteLine();
        Console.WriteLine("Type a movie review and press Enter (or 'quit' to exit).\n");

        string? line;
        while ((line = Console.ReadLine()) != null)
        {
            line = line.Trim();
            if (string.IsNullOrEmpty(line) || line.Equals("quit", StringComparison.OrdinalIgnoreCase))
                break;

            var sw = Stopwatch.StartNew();
            var logits = DistilBertSst.PredictLogits(model, tokenizer, line, maxLen: 128);
            var (argMax, probs) = DistilBertSst.Softmax(logits);
            sw.Stop();

            Console.WriteLine($"  Sentiment: {DistilBertSst.Label(argMax)} ({probs[argMax] * 100:F1}%)  [{sw.ElapsedMilliseconds} ms]");
        }

        return 0;
    }

    internal static int RunDistilBertSstCompare(Dictionary<string, (float[] Data, int[] Shape)> tensors)
    {
        Console.WriteLine("=== DistilBERT SST-2 Compare ===");
        Console.WriteLine($"Device: CPU (.NET {Environment.Version})");
        Console.WriteLine();

        string modelDir = Path.Combine("samples", "data", "distilbert_sst");
        string csPath = DistilBertSst.LabelsPath;
        string pyPath = Path.Combine("samples", "data", "compare_distilbert_sst_py.bin");

        Console.WriteLine($"Sentences ({DistilBertSst.CompareSentences.Length}):");
        for (int i = 0; i < DistilBertSst.CompareSentences.Length; i++)
            Console.WriteLine($"  [{i}] {DistilBertSst.CompareSentences[i]}");
        Console.WriteLine();

        DistilBertSst.SaveCompareOutput(tensors, modelDir, csPath);
        DistilBertSst.PrintCompareDiff(pyPath, csPath, DistilBertSst.CompareSentences.Length);

        return 0;
    }

    static int RunSmolLM(Dictionary<string, (float[] Data, int[] Shape)> tensors, string? adapterPath = null, string? mergeAdapterPath = null)
        => RunSmolLMCore<float, float>(tensors, PrecisionName(typeof(float)), adapterPath, mergeAdapterPath);

    static int RunSmolLM(Dictionary<string, (BFloat16[] Data, int[] Shape)> tensors, string? adapterPath = null, string? mergeAdapterPath = null)
        => RunSmolLMCore<BFloat16, BFloat16>(tensors, PrecisionName(typeof(BFloat16)), adapterPath, mergeAdapterPath);

    static int RunSmolLM(Dictionary<string, (Half[] Data, int[] Shape)> tensors, string? adapterPath = null, string? mergeAdapterPath = null)
        => RunSmolLMCore<Half, Half>(tensors, PrecisionName(typeof(Half)), adapterPath, mergeAdapterPath);

    /// <summary>SmolLM's default run: BF16 weights exactly as shipped, F32 activations.</summary>
    static int RunSmolLMNative(Dictionary<string, (BFloat16[] Data, int[] Shape)> tensors, string? adapterPath = null, string? mergeAdapterPath = null)
        => RunSmolLMCore<float, BFloat16>(tensors, NativeSmolLMPrecision, adapterPath, mergeAdapterPath);

    /// <summary>Display name for a native SmolLM run: the storage dtype and the compute dtype both appear.</summary>
    const string NativeSmolLMPrecision = "BFloat16 storage / F32 compute";

    static string PrecisionName(Type t)
        => t == typeof(BFloat16) ? "BFloat16"
         : t == typeof(Half) ? "Half"
         : "F32";

    static int RunSmolLMCore<TModel, TWeight>(Dictionary<string, (TWeight[] Data, int[] Shape)> tensors, string precisionName,
        string? adapterPath = null, string? mergeAdapterPath = null)
        where TModel : struct, IFloatingPointIeee754<TModel>
        where TWeight : struct, IFloatingPointIeee754<TWeight>
    {
        // The narrow 16-bit paths (BFloat16/Half) run through the Phase-1 SIMD widen-compute-narrow
        // kernels by default; the scalar A/B is the 'ab' mode's own business, not this run's.
        RunSmolLMGenerate<TModel, TWeight>(tensors, precisionName, adapterPath, mergeAdapterPath);
        return 0;
    }

    static void ApplySmolLmAdapter<TModel, TWeight>(LlamaForCausalLM<TModel, TWeight> model, string? adapterPath, string? mergeAdapterPath)
        where TModel : struct, IFloatingPointIeee754<TModel>
        where TWeight : struct, IFloatingPointIeee754<TWeight>
    {
        if (string.IsNullOrWhiteSpace(adapterPath) && string.IsNullOrWhiteSpace(mergeAdapterPath))
            return;
        if (typeof(TModel) != typeof(float))
            throw new NotSupportedException("LoRA adapter loading requires float compute type (use --precision f32 or --precision native).");

        if (!string.IsNullOrWhiteSpace(adapterPath) && string.IsNullOrWhiteSpace(mergeAdapterPath))
        {
            Console.WriteLine($"Applying LoRA adapter from {adapterPath}...");
            var artifact = LoraAdapterIO.LoadAuto(adapterPath);
            var adapters = ((LlamaForCausalLM<float, TWeight>)(object)model).AttachLora(artifact);
            LoraCpuApplier.Apply(adapters, artifact);
            Console.WriteLine("  Adapter applied.");
        }

        if (!string.IsNullOrWhiteSpace(mergeAdapterPath))
        {
            Console.WriteLine($"Merging LoRA adapter from {mergeAdapterPath}...");
            var artifact = LoraAdapterIO.LoadAuto(mergeAdapterPath);
            var floatModel = (LlamaForCausalLM<float, TWeight>)(object)model;
            var adapters = floatModel.AttachLora(artifact);
            LoraCpuApplier.Apply(adapters, artifact);
            floatModel.MergeAllAdapters();
            Console.WriteLine("  Adapter merged into base weights.");
        }
    }

    static Dictionary<string, (BFloat16[] Data, int[] Shape)> MaterializeMergedSmolLmBf16(
        LlamaConfig config,
        Dictionary<string, (BFloat16[] Data, int[] Shape)> baseTensors,
        string adapterPath)
    {
        var artifact = LoraAdapterIO.LoadAuto(adapterPath);
        var cpuModel = LlamaLoader.Load<float, BFloat16>(config, CloneBf16TensorDict(baseTensors));
        var adapters = cpuModel.AttachLora(artifact);
        LoraCpuApplier.Apply(adapters, artifact);
        cpuModel.MergeAllAdapters();
        return cpuModel.ExportToTensorDict(baseTensors);
    }

    static Dictionary<string, (float[] Data, int[] Shape)> MaterializeMergedSmolLmF32(
        LlamaConfig config,
        Dictionary<string, (float[] Data, int[] Shape)> baseTensors,
        string adapterPath)
    {
        var artifact = LoraAdapterIO.LoadAuto(adapterPath);
        var cpuModel = LlamaLoader.Load<float, float>(config, CloneF32TensorDict(baseTensors));
        var adapters = cpuModel.AttachLora(artifact);
        LoraCpuApplier.Apply(adapters, artifact);
        cpuModel.MergeAllAdapters();
        return cpuModel.ExportToTensorDict(baseTensors);
    }

    static Dictionary<string, (BFloat16[] Data, int[] Shape)> CloneBf16TensorDict(Dictionary<string, (BFloat16[] Data, int[] Shape)> src)
    {
        var dst = new Dictionary<string, (BFloat16[] Data, int[] Shape)>(src.Count, StringComparer.Ordinal);
        foreach (var (key, value) in src)
            dst[key] = ((BFloat16[])value.Data.Clone(), (int[])value.Shape.Clone());
        return dst;
    }

    static Dictionary<string, (float[] Data, int[] Shape)> CloneF32TensorDict(Dictionary<string, (float[] Data, int[] Shape)> src)
    {
        var dst = new Dictionary<string, (float[] Data, int[] Shape)>(src.Count, StringComparer.Ordinal);
        foreach (var (key, value) in src)
            dst[key] = ((float[])value.Data.Clone(), (int[])value.Shape.Clone());
        return dst;
    }

    // ----------------------------------------------------------------------------------
    // Synthetic (fabricated-weights) SmolLM benchmark — no checkpoint required.
    // ----------------------------------------------------------------------------------

    static int RunSmolLMSyntheticBenchmark<TModel, TWeight>()
        where TModel : struct, IFloatingPointIeee754<TModel>
        where TWeight : struct, IFloatingPointIeee754<TWeight>
    {
        bool narrow = typeof(TWeight) == typeof(BFloat16) || typeof(TWeight) == typeof(Half);
        bool priorDisable = NivaraPrimitives.DisableWidenSimd;
        try
        {
            string precisionName = (typeof(TModel), typeof(TWeight)) switch
            {
                (var m, var w) when m == typeof(float) && w == typeof(BFloat16) => NativeSmolLMPrecision,
                _ => PrecisionName(typeof(TWeight)),
            };
            Console.WriteLine("=== SmolLM-135M (synthetic weights): KV-cache decode benchmark ===");
            Console.WriteLine($"Device: CPU (.NET {Environment.Version})  Precision: {precisionName}");

            var tensors = Qwen.SynthesizeTensors<TWeight>(SmolLMSyntheticConfig);

            var buildSw = Stopwatch.StartNew();
            var model = LlamaLoader.Load<TModel, TWeight>(SmolLMSyntheticConfig, tensors);
            Qwen.MaybeQuantizeToInt8(model);
            buildSw.Stop();
            Console.WriteLine($"Model build: {buildSw.ElapsedMilliseconds} ms");
            Console.WriteLine();

            uint rng = 0x9E3779B9;
            var promptIds = new int[64];
            for (int i = 0; i < promptIds.Length; i++)
            {
                rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
                promptIds[i] = (int)(rng % (uint)SmolLMSyntheticConfig.VocabSize);
            }
            const int MaxNewTokens = 32;

            var warmup = RunSmolLMGeneration(model, promptIds, SmolLMSyntheticConfig, MaxNewTokens);
            double warmupDecodeTokS = warmup.DecodeMs > 0 ? warmup.Generated * 1000.0 / warmup.DecodeMs : 0;
            Console.WriteLine($"Warmup: {warmup.Milliseconds} ms ({warmup.Generated} tokens, prefill {warmup.PrefillMs} ms, decode {warmup.DecodeMs} ms, {warmupDecodeTokS:F2} tok/s)");

            var runs = new (long Ms, int Generated, long PrefillMs, long DecodeMs)[3];
            for (int i = 0; i < 3; i++)
            {
                var timing = RunSmolLMGeneration(model, promptIds, SmolLMSyntheticConfig, MaxNewTokens);
                runs[i] = (timing.Milliseconds, timing.Generated, timing.PrefillMs, timing.DecodeMs);
                double decodeTokS = timing.DecodeMs > 0 ? timing.Generated * 1000.0 / timing.DecodeMs : 0;
                Console.WriteLine($"Run {i + 1}: {timing.Milliseconds} ms ({timing.Generated} tokens, " +
                                  $"{timing.Generated * 1000.0 / Math.Max(1, timing.Milliseconds):F2} tok/s, " +
                                  $"prefill {timing.PrefillMs} ms, decode {timing.DecodeMs} ms, {decodeTokS:F2} tok/s)");
            }
            Array.Sort(runs, (a, b) => a.Ms.CompareTo(b.Ms));
            var median = runs[1];
            double medianDecodeTokS = median.DecodeMs > 0 ? median.Generated * 1000.0 / median.DecodeMs : 0;
            Console.WriteLine();
            Console.WriteLine($"Median: {median.Ms} ms ({median.Generated} tokens, " +
                              $"{median.Generated * 1000.0 / Math.Max(1, median.Ms):F2} tok/s, " +
                              $"prefill {median.PrefillMs} ms, decode {median.DecodeMs} ms, {medianDecodeTokS:F2} tok/s)");
            return 0;
        }
        finally
        {
            AppContext.SetSwitch("Nivara.Primitives.DisableWidenSimd", priorDisable);
        }
    }

    static int RunSmolLMSyntheticAb<T>() where T : struct, IFloatingPointIeee754<T>
    {
        string precisionName = PrecisionName(typeof(T));
        bool narrow = typeof(T) == typeof(BFloat16) || typeof(T) == typeof(Half);
        Console.WriteLine($"=== SmolLM-135M (synthetic weights): A/B Scalar vs SIMD Widen ({precisionName}) ===");
        Console.WriteLine($"Device: CPU (.NET {Environment.Version})  Precision: {precisionName}");
        if (!narrow)
            Console.WriteLine("Note: F32 widening is transparent (no-op). Timing differences are noise.");
        Console.WriteLine();

        var tensors = Qwen.SynthesizeTensors<T>(SmolLMSyntheticConfig);

        var buildSw = Stopwatch.StartNew();
        var model = LlamaLoader.Load<T, T>(SmolLMSyntheticConfig, tensors);
        buildSw.Stop();
        Console.WriteLine($"Model build: {buildSw.ElapsedMilliseconds} ms");
        Console.WriteLine();

        uint rng = 0x9E3779B9;
        var promptIds = new int[64];
        for (int i = 0; i < promptIds.Length; i++)
        {
            rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
            promptIds[i] = (int)(rng % (uint)SmolLMSyntheticConfig.VocabSize);
        }
        const int MaxNewTokens = 32;

        if (typeof(T) == typeof(Half))
        {
            Console.WriteLine("Note: Half (fp16) is unsupported for SmolLM generation (NaN logits).");
            Console.WriteLine();
            AppContext.SetSwitch("Nivara.Primitives.DisableWidenSimd", false);
            var fallback = RunSmolLMGeneration(model, promptIds, SmolLMSyntheticConfig, MaxNewTokens);
            Console.WriteLine($"Generated {fallback.Generated} tokens in {fallback.Milliseconds} ms " +
                              $"({fallback.Generated * 1000.0 / Math.Max(1, fallback.Milliseconds):F2} tok/s)");
            AppContext.SetSwitch("Nivara.Primitives.DisableWidenSimd", true);
            return 0;
        }

        // Warmup.
        AppContext.SetSwitch("Nivara.Primitives.DisableWidenSimd", true);
        RunSmolLMGeneration(model, promptIds, SmolLMSyntheticConfig, MaxNewTokens);

        AppContext.SetSwitch("Nivara.Primitives.DisableWidenSimd", true);
        var scalar = RunSmolLMGeneration(model, promptIds, SmolLMSyntheticConfig, MaxNewTokens);
        double scalarDecodeTokS = scalar.DecodeMs > 0 ? scalar.Generated * 1000.0 / scalar.DecodeMs : 0;
        Console.WriteLine($"Scalar:  {scalar.Milliseconds} ms  ({scalar.Generated} tokens, " +
                          $"{scalar.Generated * 1000.0 / Math.Max(1, scalar.Milliseconds):F2} tok/s, " +
                          $"prefill {scalar.PrefillMs} ms, decode {scalar.DecodeMs} ms, {scalarDecodeTokS:F2} tok/s)");

        AppContext.SetSwitch("Nivara.Primitives.DisableWidenSimd", false);
        var widened = RunSmolLMGeneration(model, promptIds, SmolLMSyntheticConfig, MaxNewTokens);
        double widenDecodeTokS = widened.DecodeMs > 0 ? widened.Generated * 1000.0 / widened.DecodeMs : 0;
        Console.WriteLine($"Widen:   {widened.Milliseconds} ms  ({widened.Generated} tokens, " +
                          $"{widened.Generated * 1000.0 / Math.Max(1, widened.Milliseconds):F2} tok/s, " +
                          $"prefill {widened.PrefillMs} ms, decode {widened.DecodeMs} ms, {widenDecodeTokS:F2} tok/s)");
        AppContext.SetSwitch("Nivara.Primitives.DisableWidenSimd", true);

        Console.WriteLine();
        double ratio = scalar.Milliseconds > 0 ? (double)scalar.Milliseconds / widened.Milliseconds : 0;
        Console.WriteLine($"Scalar/Widen ratio: {ratio:F2}x  (values > 1 mean widen is faster)");
        Console.WriteLine();
        return 0;
    }

    static int RunSmolLMSyntheticBenchmarkSilk(bool bf16 = false, Nivara.Silk.SilkFlashDecodeMode flashDecodeMode = Nivara.Silk.SilkFlashDecodeMode.Off, int flashDecodeKvChunkSize = 256)
    {
        string precisionName = bf16 ? "BFloat16 storage / F32 compute" : "F32";
        Console.WriteLine("=== SmolLM-135M (synthetic weights): KV-cache decode benchmark -- Silk ===");
        Console.WriteLine($"Device: Silk  Precision: {precisionName}  FlashDecode: {flashDecodeMode} (kvChunk={flashDecodeKvChunkSize})");
        var config = SmolLMSyntheticConfig;
        var buildSw = Stopwatch.StartNew();
        Nivara.Silk.SilkSmolLMSession session;
        if (bf16)
        {
            var tensors = Qwen.SynthesizeTensors<System.Numerics.BFloat16>(config);
            session = new Nivara.Silk.SilkSmolLMSession(ToSilkConfig(config), tensors, enableQueueProfiling: false, Program.ResolvedQuantization, flashDecodeMode, flashDecodeKvChunkSize);
        }
        else
        {
            var tensors = Qwen.SynthesizeTensors(config);
            session = new Nivara.Silk.SilkSmolLMSession(ToSilkConfig(config), tensors, enableQueueProfiling: false, Program.ResolvedQuantization, flashDecodeMode, flashDecodeKvChunkSize);
        }
        buildSw.Stop();
        using (session)
        {
            Console.WriteLine($"Device: {session.DeviceDescription}  Vocab: {config.VocabSize}");
            Console.WriteLine($"Model build: {buildSw.ElapsedMilliseconds} ms");
            Console.WriteLine();

            uint rng = 0x9E3779B9;
            var promptIds = new int[64];
            for (int i = 0; i < promptIds.Length; i++)
            {
                rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
                promptIds[i] = (int)(rng % (uint)config.VocabSize);
            }
            const int MaxNewTokens = 32;

            var warmup = RunSmolLMGenerationSilk(session, promptIds, config, MaxNewTokens);
            double warmupDecodeTokS = warmup.DecodeMs > 0 ? warmup.Generated * 1000.0 / warmup.DecodeMs : 0;
            Console.WriteLine($"Warmup: {warmup.Milliseconds} ms ({warmup.Generated} tokens, prefill {warmup.PrefillMs} ms, decode {warmup.DecodeMs} ms, {warmupDecodeTokS:F2} tok/s)");

            var runs = new (long Ms, int Generated, long PrefillMs, long DecodeMs)[3];
            for (int i = 0; i < 3; i++)
            {
                var timing = RunSmolLMGenerationSilk(session, promptIds, config, MaxNewTokens);
                runs[i] = (timing.Milliseconds, timing.Generated, timing.PrefillMs, timing.DecodeMs);
                double decodeTokS = timing.DecodeMs > 0 ? timing.Generated * 1000.0 / timing.DecodeMs : 0;
                Console.WriteLine($"Run {i + 1}: {timing.Milliseconds} ms ({timing.Generated} tokens, " +
                                  $"{timing.Generated * 1000.0 / Math.Max(1, timing.Milliseconds):F2} tok/s, " +
                                  $"prefill {timing.PrefillMs} ms, decode {timing.DecodeMs} ms, {decodeTokS:F2} tok/s)");
            }
            Array.Sort(runs, (a, b) => a.Ms.CompareTo(b.Ms));
            var median = runs[1];
            double medianDecodeTokS = median.DecodeMs > 0 ? median.Generated * 1000.0 / median.DecodeMs : 0;
            Console.WriteLine();
            Console.WriteLine($"Median: {median.Ms} ms ({median.Generated} tokens, " +
                              $"{median.Generated * 1000.0 / Math.Max(1, median.Ms):F2} tok/s, " +
                              $"prefill {median.PrefillMs} ms, decode {median.DecodeMs} ms, {medianDecodeTokS:F2} tok/s)");
            return 0;
        }
    }

    static int RunSmolLMSyntheticProfile<TModel, TWeight>()
        where TModel : struct, IFloatingPointIeee754<TModel>
        where TWeight : struct, IFloatingPointIeee754<TWeight>
    {
        string precisionName = (typeof(TModel), typeof(TWeight)) switch
        {
            (var m, var w) when m == typeof(float) && w == typeof(BFloat16) => NativeSmolLMPrecision,
            _ => PrecisionName(typeof(TWeight)),
        };
        Console.WriteLine("=== SmolLM-135M (synthetic weights): decode profile ===");
        Console.WriteLine($"Device: CPU (.NET {Environment.Version})  Precision: {precisionName}");
        Console.WriteLine("Note: kernel-dispatch profiling is Silk-only; reporting CPU decode timing.");

        var tensors = Qwen.SynthesizeTensors<TWeight>(SmolLMSyntheticConfig);
        var buildSw = Stopwatch.StartNew();
        var model = LlamaLoader.Load<TModel, TWeight>(SmolLMSyntheticConfig, tensors);
        buildSw.Stop();
        Console.WriteLine($"Model build: {buildSw.ElapsedMilliseconds} ms");
        Console.WriteLine();

        var promptIds = SmolLMSyntheticPrompt();
        const int MaxNewTokens = 32;
        var warmup = RunSmolLMGeneration(model, promptIds, SmolLMSyntheticConfig, MaxNewTokens);
        Console.WriteLine($"Warmup: {warmup.Milliseconds} ms ({warmup.Generated} tokens, prefill {warmup.PrefillMs} ms, decode {warmup.DecodeMs} ms)");
        var timing = RunSmolLMGeneration(model, promptIds, SmolLMSyntheticConfig, MaxNewTokens);
        double decodeTokS = timing.DecodeMs > 0 ? timing.Generated * 1000.0 / timing.DecodeMs : 0;
        Console.WriteLine($"Profile run: {timing.Milliseconds} ms ({timing.Generated} tokens, prefill {timing.PrefillMs} ms, decode {timing.DecodeMs} ms, {decodeTokS:F2} tok/s)");
        Console.WriteLine("CPU dispatch profile: N/A (Silk-only)");
        return 0;
    }

    static int RunSmolLMSyntheticProfileSilk(bool bf16 = false, Nivara.Silk.SilkFlashDecodeMode flashDecodeMode = Nivara.Silk.SilkFlashDecodeMode.Off, int flashDecodeKvChunkSize = 256)
    {
        string precisionName = bf16 ? "BFloat16 storage / F32 compute" : "F32";
        Console.WriteLine("=== SmolLM-135M (synthetic weights): decode profile -- Silk ===");
        Console.WriteLine($"Device: Silk  Precision: {precisionName}  FlashDecode: {flashDecodeMode} (kvChunk={flashDecodeKvChunkSize})");
        var config = SmolLMSyntheticConfig;
        var buildSw = Stopwatch.StartNew();
        Nivara.Silk.SilkSmolLMSession session;
        if (bf16)
        {
            var tensors = Qwen.SynthesizeTensors<System.Numerics.BFloat16>(config);
            session = new Nivara.Silk.SilkSmolLMSession(ToSilkConfig(config), tensors, enableQueueProfiling: false, Program.ResolvedQuantization, flashDecodeMode, flashDecodeKvChunkSize);
        }
        else
        {
            var tensors = Qwen.SynthesizeTensors(config);
            session = new Nivara.Silk.SilkSmolLMSession(ToSilkConfig(config), tensors, enableQueueProfiling: false, Program.ResolvedQuantization, flashDecodeMode, flashDecodeKvChunkSize);
        }
        buildSw.Stop();

        using (session)
        {
            Console.WriteLine($"Device: {session.DeviceDescription}  Vocab: {config.VocabSize}");
            Console.WriteLine($"Model build: {buildSw.ElapsedMilliseconds} ms");
            Console.WriteLine();

            var promptIds = SmolLMSyntheticPrompt();
            const int MaxNewTokens = 32;
            var warmup = RunSmolLMGenerationSilk(session, promptIds, config, MaxNewTokens);
            double warmupDecodeTokS = warmup.DecodeMs > 0 ? warmup.Generated * 1000.0 / warmup.DecodeMs : 0;
            Console.WriteLine($"Steady-state warmup (no per-phase sync): {warmupDecodeTokS:F2} tok/s, {warmup.Generated * 1000.0 / Math.Max(1, warmup.DecodeMs):F2} ms/token decode, {warmup.Milliseconds} ms total ({warmup.Generated} tokens, prefill {warmup.PrefillMs} ms, decode {warmup.DecodeMs} ms)");

            session.ProfilingEnabled = true;
            session.ResetDecodeProfile();
            var timing = RunSmolLMGenerationSilk(session, promptIds, config, MaxNewTokens);
            var profile = session.GetDecodeProfile();
            session.ProfilingEnabled = false;

            double decodeTokS = timing.DecodeMs > 0 ? timing.Generated * 1000.0 / timing.DecodeMs : 0;
            Console.WriteLine($"Profiled run (per-phase Finish sync, attribution only): {decodeTokS:F2} tok/s, {1000.0 / Math.Max(0.001, decodeTokS):F2} ms/token decode, {timing.Milliseconds} ms total ({timing.Generated} tokens, prefill {timing.PrefillMs} ms, decode {timing.DecodeMs} ms)");
            PrintSilkDecodeProfile(profile);
            return 0;
        }
    }

    static int[] SmolLMSyntheticPrompt()
    {
        uint rng = 0x9E3779B9;
        var promptIds = new int[64];
        for (int i = 0; i < promptIds.Length; i++)
        {
            rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
            promptIds[i] = (int)(rng % (uint)SmolLMSyntheticConfig.VocabSize);
        }
        return promptIds;
    }

    static void PrintSilkDecodeProfile(Nivara.Silk.SilkDecodeProfile profile, string? qkvDispatchSummary = null, string? mlpDispatchSummary = null)
    {
        Console.WriteLine();
        Console.WriteLine("Decode profile (cached decode tokens only, per-phase Finish sync):");
        Console.WriteLine($"  Throughput: {profile.TokPerSec:F2} tok/s ({profile.MsPerToken:F2} ms/token, profiled)");
        Console.WriteLine($"  Tokens: {profile.TokenCount}");
        Console.WriteLine($"  Kernel dispatches: {profile.KernelDispatches} ({profile.DispatchesPerToken:F2}/token)");
        Console.WriteLine($"  Queue copies: {profile.QueueCopies}");
        Console.WriteLine($"  Total profiled: {profile.TotalMs:F2} ms");
        PrintProfilePhase("Embed", profile.EmbedMs, profile.TokenCount);
        PrintProfilePhase("QKV norm+proj", profile.QkvMs, profile.TokenCount);
        PrintProfilePhase("Rotary", profile.RotaryMs, profile.TokenCount);
        PrintProfilePhase("Cache copy", profile.CacheCopyMs, profile.TokenCount);
        PrintProfilePhase("Attention+O proj", profile.AttentionOProjMs, profile.TokenCount);
        PrintProfilePhase("  Attention", profile.AttentionMs, profile.TokenCount);
        PrintProfilePhase("  O proj", profile.OProjMs, profile.TokenCount);
        PrintProfilePhase("MLP", profile.MlpMs, profile.TokenCount);
        PrintProfilePhase("  Gate+up (SwiGLU)", profile.MlpGateUpMs, profile.TokenCount);
        PrintProfilePhase("  Down proj", profile.MlpDownMs, profile.TokenCount);
        PrintProfilePhase("Final norm+LM head", profile.FinalNormLmHeadMs, profile.TokenCount);
        PrintProfilePhase("Argmax", profile.ArgmaxMs, profile.TokenCount);
        if (!string.IsNullOrWhiteSpace(qkvDispatchSummary))
            Console.WriteLine($"  {qkvDispatchSummary}");
        if (!string.IsNullOrWhiteSpace(mlpDispatchSummary))
            Console.WriteLine($"  {mlpDispatchSummary}");
    }

    static void PrintProfilePhase(string name, double ms, int tokens)
    {
        double perToken = tokens > 0 ? ms / tokens : 0;
        Console.WriteLine($"  {name,-18} {ms,10:F2} ms  {perToken,8:F3} ms/token");
    }

    static Nivara.Silk.SmolLMConfig ToSilkConfig(LlamaConfig config) => new()
    {
        HiddenSize = config.HiddenSize,
        NumHiddenLayers = config.NumHiddenLayers,
        NumAttentionHeads = config.NumAttentionHeads,
        NumKeyValueHeads = config.NumKeyValueHeads,
        IntermediateSize = config.IntermediateSize,
        VocabSize = config.VocabSize,
        MaxPositionEmbeddings = config.MaxPositionEmbeddings,
        RmsNormEps = config.RmsNormEps,
        RopeTheta = config.RopeTheta,
        AttentionBias = config.AttentionBias,
    };

    static int RunSmolLMSilk(Dictionary<string, (float[] Data, int[] Shape)> tensors, Nivara.Silk.SilkFlashDecodeMode flashDecodeMode = Nivara.Silk.SilkFlashDecodeMode.Off, int flashDecodeKvChunkSize = 256,
        string? adapterPath = null, string? mergeAdapterPath = null)
    {
        Console.WriteLine("=== SmolLM-135M Causal LM (F32, Silk) ===");
        var modelDir = Path.Combine("samples", "data", "smollm-135m");
        var (config, tokenizer) = LlamaLoader.LoadConfigAndTokenizer(modelDir);

        var buildSw = Stopwatch.StartNew();
        using var session = new Nivara.Silk.SilkSmolLMSession(ToSilkConfig(config), tensors, enableQueueProfiling: false, Program.ResolvedQuantization, flashDecodeMode, flashDecodeKvChunkSize);
        if (!string.IsNullOrWhiteSpace(mergeAdapterPath))
        {
            Console.WriteLine($"Merging LoRA adapter from {mergeAdapterPath} on Silk...");
            session.LoadAdapterBundle(mergeAdapterPath);
            session.MergeLoadedAdapter();
            Console.WriteLine("  Adapter merged into Silk runtime weights.");
        }
        if (!string.IsNullOrWhiteSpace(adapterPath) && string.IsNullOrWhiteSpace(mergeAdapterPath))
        {
            Console.WriteLine($"Applying LoRA adapter from {adapterPath}...");
            session.LoadAdapterBundle(adapterPath);
            Console.WriteLine("  Adapter applied.");
        }
        else if (!string.IsNullOrWhiteSpace(adapterPath) && !string.IsNullOrWhiteSpace(mergeAdapterPath))
        {
            Console.Error.WriteLine("Warning: both --adapter and --merge-adapter were set; using --merge-adapter (runtime --adapter skipped).");
        }
        buildSw.Stop();
        Console.WriteLine($"Device: {session.DeviceDescription}  Precision: F32");
        Console.WriteLine($"Config: hidden={config.HiddenSize}, layers={config.NumHiddenLayers}, " +
                          $"heads={config.NumAttentionHeads}, kvHeads={config.NumKeyValueHeads}, " +
                          $"intermediate={config.IntermediateSize}");
        Console.WriteLine($"FlashDecode: {flashDecodeMode} (kvChunk={flashDecodeKvChunkSize})");
        Console.WriteLine($"Model build: {buildSw.ElapsedMilliseconds} ms");

        ConsumeGeneratedSilk(session, modelDir, tokenizer, config, "F32");
        return 0;
    }

    static int RunSmolLMSilk(Dictionary<string, (BFloat16[] Data, int[] Shape)> tensors, Nivara.Silk.SilkFlashDecodeMode flashDecodeMode = Nivara.Silk.SilkFlashDecodeMode.Off, int flashDecodeKvChunkSize = 256,
        string? adapterPath = null, string? mergeAdapterPath = null)
    {
        Console.WriteLine("=== SmolLM-135M Causal LM (BFloat16, Silk) ===");
        var modelDir = Path.Combine("samples", "data", "smollm-135m");
        var (config, tokenizer) = LlamaLoader.LoadConfigAndTokenizer(modelDir);

        var buildSw = Stopwatch.StartNew();
        using var session = new Nivara.Silk.SilkSmolLMSession(ToSilkConfig(config), tensors, enableQueueProfiling: false, Program.ResolvedQuantization, flashDecodeMode, flashDecodeKvChunkSize);
        if (!string.IsNullOrWhiteSpace(mergeAdapterPath))
        {
            Console.WriteLine($"Merging LoRA adapter from {mergeAdapterPath} on Silk...");
            session.LoadAdapterBundle(mergeAdapterPath);
            session.MergeLoadedAdapter();
            Console.WriteLine("  Adapter merged into Silk runtime weights.");
        }
        if (!string.IsNullOrWhiteSpace(adapterPath) && string.IsNullOrWhiteSpace(mergeAdapterPath))
        {
            Console.WriteLine($"Applying LoRA adapter from {adapterPath}...");
            session.LoadAdapterBundle(adapterPath);
            Console.WriteLine("  Adapter applied.");
        }
        else if (!string.IsNullOrWhiteSpace(adapterPath) && !string.IsNullOrWhiteSpace(mergeAdapterPath))
        {
            Console.Error.WriteLine("Warning: both --adapter and --merge-adapter were set; using --merge-adapter (runtime --adapter skipped).");
        }
        buildSw.Stop();
        Console.WriteLine($"Device: {session.DeviceDescription}  Precision: BFloat16 storage / F32 compute");
        Console.WriteLine($"Config: hidden={config.HiddenSize}, layers={config.NumHiddenLayers}, " +
                          $"heads={config.NumAttentionHeads}, kvHeads={config.NumKeyValueHeads}, " +
                          $"intermediate={config.IntermediateSize}");
        Console.WriteLine($"FlashDecode: {flashDecodeMode} (kvChunk={flashDecodeKvChunkSize})");
        Console.WriteLine($"Model build: {buildSw.ElapsedMilliseconds} ms");

        ConsumeGeneratedSilk(session, modelDir, tokenizer, config, "BFloat16");
        return 0;
    }

    static (int Generated, long Milliseconds, List<int> Sequence, long PrefillMs, long DecodeMs) RunSmolLMGenerationSilk(
        Nivara.Silk.SilkSmolLMSession session, IReadOnlyList<int> promptIds, LlamaConfig config, int maxNewTokens)
    {
        session.ResetCache();
        var prefillSw = Stopwatch.StartNew();
        int next = session.ForwardPrefillArgmax(promptIds.ToArray());
        prefillSw.Stop();

        int position = promptIds.Count;
        var sequence = new List<int>(promptIds);
        int generated = 0;
        var decodeSw = Stopwatch.StartNew();
        while (generated < maxNewTokens)
        {
            int best = next;
            if (best == config.EosTokenId)
            {
                sequence.Add(best);
                generated++;
                break;
            }
            sequence.Add(best);
            generated++;
            next = session.ForwardCachedArgmax(best, position++);
        }
        decodeSw.Stop();

        long prefillMs = prefillSw.ElapsedMilliseconds;
        long decodeMs = decodeSw.ElapsedMilliseconds;
        return (generated, prefillMs + decodeMs, sequence, prefillMs, decodeMs);
    }

    static void ConsumeGeneratedSilk(
        Nivara.Silk.SilkSmolLMSession session,
        string modelDir,
        Gpt2BpeTokenizer tokenizer,
        LlamaConfig config,
        string precisionName = "F32")
    {
        const string Prompt = "The capital of France is";
        const int MaxNewTokens = 32;

        var promptIds = tokenizer.Encode(Prompt);
        Console.WriteLine($"Prompt: \"{Prompt}\"");
        Console.WriteLine($"Prompt token ids ({promptIds.Count}): [{string.Join(", ", promptIds)}]");
        Console.WriteLine();

        var (generated, genMs, sequence, prefillMs, decodeMs) = RunSmolLMGenerationSilk(session, promptIds, config, MaxNewTokens);
        var generatedIds = sequence.Skip(promptIds.Count).ToList();
        double decodeTokS = decodeMs > 0 ? generated * 1000.0 / decodeMs : 0;

        Console.WriteLine($"Generated {generated} tokens in {genMs} ms " +
                          $"({generated * 1000.0 / Math.Max(1, genMs):F2} tok/s)");
        Console.WriteLine($"  Prefill: {prefillMs} ms  Decode: {decodeMs} ms ({decodeTokS:F2} tok/s)");
        Console.WriteLine($"Generated token ids: [{string.Join(", ", generatedIds)}]");
        if (Program.EmitTokenIds)
            Console.WriteLine($"TOKEN_IDS:[{string.Join(",", generatedIds)}]");
        Console.WriteLine($"Decoded: \"{tokenizer.Decode(sequence)}\"");
        Console.WriteLine();

        var refIds = TryLoadSmolLMReferenceTokenStream(modelDir, precisionName);
        var logitsSequence = (IReadOnlyList<int>)(refIds ?? sequence.ToArray());
        var prefix = new int[logitsSequence.Count - 1];
        for (int i = 0; i < prefix.Length; i++) prefix[i] = logitsSequence[i];
        var lastLogits = session.ForwardLastLogits(prefix);

        CompareSmolLmFixtures(modelDir, promptIds.Count, sequence, lastLogits, precisionName);
    }

    static int BenchmarkSmolLMSilk(Dictionary<string, (float[] Data, int[] Shape)> tensors, Nivara.Silk.SilkFlashDecodeMode flashDecodeMode = Nivara.Silk.SilkFlashDecodeMode.Off, int flashDecodeKvChunkSize = 256,
        string? adapterPath = null, string? mergeAdapterPath = null)
    {
        Console.WriteLine("=== SmolLM-135M Benchmark (F32, Silk) ===");
        var modelDir = Path.Combine("samples", "data", "smollm-135m");
        var (config, tokenizer) = LlamaLoader.LoadConfigAndTokenizer(modelDir);

        var buildSw = Stopwatch.StartNew();
        using var session = new Nivara.Silk.SilkSmolLMSession(ToSilkConfig(config), tensors, enableQueueProfiling: false, Program.ResolvedQuantization, flashDecodeMode, flashDecodeKvChunkSize);
        if (!string.IsNullOrWhiteSpace(mergeAdapterPath))
        {
            Console.WriteLine($"Merging LoRA adapter from {mergeAdapterPath} on Silk...");
            session.LoadAdapterBundle(mergeAdapterPath);
            session.MergeLoadedAdapter();
            Console.WriteLine("  Adapter merged into Silk runtime weights.");
        }
        if (!string.IsNullOrWhiteSpace(adapterPath) && string.IsNullOrWhiteSpace(mergeAdapterPath))
        {
            Console.WriteLine($"Applying LoRA adapter from {adapterPath}...");
            session.LoadAdapterBundle(adapterPath);
            Console.WriteLine("  Adapter applied.");
        }
        else if (!string.IsNullOrWhiteSpace(adapterPath) && !string.IsNullOrWhiteSpace(mergeAdapterPath))
        {
            Console.Error.WriteLine("Warning: both --adapter and --merge-adapter were set; using --merge-adapter (runtime --adapter skipped).");
        }
        buildSw.Stop();
        Console.WriteLine($"Device: {session.DeviceDescription}  Precision: F32");
        Console.WriteLine($"FlashDecode: {flashDecodeMode} (kvChunk={flashDecodeKvChunkSize})");
        Console.WriteLine($"Model build: {buildSw.ElapsedMilliseconds} ms");
        Console.WriteLine();

        const string Prompt = "The capital of France is";
        var promptIds = tokenizer.Encode(Prompt);
        const int MaxNewTokens = 32;

        var warmup = RunSmolLMGenerationSilk(session, promptIds, config, MaxNewTokens);
        double warmupDecodeTokS = warmup.DecodeMs > 0 ? warmup.Generated * 1000.0 / warmup.DecodeMs : 0;
        Console.WriteLine($"Warmup: {warmup.Milliseconds} ms ({warmup.Generated} tokens, prefill {warmup.PrefillMs} ms, decode {warmup.DecodeMs} ms, {warmupDecodeTokS:F2} tok/s)");

        var runs = new (long Ms, int Generated, long PrefillMs, long DecodeMs)[3];
        for (int i = 0; i < 3; i++)
        {
            var timing = RunSmolLMGenerationSilk(session, promptIds, config, MaxNewTokens);
            runs[i] = (timing.Milliseconds, timing.Generated, timing.PrefillMs, timing.DecodeMs);
            double decodeTokS = timing.DecodeMs > 0 ? timing.Generated * 1000.0 / timing.DecodeMs : 0;
            Console.WriteLine($"Run {i + 1}: {timing.Milliseconds} ms ({timing.Generated} tokens, " +
                              $"{timing.Generated * 1000.0 / Math.Max(1, timing.Milliseconds):F2} tok/s, " +
                              $"prefill {timing.PrefillMs} ms, decode {timing.DecodeMs} ms, {decodeTokS:F2} tok/s)");
        }
        Array.Sort(runs, (a, b) => a.Ms.CompareTo(b.Ms));
        var median = runs[1];
        double medianDecodeTokS = median.DecodeMs > 0 ? median.Generated * 1000.0 / median.DecodeMs : 0;
        Console.WriteLine();
        Console.WriteLine($"Median: {median.Ms} ms ({median.Generated} tokens, " +
                          $"{median.Generated * 1000.0 / Math.Max(1, median.Ms):F2} tok/s, " +
                          $"prefill {median.PrefillMs} ms, decode {median.DecodeMs} ms, {medianDecodeTokS:F2} tok/s)");
        return 0;
    }

    static int BenchmarkSmolLMSilk(Dictionary<string, (BFloat16[] Data, int[] Shape)> tensors, Nivara.Silk.SilkFlashDecodeMode flashDecodeMode = Nivara.Silk.SilkFlashDecodeMode.Off, int flashDecodeKvChunkSize = 256,
        string? adapterPath = null, string? mergeAdapterPath = null)
    {
        Console.WriteLine("=== SmolLM-135M Benchmark (BFloat16, Silk) ===");
        var modelDir = Path.Combine("samples", "data", "smollm-135m");
        var (config, tokenizer) = LlamaLoader.LoadConfigAndTokenizer(modelDir);

        var buildSw = Stopwatch.StartNew();
        using var session = new Nivara.Silk.SilkSmolLMSession(ToSilkConfig(config), tensors, enableQueueProfiling: false, Program.ResolvedQuantization, flashDecodeMode, flashDecodeKvChunkSize);
        if (!string.IsNullOrWhiteSpace(mergeAdapterPath))
        {
            Console.WriteLine($"Merging LoRA adapter from {mergeAdapterPath} on Silk...");
            session.LoadAdapterBundle(mergeAdapterPath);
            session.MergeLoadedAdapter();
            Console.WriteLine("  Adapter merged into Silk runtime weights.");
        }
        if (!string.IsNullOrWhiteSpace(adapterPath) && string.IsNullOrWhiteSpace(mergeAdapterPath))
        {
            Console.WriteLine($"Applying LoRA adapter from {adapterPath}...");
            session.LoadAdapterBundle(adapterPath);
            Console.WriteLine("  Adapter applied.");
        }
        else if (!string.IsNullOrWhiteSpace(adapterPath) && !string.IsNullOrWhiteSpace(mergeAdapterPath))
        {
            Console.Error.WriteLine("Warning: both --adapter and --merge-adapter were set; using --merge-adapter (runtime --adapter skipped).");
        }
        buildSw.Stop();
        Console.WriteLine($"Device: {session.DeviceDescription}  Precision: BFloat16 storage / F32 compute");
        Console.WriteLine($"FlashDecode: {flashDecodeMode} (kvChunk={flashDecodeKvChunkSize})");
        Console.WriteLine($"Model build: {buildSw.ElapsedMilliseconds} ms");
        Console.WriteLine();

        const string Prompt = "The capital of France is";
        var promptIds = tokenizer.Encode(Prompt);
        const int MaxNewTokens = 32;

        var warmup = RunSmolLMGenerationSilk(session, promptIds, config, MaxNewTokens);
        double warmupDecodeTokS = warmup.DecodeMs > 0 ? warmup.Generated * 1000.0 / warmup.DecodeMs : 0;
        Console.WriteLine($"Warmup: {warmup.Milliseconds} ms ({warmup.Generated} tokens, prefill {warmup.PrefillMs} ms, decode {warmup.DecodeMs} ms, {warmupDecodeTokS:F2} tok/s)");

        var runs = new (long Ms, int Generated, long PrefillMs, long DecodeMs)[3];
        for (int i = 0; i < 3; i++)
        {
            var timing = RunSmolLMGenerationSilk(session, promptIds, config, MaxNewTokens);
            runs[i] = (timing.Milliseconds, timing.Generated, timing.PrefillMs, timing.DecodeMs);
            double decodeTokS = timing.DecodeMs > 0 ? timing.Generated * 1000.0 / timing.DecodeMs : 0;
            Console.WriteLine($"Run {i + 1}: {timing.Milliseconds} ms ({timing.Generated} tokens, " +
                              $"{timing.Generated * 1000.0 / Math.Max(1, timing.Milliseconds):F2} tok/s, " +
                              $"prefill {timing.PrefillMs} ms, decode {timing.DecodeMs} ms, {decodeTokS:F2} tok/s)");
        }
        Array.Sort(runs, (a, b) => a.Ms.CompareTo(b.Ms));
        var median = runs[1];
        double medianDecodeTokS = median.DecodeMs > 0 ? median.Generated * 1000.0 / median.DecodeMs : 0;
        Console.WriteLine();
        Console.WriteLine($"Median: {median.Ms} ms ({median.Generated} tokens, " +
                          $"{median.Generated * 1000.0 / Math.Max(1, median.Ms):F2} tok/s, " +
                          $"prefill {median.PrefillMs} ms, decode {median.DecodeMs} ms, {medianDecodeTokS:F2} tok/s)");
        return 0;
    }

    static int BenchmarkSmolLM<T>(Dictionary<string, (T[] Data, int[] Shape)> tensors, string? adapterPath = null, string? mergeAdapterPath = null)
        where T : struct, IFloatingPointIeee754<T>
        => BenchmarkSmolLMCore<T, T>(tensors, PrecisionName(typeof(T)), adapterPath, mergeAdapterPath);

    /// <summary>SmolLM's default benchmark: BF16 weights exactly as shipped, F32 activations.</summary>
    static int BenchmarkSmolLMNative(Dictionary<string, (BFloat16[] Data, int[] Shape)> tensors, string? adapterPath = null, string? mergeAdapterPath = null)
        => BenchmarkSmolLMCore<float, BFloat16>(tensors, NativeSmolLMPrecision, adapterPath, mergeAdapterPath);

    static int BenchmarkSmolLMCore<TModel, TWeight>(Dictionary<string, (TWeight[] Data, int[] Shape)> tensors, string precisionName,
        string? adapterPath = null, string? mergeAdapterPath = null)
        where TModel : struct, IFloatingPointIeee754<TModel>
        where TWeight : struct, IFloatingPointIeee754<TWeight>
    {
        Console.WriteLine($"=== SmolLM-135M Benchmark ({precisionName}) ===");
        Console.WriteLine($"Device: CPU (.NET {Environment.Version})  Precision: {precisionName}" +
                          $"  SIMD-widen: {(NivaraPrimitives.DisableWidenSimd ? "off" : "on")}");
        Console.WriteLine();

        var modelDir = Path.Combine("samples", "data", "smollm-135m");
        var (config, tokenizer) = LlamaLoader.LoadConfigAndTokenizer(modelDir);

        var buildSw = Stopwatch.StartNew();
        var model = LlamaLoader.Load<TModel, TWeight>(config, tensors);
        ApplySmolLmAdapter(model, adapterPath, mergeAdapterPath);
        Qwen.MaybeQuantizeToInt8(model);
        buildSw.Stop();
        Console.WriteLine($"Model build: {buildSw.ElapsedMilliseconds} ms");

        int totalParams = tensors.Values.Sum(t => t.Data.Length);
        int bytesPerWeight = typeof(TWeight) == typeof(BFloat16) || typeof(TWeight) == typeof(Half) ? 2 : 4;
        double weightMb = tensors.Values.Sum(t => t.Data.Length * (long)bytesPerWeight) / (1024.0 * 1024.0);
        Console.WriteLine($"Parameters: {totalParams:N0}");
        Console.WriteLine($"Weights ({precisionName}): {weightMb:F1} MB");
        Console.WriteLine();

        const string Prompt = "The capital of France is";
        var promptIds = tokenizer.Encode(Prompt);
        const int MaxNewTokens = 32;

        // Warmup pass (discarded — JIT + cache warming).
        var warmup = RunSmolLMGeneration(model, promptIds, config, MaxNewTokens);
        double warmupDecodeTokS = warmup.DecodeMs > 0 ? warmup.Generated * 1000.0 / warmup.DecodeMs : 0;
        Console.WriteLine($"Warmup: {warmup.Milliseconds} ms ({warmup.Generated} tokens, prefill {warmup.PrefillMs} ms, decode {warmup.DecodeMs} ms, {warmupDecodeTokS:F2} tok/s)");

        // Median-of-3 timed runs (matches samples/NivaraInference/README.md methodology).
        var runs = new (long Ms, int Generated, long PrefillMs, long DecodeMs)[3];
        for (int i = 0; i < 3; i++)
        {
            var timing = RunSmolLMGeneration(model, promptIds, config, MaxNewTokens);
            runs[i] = (timing.Milliseconds, timing.Generated, timing.PrefillMs, timing.DecodeMs);
            double decodeTokS = timing.DecodeMs > 0 ? timing.Generated * 1000.0 / timing.DecodeMs : 0;
            Console.WriteLine($"Run {i + 1}: {timing.Milliseconds} ms ({timing.Generated} tokens, " +
                              $"{timing.Generated * 1000.0 / Math.Max(1, timing.Milliseconds):F2} tok/s, " +
                              $"prefill {timing.PrefillMs} ms, decode {timing.DecodeMs} ms, {decodeTokS:F2} tok/s)");
        }
        Array.Sort(runs, (a, b) => a.Ms.CompareTo(b.Ms));
        var median = runs[1];
        double medianDecodeTokS = median.DecodeMs > 0 ? median.Generated * 1000.0 / median.DecodeMs : 0;
        Console.WriteLine();
        Console.WriteLine($"Median: {median.Ms} ms ({median.Generated} tokens, " +
                          $"{median.Generated * 1000.0 / Math.Max(1, median.Ms):F2} tok/s, " +
                          $"prefill {median.PrefillMs} ms, decode {median.DecodeMs} ms, {medianDecodeTokS:F2} tok/s)");

        return 0;
    }

    /// <summary>
    /// SmolLM A/B comparison: runs one full generation with <c>UseWidenSimd = false</c>
    /// (scalar) then one with <c>UseWidenSimd = true</c> (widen), and prints a
    /// side-by-side table of timing and generated-token counts. Also diffs the
    /// generated-token streams to confirm numerical equivalence. For BF16 this
    /// measures the actual widen-compute-narrow cost; for F32 it is effectively a
    /// no-op control (the toggle is transparent to float).
    /// </summary>
    static int SmolLMAb<T>(Dictionary<string, (T[] Data, int[] Shape)> tensors)
        where T : struct, IFloatingPointIeee754<T>
    {
        string precisionName = PrecisionName(typeof(T));
        bool narrow = typeof(T) == typeof(BFloat16) || typeof(T) == typeof(Half);
        Console.WriteLine($"=== SmolLM-135M A/B: Scalar vs SIMD Widen ({precisionName}) ===");
        Console.WriteLine($"Device: CPU (.NET {Environment.Version})  Precision: {precisionName}");
        if (!narrow)
            Console.WriteLine("Note: F32 widening is transparent (no-op). Timing differences are noise.");
        Console.WriteLine();

        var modelDir = Path.Combine("samples", "data", "smollm-135m");
        var (config, tokenizer) = LlamaLoader.LoadConfigAndTokenizer(modelDir);

        var buildSw = Stopwatch.StartNew();
        var model = LlamaLoader.Load<T, T>(config, tensors);
        Qwen.MaybeQuantizeToInt8(model);
        buildSw.Stop();
        Console.WriteLine($"Model build: {buildSw.ElapsedMilliseconds} ms");

        int totalParams = tensors.Values.Sum(t => t.Data.Length);
        int bytesPerWeight = typeof(T) == typeof(BFloat16) || typeof(T) == typeof(Half) ? 2 : 4;
        double weightMb = tensors.Values.Sum(t => t.Data.Length * (long)bytesPerWeight) / (1024.0 * 1024.0);
        Console.WriteLine($"Parameters: {totalParams:N0}");
        Console.WriteLine($"Weights ({precisionName}): {weightMb:F1} MB");
        Console.WriteLine();

        const string Prompt = "The capital of France is";
        var promptIds = tokenizer.Encode(Prompt);
        const int MaxNewTokens = 32;

        // Half (fp16) is unsupported for SmolLM generation: the 16-bit weights produce
        // NaN logits (see README numerical caveats), so an A/B comparison would be
        // meaningless. Fall back to a single timed generation reporting timing only.
        if (typeof(T) == typeof(Half))
        {
            Console.WriteLine("Note: Half (fp16) is unsupported for SmolLM generation (NaN");
            Console.WriteLine("logits — see README numerical caveats). The A/B comparison is");
            Console.WriteLine("only meaningful for BF16; running a single timed run instead.");
            Console.WriteLine();
            AppContext.SetSwitch("Nivara.Primitives.DisableWidenSimd", false); // narrow auto-enable
            var fallback = RunSmolLMGeneration(model, promptIds, config, MaxNewTokens);
            Console.WriteLine($"Generated {fallback.Generated} tokens in {fallback.Milliseconds} ms " +
                              $"({fallback.Generated * 1000.0 / Math.Max(1, fallback.Milliseconds):F2} tok/s)");
            return 0;
        }

        // Warmup pass (discarded — JIT + cache warming).
        AppContext.SetSwitch("Nivara.Primitives.DisableWidenSimd", true);
        RunSmolLMGeneration(model, promptIds, config, MaxNewTokens);

        // Side A: scalar (UseWidenSimd = false).
        AppContext.SetSwitch("Nivara.Primitives.DisableWidenSimd", true);
        var scalar = RunSmolLMGeneration(model, promptIds, config, MaxNewTokens);
        double scalarDecodeTokS = scalar.DecodeMs > 0 ? scalar.Generated * 1000.0 / scalar.DecodeMs : 0;
        Console.WriteLine($"Scalar:  {scalar.Milliseconds} ms  ({scalar.Generated} tokens, " +
                          $"{scalar.Generated * 1000.0 / Math.Max(1, scalar.Milliseconds):F2} tok/s, " +
                          $"prefill {scalar.PrefillMs} ms, decode {scalar.DecodeMs} ms, {scalarDecodeTokS:F2} tok/s)");

        // Side B: widen (UseWidenSimd = true).
        AppContext.SetSwitch("Nivara.Primitives.DisableWidenSimd", false);
        var widened = RunSmolLMGeneration(model, promptIds, config, MaxNewTokens);
        double widenDecodeTokS = widened.DecodeMs > 0 ? widened.Generated * 1000.0 / widened.DecodeMs : 0;
        Console.WriteLine($"Widen:   {widened.Milliseconds} ms  ({widened.Generated} tokens, " +
                          $"{widened.Generated * 1000.0 / Math.Max(1, widened.Milliseconds):F2} tok/s, " +
                          $"prefill {widened.PrefillMs} ms, decode {widened.DecodeMs} ms, {widenDecodeTokS:F2} tok/s)");
        AppContext.SetSwitch("Nivara.Primitives.DisableWidenSimd", true); // restore safe default

        // Summary.
        Console.WriteLine();
        double ratio = scalar.Milliseconds > 0
            ? (double)scalar.Milliseconds / widened.Milliseconds
            : 0;
        Console.WriteLine($"Scalar/Widen ratio: {ratio:F2}x  " +
                          $"(values > 1 mean widen is faster)");
        Console.WriteLine();

        // Correctness: compare generated-token streams. For narrow types (BFloat16/Half)
        // the scalar fallback computes in reduced precision and legitimately diverges
        // from the numerically-correct widen path, so a match here is not required —
        // it is informational. The widen side's correctness against PyTorch is pinned
        // separately by the compare/generate modes (compare_smollm_py.bin fixtures).
        var scalarIds = scalar.Sequence.Skip(promptIds.Count).ToList();
        var widenIds = widened.Sequence.Skip(promptIds.Count).ToList();
        int match = 0;
        for (int i = 0; i < Math.Min(scalarIds.Count, widenIds.Count); i++)
            if (scalarIds[i] == widenIds[i]) match++;

        Console.WriteLine("Token equivalence (scalar vs widen):");
        Console.WriteLine($"  Generated: scalar={scalarIds.Count}  widen={widenIds.Count}  " +
                          $"match={match}/{Math.Min(scalarIds.Count, widenIds.Count)}");
        if (scalarIds.Count == widenIds.Count && match == scalarIds.Count)
            Console.WriteLine("  ✓ Scalar and widen produced identical token streams");
        else if (!narrow)
            Console.WriteLine($"  ✗ {scalarIds.Count - match} positions differ");
        else
            Console.WriteLine("  (informational) divergence is expected for the reduced-" +
                              "precision scalar fallback; the widen side is the reference-verified path");
        Console.WriteLine();

        Console.WriteLine($"Scalar tokens: [{string.Join(", ", scalarIds)}]");
        Console.WriteLine($"Widen tokens:  [{string.Join(", ", widenIds)}]");

        return 0;
    }

    static (int Generated, long Milliseconds, List<int> Sequence, long PrefillMs, long DecodeMs) RunSmolLMGeneration<TModel, TWeight>(
        LlamaForCausalLM<TModel, TWeight> model, IReadOnlyList<int> promptIds, LlamaConfig config, int maxNewTokens)
        where TModel : struct, IFloatingPointIeee754<TModel>
        where TWeight : struct, IFloatingPointIeee754<TWeight>
    {
        int headDim = config.HiddenSize / config.NumAttentionHeads;
        int kvWidth = config.NumKeyValueHeads * headDim;
        int cacheCapacity = Math.Max(16, promptIds.Count + maxNewTokens);
        using var cache = new LlamaKVCache<TModel>(config.NumHiddenLayers, kvWidth, cacheCapacity);
        var sequence = new List<int>(promptIds);
        int generated = 0;

        var prefillSw = Stopwatch.StartNew();
        var logits = model.ForwardPrefill(promptIds.ToArray(), cache);
        prefillSw.Stop();

        int position = promptIds.Count;
        int vocab = config.VocabSize;
        var decodeSw = Stopwatch.StartNew();
        while (generated < maxNewTokens)
        {
            int next = ArgMaxLastRow(logits, 1, vocab);
            sequence.Add(next);
            generated++;
            if (next == config.EosTokenId)
                break;
            logits = model.ForwardCached(next, position++, cache);
        }
        decodeSw.Stop();

        long prefillMs = prefillSw.ElapsedMilliseconds;
        long decodeMs = decodeSw.ElapsedMilliseconds;
        return (generated, prefillMs + decodeMs, sequence, prefillMs, decodeMs);
    }

    static void RunSmolLMGenerate<TModel, TWeight>(Dictionary<string, (TWeight[] Data, int[] Shape)> tensors, string precisionName,
        string? adapterPath = null, string? mergeAdapterPath = null)
        where TModel : struct, IFloatingPointIeee754<TModel>
        where TWeight : struct, IFloatingPointIeee754<TWeight>
    {
        Console.WriteLine($"=== SmolLM-135M Causal LM ({precisionName}) ===");
        Console.WriteLine($"Device: CPU (.NET {Environment.Version})  Precision: {precisionName}");
        Console.WriteLine();

        var modelDir = Path.Combine("samples", "data", "smollm-135m");
        var (config, tokenizer) = LlamaLoader.LoadConfigAndTokenizer(modelDir);

        var buildSw = Stopwatch.StartNew();
        var model = LlamaLoader.Load<TModel, TWeight>(config, tensors);
        ApplySmolLmAdapter(model, adapterPath, mergeAdapterPath);
        Qwen.MaybeQuantizeToInt8(model);
        buildSw.Stop();
        Console.WriteLine($"Config: hidden={config.HiddenSize}, layers={config.NumHiddenLayers}, " +
                          $"heads={config.NumAttentionHeads}, kvHeads={config.NumKeyValueHeads}, " +
                          $"intermediate={config.IntermediateSize}");
        Console.WriteLine($"Model build: {buildSw.ElapsedMilliseconds} ms");

        int totalParams = tensors.Values.Sum(t => t.Data.Length);
        int bytesPerWeight = typeof(TWeight) == typeof(BFloat16) || typeof(TWeight) == typeof(Half) ? 2 : 4;
        double weightMb = tensors.Values.Sum(t => t.Data.Length * (long)bytesPerWeight) / (1024.0 * 1024.0);
        Console.WriteLine($"Parameters: {totalParams:N0}");
        Console.WriteLine($"Weights ({precisionName}): {weightMb:F1} MB");
        Console.WriteLine();

        ConsumeGenerated(model, modelDir, tokenizer, config, precisionName);
    }

    /// <summary>
    /// Greedy-generates up to <c>maxNewTokens</c> tokens from the fixed SmolLM prompt and,
    /// when the PyTorch reference fixtures are present, diffs the token-id stream and the
    /// final-position logits. Inference-by-default: never enters a <c>GradientUtils.Grad()</c>
    /// scope, so no graph nodes are built.
    /// </summary>
    static void ConsumeGenerated<TModel, TWeight>(
        LlamaForCausalLM<TModel, TWeight> model,
        string modelDir,
        Gpt2BpeTokenizer tokenizer,
        LlamaConfig config,
        string precisionName)
        where TModel : struct, IFloatingPointIeee754<TModel>
        where TWeight : struct, IFloatingPointIeee754<TWeight>
    {
        const string Prompt = "The capital of France is";
        const int MaxNewTokens = 32;

        var promptIds = tokenizer.Encode(Prompt);
        Console.WriteLine($"Prompt: \"{Prompt}\"");
        Console.WriteLine($"Prompt token ids ({promptIds.Count}): [{string.Join(", ", promptIds)}]");
        Console.WriteLine();

        var (generated, genMs, sequence, prefillMs, decodeMs) = RunSmolLMGeneration(model, promptIds, config, MaxNewTokens);
        var generatedIds = sequence.Skip(promptIds.Count).ToList();
        double decodeTokS = decodeMs > 0 ? generated * 1000.0 / decodeMs : 0;

        Console.WriteLine($"Generated {generated} tokens in {genMs} ms " +
                          $"({generated * 1000.0 / Math.Max(1, genMs):F2} tok/s)");
        Console.WriteLine($"  Prefill: {prefillMs} ms  Decode: {decodeMs} ms ({decodeTokS:F2} tok/s)");
        Console.WriteLine($"Generated token ids: [{string.Join(", ", generatedIds)}]");
        if (Program.EmitTokenIds)
            Console.WriteLine($"TOKEN_IDS:[{string.Join(",", generatedIds)}]");
        Console.WriteLine($"Decoded: \"{tokenizer.Decode(sequence)}\"");
        Console.WriteLine();

        // Final-position logits for the numeric precision diff: feed the full prefix
        // (prompt + all but the last generated token) so the model predicts the last
        // generated token, matching the Python reference generator.
        // Prefer the PyTorch reference token stream (when a fixture is present) for the
        // final-position logits so the numeric parity is measured on a common input
        // sequence rather than on C#'s own (possibly divergent) greedy stream.
        var refIds = TryLoadSmolLMReferenceTokenStream(modelDir, precisionName);
        var logitsSequence = (IReadOnlyList<int>)(refIds ?? sequence.ToArray());
        var lastLogits = LastPositionLogits(model, logitsSequence, config.VocabSize);

        CompareSmolLmFixtures(modelDir, promptIds.Count, sequence, lastLogits, precisionName);
    }

    /// <summary>Returns the argmax vocabulary index of the model's final-position logits.</summary>
    static int ArgMaxLastRow<T>(ReverseGradTensor<T> logits, int rows, int vocab)
        where T : struct, IFloatingPointIeee754<T>
    {
        logits.Data.TryGetSpan(out var span);
        int offset = (rows - 1) * vocab;
        int best = 0;
        double bestVal = double.CreateChecked(span[offset]);
        for (int i = 1; i < vocab; i++)
        {
            double v = double.CreateChecked(span[offset + i]);
            if (v > bestVal)
            {
                bestVal = v;
                best = i;
            }
        }
        return best;
    }

    /// <summary>
    /// Maps a run's precision label to the PyTorch fixture tag: the F32 run is compared against the
    /// F32 fixture and every BFloat16-backed run (including native, whose label names both dtypes)
    /// against the BF16 fixture. Half has no tagged fixture and falls back to the untagged one.
    /// </summary>
    static string? SmolLMPyTorchFixtureTag(string precisionName)
        => precisionName.Contains("BFloat16", StringComparison.Ordinal) ? "bf16"
         : precisionName == "F32" ? "f32"
         : null;

    /// <summary>Loads the PyTorch reference token stream for the given run dtype, if present.</summary>
    static int[]? TryLoadSmolLMReferenceTokenStream(string modelDir, string precisionName)
    {
        string? tag = SmolLMPyTorchFixtureTag(precisionName);
        string[] candidates = tag != null
            ? new[] { $"compare_smollm_py_{tag}.bin", "compare_smollm_py.bin" }
            : new[] { "compare_smollm_py.bin" };
        foreach (var name in candidates)
        {
            var path = Path.Combine(modelDir, "..", name);
            if (!File.Exists(path)) continue;
            try
            {
                using var br = new BinaryReader(File.OpenRead(path));
                int inputLen = br.ReadInt32();
                int count = (int)(new FileInfo(path).Length - 4) / 4;
                var ids = new int[count];
                for (int i = 0; i < count; i++) ids[i] = br.ReadInt32();
                return ids;
            }
            catch
            {
                // Fall through to the next candidate / no reference.
            }
        }
        return null;
    }

    /// <summary>Runs the full prefix through the model and returns the last-row logits as float[].</summary>
    static float[] LastPositionLogits<TModel, TWeight>(
        LlamaForCausalLM<TModel, TWeight> model, IReadOnlyList<int> sequence, int vocab)
        where TModel : struct, IFloatingPointIeee754<TModel>
        where TWeight : struct, IFloatingPointIeee754<TWeight>
    {
        var prefix = new int[sequence.Count - 1];
        for (int i = 0; i < prefix.Length; i++)
            prefix[i] = sequence[i];

        var logits = model.Forward(prefix); // [L, vocab]
        logits.Data.TryGetSpan(out var span);
        int rows = logits.Shape[0];
        int offset = (rows - 1) * vocab;

        var result = new float[vocab];
        for (int i = 0; i < vocab; i++)
            result[i] = (float)double.CreateChecked(span[offset + i]);
        return result;
    }

    static void CompareSmolLmFixtures(
        string modelDir, int inputLen, IReadOnlyList<int> fullPrefix, float[] lastLogits, string precisionName)
    {
        string? tag = SmolLMPyTorchFixtureTag(precisionName);
        string tokenName = (tag != null && File.Exists(Path.Combine(modelDir, "..", $"compare_smollm_py_{tag}.bin")))
            ? $"compare_smollm_py_{tag}.bin" : "compare_smollm_py.bin";
        string logitsName = (tag != null && File.Exists(Path.Combine(modelDir, "..", $"compare_smollm_logits_py_{tag}.bin")))
            ? $"compare_smollm_logits_py_{tag}.bin" : "compare_smollm_logits_py.bin";
        string tokenPath = Path.Combine(modelDir, "..", tokenName);
        string logitsPath = Path.Combine(modelDir, "..", logitsName);

        if (!File.Exists(tokenPath) || !File.Exists(logitsPath))
        {
            Console.WriteLine("Reference fixtures (compare_smollm_py.bin / compare_smollm_logits_py.bin) not found;");
            Console.WriteLine("skipping the PyTorch diff. Run:");
            Console.WriteLine("  python samples/NivaraInference/Python/smollm_generate_reference.py");
            return;
        }

        // Token-id stream: [int32 input_len][int32 full prefix = prompt + generated].
        using (var br = new BinaryReader(File.OpenRead(tokenPath)))
        {
            int refInputLen = br.ReadInt32();
            int refCount = (int)(new FileInfo(tokenPath).Length - 4) / 4;
            var refIds = new int[refCount];
            for (int i = 0; i < refCount; i++)
                refIds[i] = br.ReadInt32();

            int streamLen = Math.Min(fullPrefix.Count, refIds.Length);

            int genMatch = 0;
            var mismatches = new List<string>();
            for (int i = inputLen; i < streamLen; i++)
            {
                if (fullPrefix[i] == refIds[i])
                    genMatch++;
                else if (mismatches.Count < 8)
                    mismatches.Add($"@{i}: C#={fullPrefix[i]} Py={refIds[i]}");
            }
            int genCount = Math.Max(0, streamLen - inputLen);

            Console.WriteLine($"=== PyTorch diff ({precisionName}) ===");
            Console.WriteLine($"  Reference stream: {refInputLen} prompt + {refCount - refInputLen} generated (total {refCount})");
            Console.WriteLine($"  C# stream length: {fullPrefix.Count} (prompt {inputLen} + {fullPrefix.Count - inputLen} generated)");
            Console.WriteLine($"  Generated-token argmax match: {genMatch}/{genCount}");
            if (mismatches.Count > 0)
                Console.WriteLine("  Mismatches (C# vs Py): " + string.Join(", ", mismatches));
        }

        // Final-position logits: [float32 vocab_size].
        var rawBytes = File.ReadAllBytes(logitsPath);
        float[] refLogits = new float[rawBytes.Length / 4];
        Buffer.BlockCopy(rawBytes, 0, refLogits, 0, rawBytes.Length);

        int len = Math.Min(lastLogits.Length, refLogits.Length);
        var diffArr = new float[len];
        TensorPrimitives.Subtract(lastLogits.AsSpan(0, len), refLogits.AsSpan(0, len), diffArr);
        var absDiff = new float[len];
        TensorPrimitives.Abs(diffArr.AsSpan(), absDiff);
        float maxAbs = TensorPrimitives.Max(absDiff);
        float sumAbs = TensorPrimitives.Sum(absDiff);
        float cosineSim = TensorPrimitives.CosineSimilarity(lastLogits.AsSpan(0, len), refLogits.AsSpan(0, len));

        int csArgmax = ArgMax(lastLogits);
        int pyArgmax = ArgMax(refLogits);

        Console.WriteLine($"  C# final-logits argmax: {csArgmax}");
        Console.WriteLine($"  Py final-logits argmax: {pyArgmax}");
        Console.WriteLine($"  max abs diff: {maxAbs:F6}");
        Console.WriteLine($"  mean abs diff: {sumAbs / len:F8}");
        Console.WriteLine($"  cosine similarity: {cosineSim:F8}");
        if (tag != null)
            Console.WriteLine($"  Reference-sequence parity gate ({tag}): {(cosineSim >= 0.99f ? "PASS" : "FAIL")}");
        Console.WriteLine();
    }

    static int ArgMax(float[] values)
    {
        int best = 0;
        for (int i = 1; i < values.Length; i++)
            if (values[i] > values[best])
                best = i;
        return best;
    }

    static int BenchmarkDistilBertSst<T>(Dictionary<string, (T[] Data, int[] Shape)> tensors, string precision)
        where T : struct, IFloatingPointIeee754<T>
    {
        Console.WriteLine("=== DistilBERT SST-2 Benchmark ===");
        Console.WriteLine($"Device: CPU (.NET {Environment.Version})  Precision: {precision}");
        Console.WriteLine();

        string modelDir = Path.Combine("samples", "data", "distilbert_sst");
        var buildSw = Stopwatch.StartNew();
        var model = DistilBertSst.Load<T>(tensors, modelDir);
        var tokenizer = DistilBertSst.LoadTokenizer(modelDir);
        buildSw.Stop();
        Console.WriteLine($"Model build: {buildSw.ElapsedMilliseconds} ms");

        int totalParams = DistilBertSst.CountParameters(tensors);
        Console.WriteLine($"Parameters: {totalParams:N0}");
        Console.WriteLine($"Weights: {totalParams * Unsafe.SizeOf<T>() / (1024.0 * 1024.0):F1} MB");
        Console.WriteLine();

        string text = "This is a long test sentence that will be tokenized to demonstrate the performance of the DistilBERT SST-2 model inference across multiple tokens for benchmarking purposes.";
        Console.WriteLine($"Input text length: {text.Split(' ').Length} words");
        Console.WriteLine($"Input tokens: 128");
        Console.WriteLine();

        model.Eval();
        ReportTiming<T>(() => DistilBertSst.PredictLogits<T>(model, tokenizer, text, maxLen: 128));

        var (argMax, probs) = DistilBertSst.Softmax(DistilBertSst.PredictLogits<T>(model, tokenizer, text, maxLen: 128));
        Console.WriteLine($"Last pass sentiment: {DistilBertSst.Label(argMax)} ({probs[argMax] * 100:F1}%)");
        Console.WriteLine();

        return 0;
    }

    static int RunEmbeddingGemma2(string modelDir, bool useSilk, bool benchmark, int warmup, int iterations)
    {
        Console.WriteLine("=== EmbeddingGemma-2-270m (text) ===");
        Console.WriteLine($"Mode: {(useSilk ? "Silk/OpenCL hybrid (device kernels + CPU glue)" : "CPU")}");
        Console.WriteLine($"Model dir: {modelDir}");
        Console.WriteLine();

        string[] sentences =
        [
            "I cannot sign in to my account password reset",
            "charged twice on my invoice payment",
            "package not delivered tracking stuck",
            "I was billed twice and need a refund",
        ];

        if (useSilk)
        {
            var tokenizer = Nivara.AI.EmbeddingGemma2Tokenizer.LoadFromDirectory(modelDir);
            using var session = Nivara.Silk.SilkEmbeddingGemma2Session.Open(modelDir, maxSeqLen: 512);
            Console.WriteLine($"Backend: {session.Profile.Backend}  dim={session.EmbeddingDimension}  pooling={session.Profile.Pooling}  prompt={session.Profile.PromptName}");
            var embs = EmbedGemmaSilk(session, tokenizer, sentences);
            PrintGemma(embs, sentences);
            if (benchmark) BenchGemmaSilk(session, tokenizer, sentences, warmup, iterations);
            return 0;
        }
        else
        {
            using var session = Nivara.AI.EmbeddingGemma2CpuSession.Open(modelDir, maxSeqLen: 512);
            Console.WriteLine($"Backend: {session.Profile.Backend}  dim={session.EmbeddingDimension}  pooling={session.Profile.Pooling}  prompt={session.Profile.PromptName}");
            var embs = sentences.Select(s => session.Embed(s)).ToArray();
            PrintGemma(embs, sentences);
            if (benchmark) BenchGemmaCpu(session, sentences, warmup, iterations);
            return 0;
        }
    }

    static float[][] EmbedGemmaSilk(Nivara.Silk.SilkEmbeddingGemma2Session session, Nivara.AI.EmbeddingGemma2Tokenizer tokenizer, string[] sentences)
    {
        var result = new float[sentences.Length][];
        for (int i = 0; i < sentences.Length; i++)
        {
            var text = session.Profile.FormatPrompt(sentences[i]);
            var (ids, mask, _) = tokenizer.EncodePadded(text, 512);
            result[i] = session.Embed(ids, mask, ids.Length);
        }
        return result;
    }

    static void PrintGemma(float[][] embs, string[] sentences)
    {
        for (int i = 0; i < sentences.Length; i++)
        {
            var e = embs[i];
            double norm = Math.Sqrt(e.Sum(v => (double)v * v));
            Console.WriteLine($"[{i}] {sentences[i]}");
            Console.WriteLine($"    first8: {string.Join(", ", e.Take(8).Select(v => v.ToString("F6")))}  norm={norm:F6}");
        }
        Console.WriteLine();
        Console.WriteLine("Cosine similarities:");
        for (int i = 0; i < embs.Length; i++)
        {
            for (int j = 0; j < embs.Length; j++)
            {
                double dot = 0; for (int k = 0; k < embs[i].Length; k++) dot += embs[i][k] * embs[j][k];
                Console.Write($"{dot,8:F4} ");
            }
            Console.WriteLine();
        }
        Console.WriteLine();
    }

    static void BenchGemmaCpu(Nivara.AI.EmbeddingGemma2CpuSession session, string[] sentences, int warmup, int iterations)
    {
        for (int i = 0; i < Math.Max(1, warmup); i++) foreach (var s in sentences) session.Embed(s);
        var sw = System.Diagnostics.Stopwatch.StartNew();
        int n = Math.Max(1, iterations);
        for (int i = 0; i < n; i++) foreach (var s in sentences) session.Embed(s);
        sw.Stop();
        Console.WriteLine($"CPU avg/sentence: {sw.Elapsed.TotalMilliseconds / (n * sentences.Length):F1} ms ({n} iters x {sentences.Length} sentences)");
    }

    static void BenchGemmaSilk(Nivara.Silk.SilkEmbeddingGemma2Session session, Nivara.AI.EmbeddingGemma2Tokenizer tokenizer, string[] sentences, int warmup, int iterations)
    {
        var prep = sentences.Select(s => { var t = session.Profile.FormatPrompt(s); var (ids, mask, _) = tokenizer.EncodePadded(t, 512); return (ids, mask); }).ToArray();
        for (int i = 0; i < Math.Max(1, warmup); i++) foreach (var p in prep) session.Embed(p.ids, p.mask, p.ids.Length);
        var sw = System.Diagnostics.Stopwatch.StartNew();
        int n = Math.Max(1, iterations);
        for (int i = 0; i < n; i++) foreach (var p in prep) session.Embed(p.ids, p.mask, p.ids.Length);
        sw.Stop();
        Console.WriteLine($"Silk avg/sentence: {sw.Elapsed.TotalMilliseconds / (n * prep.Length):F1} ms ({n} iters x {prep.Length} sentences)");
    }

    static int RunMiniLMSimilarity(Dictionary<string, (float[] Data, int[] Shape)> tensors)
    {
        Console.WriteLine("=== MiniLM Cosine Similarity Demo ===");
        Console.WriteLine();

        var config = BertConfig.FromJson(File.ReadAllText(Path.Combine("samples", "data", "minilm", "config.json")));
        var model = MiniLMDistilled<float>.LoadWeights(tensors, config);

        var sentences = new[]
        {
            "This is a cat.",
            "This is a dog.",
            "I love programming.",
            "The weather is nice today.",
            "I love coding."
        };

        Console.WriteLine($"Sentences ({sentences.Length}):");
        for (int i = 0; i < sentences.Length; i++)
            Console.WriteLine($"  [{i}] {sentences[i]}");
        Console.WriteLine();

        var tokenizer = MiniLMTokenizer.Load(Path.Combine("samples", "data", "minilm", "vocab.txt"));
        var embeddings = new float[sentences.Length][];
        for (int s = 0; s < sentences.Length; s++)
        {
            var (input, mask) = MiniLMTokenizer.TokenizeWithMask(tokenizer, sentences[s], maxLen: 128);

            var output = mask != null ? model.ForwardWithMask(input, mask) : model.Forward(input);
            var outputData = new float[output.Length];
            output.Data.TryGetSpan(out var outSpan);
            if (!outSpan.IsEmpty) outSpan.CopyTo(outputData);
            embeddings[s] = outputData;
        }

        Console.WriteLine("Cosine Similarity Matrix:");
        Console.Write("       ");
        for (int i = 0; i < sentences.Length; i++)
            Console.Write($"  [{i}]   ");
        Console.WriteLine();

        for (int i = 0; i < sentences.Length; i++)
        {
            Console.Write($"  [{i}]  ");
            for (int j = 0; j < sentences.Length; j++)
            {
                float sim = TensorPrimitives.CosineSimilarity(embeddings[i].AsSpan(), embeddings[j].AsSpan());
                Console.Write($"{sim,7:F4} ");
            }
            Console.WriteLine();
        }
        Console.WriteLine();

        return 0;
    }

    static int RunDistilBertSstBFloat16(Dictionary<string, (BFloat16[] Data, int[] Shape)> tensors)
    {
        Console.WriteLine("=== DistilBERT SST-2 BFloat16 Compare ===");
        Console.WriteLine($"Device: CPU (.NET {Environment.Version})  Precision: BFloat16");
        Console.WriteLine();

        string modelDir = Path.Combine("samples", "data", "distilbert_sst");
        string csPath = Path.Combine("samples", "data", "compare_distilbert_sst_bf16_cs.bin");
        string pyPath = Path.Combine("samples", "data", "compare_distilbert_sst_py.bin");

        double mbBf16 = tensors.Values.Sum(t => t.Data.Length) * 2.0 / (1024.0 * 1024.0);
        Console.WriteLine($"Weight memory (BFloat16): {mbBf16:F1} MB  (half of F32 = {mbBf16 * 2:F1} MB)");
        Console.WriteLine();

        Console.WriteLine($"Sentences ({DistilBertSst.CompareSentences.Length}):");
        for (int i = 0; i < DistilBertSst.CompareSentences.Length; i++)
            Console.WriteLine($"  [{i}] {DistilBertSst.CompareSentences[i]}");
        Console.WriteLine();

        DistilBertSst.SaveBFloat16CompareOutput(tensors, modelDir, csPath);
        DistilBertSst.PrintCompareDiff(pyPath, csPath, DistilBertSst.CompareSentences.Length);

        return 0;
    }

    static int RunDistilBertBFloat16(Dictionary<string, (BFloat16[] Data, int[] Shape)> tensors)
    {
        string refPath = Path.Combine("samples", "data", "distilbert", "last_hidden_state_py.bin");
        if (!File.Exists(refPath))
        {
            Console.Error.WriteLine($"Reference file not found: {refPath}");
            Console.Error.WriteLine("Run: python samples/NivaraInference/Python/distilbert_compare.py");
            return 1;
        }

        Console.WriteLine("=== DistilBERT BFloat16 Compare ===");
        Console.WriteLine($"Device: CPU (.NET {Environment.Version})  Precision: BFloat16");
        Console.WriteLine();

        var config = DistilBertConfig.FromJson(File.ReadAllText(Path.Combine("samples", "data", "distilbert", "config.json")));
        var encoder = new BertEncoder<BFloat16>(config.ToBertConfig(), includeTokenTypeEmbedding: false);
        DistilBertLoader.LoadEncoderWeights<BFloat16, BFloat16>(encoder, tensors, "distilbert");
        encoder.Eval();

        var tokenizer = MiniLMTokenizer.Load(Path.Combine("samples", "data", "distilbert", "vocab.txt"));
        string text = "This is a test sentence.";
        var (tokenIds, attnMask, _) = MiniLMTokenizer.Encode(tokenizer, text, maxLen: 128);
        var intIds = Array.ConvertAll(tokenIds, x => (int)x);
        var mask = GradientUtils.Constant(Array.ConvertAll(attnMask, x => (BFloat16)x));

        var output = encoder.ForwardWithMask(intIds, mask);

        var outputData = new float[output.Length];
        output.Data.TryGetSpan(out var outSpan);
        if (!outSpan.IsEmpty)
        {
            int take = Math.Min(outputData.Length, outSpan.Length);
            for (int i = 0; i < take; i++)
                outputData[i] = (float)outSpan[i];
        }

        var rawBytes = File.ReadAllBytes(refPath);
        float[] refData = new float[rawBytes.Length / 4];
        Buffer.BlockCopy(rawBytes, 0, refData, 0, rawBytes.Length);

        int len = Math.Min(outputData.Length, refData.Length);
        var outputSpan = outputData.AsSpan(0, len);
        var refSpan = refData.AsSpan(0, len);

        var diffArr = new float[len];
        TensorPrimitives.Subtract(outputSpan, refSpan, diffArr);
        var absDiff = new float[len];
        TensorPrimitives.Abs(diffArr.AsSpan(), absDiff);
        float maxAbs = TensorPrimitives.Max(absDiff);
        float sumAbs = TensorPrimitives.Sum(absDiff);
        float cosineSim = TensorPrimitives.CosineSimilarity(outputSpan, refSpan);

        Console.WriteLine($"Input text: \"{text}\"");
        Console.WriteLine($"Output shape: [{string.Join(", ", output.Shape)}]");
        Console.WriteLine($"  C# stats: min={TensorPrimitives.Min(outputData.AsSpan()):F6}, max={TensorPrimitives.Max(outputData.AsSpan()):F6}, mean={TensorPrimitives.Average(outputData.AsSpan()):F6}, std={StdDev(outputData):F6}");
        Console.WriteLine($"  Py stats: min={TensorPrimitives.Min(refData.AsSpan()):F6}, max={TensorPrimitives.Max(refData.AsSpan()):F6}, mean={TensorPrimitives.Average(refData.AsSpan()):F6}, std={StdDev(refData):F6}");
        Console.WriteLine($"  max abs diff: {maxAbs:F6}");
        Console.WriteLine($"  mean abs diff: {sumAbs / len:F8}");
        Console.WriteLine($"  cosine similarity: {cosineSim:F8}");
        Console.WriteLine();
        Console.WriteLine($"Weight memory (BFloat16): {tensors.Values.Sum(t => t.Data.Length) * 2.0 / (1024.0 * 1024.0):F1} MB  (half of F32)");

        return 0;
    }

    static int RunMiniLMBFloat16(Dictionary<string, (BFloat16[] Data, int[] Shape)> tensors)
    {
        Console.WriteLine("=== MiniLM BFloat16 Compare ===");
        Console.WriteLine($"Device: CPU (.NET {Environment.Version})  Precision: BFloat16");
        Console.WriteLine();

        var config = BertConfig.FromJson(File.ReadAllText(Path.Combine("samples", "data", "minilm", "config.json")));

        var buildSw = Stopwatch.StartNew();
        var model = MiniLMDistilled<BFloat16>.LoadWeights(tensors, config);
        buildSw.Stop();
        Console.WriteLine($"Model build: {buildSw.ElapsedMilliseconds} ms");

        int totalParams = tensors.Values.Sum(t => t.Data.Length);
        Console.WriteLine($"Parameters: {totalParams:N0}");
        Console.WriteLine($"Weight memory (BFloat16): {totalParams * 2.0 / (1024.0 * 1024.0):F1} MB  (half of F32)");
        Console.WriteLine();

        var tokenizer = MiniLMTokenizer.Load(Path.Combine("samples", "data", "minilm", "vocab.txt"));

        var sentences = new[]
        {
            "This is a cat.",
            "This is a dog.",
            "I love programming.",
            "The weather is nice today.",
            "I love coding."
        };

        Console.WriteLine($"Sentences ({sentences.Length}):");
        for (int i = 0; i < sentences.Length; i++)
            Console.WriteLine($"  [{i}] {sentences[i]}");
        Console.WriteLine();

        model.Eval();

        var embeddings = new float[sentences.Length][];
        var fwdSw = Stopwatch.StartNew();
        for (int s = 0; s < sentences.Length; s++)
        {
            var (tokenIds, attnMask, _) = MiniLMTokenizer.Encode(tokenizer, sentences[s], maxLen: 128);
            var intIds = Array.ConvertAll(tokenIds, x => (int)x);
            var mask = GradientUtils.Constant(Array.ConvertAll(attnMask, x => (BFloat16)x));
            var output = model.ForwardWithMask(intIds, mask);
            var outputData = new float[output.Length];
            output.Data.TryGetSpan(out var outSpan);
            if (!outSpan.IsEmpty)
            {
                int take = Math.Min(outputData.Length, outSpan.Length);
                for (int i = 0; i < take; i++)
                    outputData[i] = (float)outSpan[i];
            }
            embeddings[s] = outputData;
        }
        fwdSw.Stop();

        double avgMs = fwdSw.ElapsedMilliseconds / (double)sentences.Length;
        Console.WriteLine($"Forward total: {fwdSw.ElapsedMilliseconds} ms across {sentences.Length} sentences ({avgMs:F1} ms/sentence)");
        Console.WriteLine();

        for (int i = 0; i < sentences.Length; i++)
        {
            var emb = embeddings[i];
            float norm = TensorPrimitives.Norm(emb.AsSpan());
            Console.WriteLine($"[{i}] {sentences[i]}");
            Console.Write($"    first 10: [");
            for (int j = 0; j < Math.Min(10, emb.Length); j++)
            {
                Console.Write($"{emb[j]:F6}");
                if (j < Math.Min(10, emb.Length) - 1) Console.Write(", ");
            }
            Console.WriteLine("]");
            Console.WriteLine($"    stats: min={TensorPrimitives.Min(emb.AsSpan()):F6}, max={TensorPrimitives.Max(emb.AsSpan()):F6}, mean={TensorPrimitives.Average(emb.AsSpan()):F6}, L2 norm={norm:F6}");
            Console.WriteLine();
        }

        Console.WriteLine("Cosine Similarity Matrix:");
        Console.Write("       ");
        for (int i = 0; i < sentences.Length; i++)
            Console.Write($"  [{i}]   ");
        Console.WriteLine();
        for (int i = 0; i < sentences.Length; i++)
        {
            Console.Write($"  [{i}]  ");
            for (int j = 0; j < sentences.Length; j++)
            {
                float sim = TensorPrimitives.CosineSimilarity(embeddings[i].AsSpan(), embeddings[j].AsSpan());
                Console.Write($"{sim,7:F4} ");
            }
            Console.WriteLine();
        }
        Console.WriteLine();

        string pyPath = Path.Combine("samples", "data", "compare_minilm_embeddings_py.bin");
        if (File.Exists(pyPath))
        {
            var rawBytes = File.ReadAllBytes(pyPath);
            float[] refData = new float[rawBytes.Length / 4];
            Buffer.BlockCopy(rawBytes, 0, refData, 0, rawBytes.Length);
            int rows = sentences.Length;
            int dim = refData.Length / rows;
            Console.WriteLine($"Cosine similarity vs F32 reference ({rows} sentences, dim {dim}):");
            for (int i = 0; i < rows; i++)
            {
                var csSpan = embeddings[i].AsSpan(0, Math.Min(embeddings[i].Length, dim));
                var pySpan = refData.AsSpan(i * dim, dim);
                float sim = TensorPrimitives.CosineSimilarity(csSpan, pySpan);
                Console.WriteLine($"  [{i}] cosine(C#, F32 reference) = {sim:F6}");
            }
            Console.WriteLine();
        }
        else
        {
            Console.WriteLine("F32 reference (compare_minilm_embeddings_py.bin) not found; skipping diff.");
            Console.WriteLine();
        }

        return 0;
    }

    static int RunDistilBertSstHalf(Dictionary<string, (Half[] Data, int[] Shape)> tensors)
    {
        Console.WriteLine("=== DistilBERT SST-2 Half Compare ===");
        Console.WriteLine($"Device: CPU (.NET {Environment.Version})  Precision: Half (fp16)");
        Console.WriteLine();

        string modelDir = Path.Combine("samples", "data", "distilbert_sst");
        string csPath = Path.Combine("samples", "data", "compare_distilbert_sst_fp16_cs.bin");
        string pyPath = Path.Combine("samples", "data", "compare_distilbert_sst_py.bin");

        double mbHalf = tensors.Values.Sum(t => t.Data.Length) * 2.0 / (1024.0 * 1024.0);
        Console.WriteLine($"Weight memory (Half): {mbHalf:F1} MB  (half of F32 = {mbHalf * 2:F1} MB)");
        Console.WriteLine();

        Console.WriteLine($"Sentences ({DistilBertSst.CompareSentences.Length}):");
        for (int i = 0; i < DistilBertSst.CompareSentences.Length; i++)
            Console.WriteLine($"  [{i}] {DistilBertSst.CompareSentences[i]}");
        Console.WriteLine();

        DistilBertSst.SaveHalfCompareOutput(tensors, modelDir, csPath);
        DistilBertSst.PrintCompareDiff(pyPath, csPath, DistilBertSst.CompareSentences.Length);

        return 0;
    }

    static int RunDistilBertHalf(Dictionary<string, (Half[] Data, int[] Shape)> tensors)
    {
        string refPath = Path.Combine("samples", "data", "distilbert", "last_hidden_state_py.bin");
        if (!File.Exists(refPath))
        {
            Console.Error.WriteLine($"Reference file not found: {refPath}");
            Console.Error.WriteLine("Run: python samples/NivaraInference/Python/distilbert_compare.py");
            return 1;
        }

        Console.WriteLine("=== DistilBERT Half Compare ===");
        Console.WriteLine($"Device: CPU (.NET {Environment.Version})  Precision: Half (fp16)");
        Console.WriteLine();

        var config = DistilBertConfig.FromJson(File.ReadAllText(Path.Combine("samples", "data", "distilbert", "config.json")));
        var encoder = new BertEncoder<Half>(config.ToBertConfig(), includeTokenTypeEmbedding: false);
        DistilBertLoader.LoadEncoderWeights<Half, Half>(encoder, tensors, "distilbert");
        encoder.Eval();

        var tokenizer = MiniLMTokenizer.Load(Path.Combine("samples", "data", "distilbert", "vocab.txt"));
        string text = "This is a test sentence.";
        var (tokenIds, attnMask, _) = MiniLMTokenizer.Encode(tokenizer, text, maxLen: 128);
        var intIds = Array.ConvertAll(tokenIds, x => (int)x);
        var mask = GradientUtils.Constant(Array.ConvertAll(attnMask, x => (Half)x));

        var output = encoder.ForwardWithMask(intIds, mask);

        var outputData = new float[output.Length];
        output.Data.TryGetSpan(out var outSpan);
        if (!outSpan.IsEmpty)
        {
            int take = Math.Min(outputData.Length, outSpan.Length);
            for (int i = 0; i < take; i++)
                outputData[i] = (float)outSpan[i];
        }

        var rawBytes = File.ReadAllBytes(refPath);
        float[] refData = new float[rawBytes.Length / 4];
        Buffer.BlockCopy(rawBytes, 0, refData, 0, rawBytes.Length);

        int len = Math.Min(outputData.Length, refData.Length);
        var outputSpan = outputData.AsSpan(0, len);
        var refSpan = refData.AsSpan(0, len);

        var diffArr = new float[len];
        TensorPrimitives.Subtract(outputSpan, refSpan, diffArr);
        var absDiff = new float[len];
        TensorPrimitives.Abs(diffArr.AsSpan(), absDiff);
        float maxAbs = TensorPrimitives.Max(absDiff);
        float sumAbs = TensorPrimitives.Sum(absDiff);
        float cosineSim = TensorPrimitives.CosineSimilarity(outputSpan, refSpan);

        Console.WriteLine($"Input text: \"{text}\"");
        Console.WriteLine($"Output shape: [{string.Join(", ", output.Shape)}]");
        Console.WriteLine($"  C# stats: min={TensorPrimitives.Min(outputData.AsSpan()):F6}, max={TensorPrimitives.Max(outputData.AsSpan()):F6}, mean={TensorPrimitives.Average(outputData.AsSpan()):F6}, std={StdDev(outputData):F6}");
        Console.WriteLine($"  Py stats: min={TensorPrimitives.Min(refData.AsSpan()):F6}, max={TensorPrimitives.Max(refData.AsSpan()):F6}, mean={TensorPrimitives.Average(refData.AsSpan()):F6}, std={StdDev(refData):F6}");
        Console.WriteLine($"  max abs diff: {maxAbs:F6}");
        Console.WriteLine($"  mean abs diff: {sumAbs / len:F8}");
        Console.WriteLine($"  cosine similarity: {cosineSim:F8}");
        Console.WriteLine();
        Console.WriteLine($"Weight memory (Half): {tensors.Values.Sum(t => t.Data.Length) * 2.0 / (1024.0 * 1024.0):F1} MB  (half of F32)");

        return 0;
    }

    static int RunMiniLMHalf(Dictionary<string, (Half[] Data, int[] Shape)> tensors)
    {
        Console.WriteLine("=== MiniLM Half Compare ===");
        Console.WriteLine($"Device: CPU (.NET {Environment.Version})  Precision: Half (fp16)");
        Console.WriteLine();

        var config = BertConfig.FromJson(File.ReadAllText(Path.Combine("samples", "data", "minilm", "config.json")));

        var buildSw = Stopwatch.StartNew();
        var model = MiniLMDistilled<Half>.LoadWeights(tensors, config);
        buildSw.Stop();
        Console.WriteLine($"Model build: {buildSw.ElapsedMilliseconds} ms");

        int totalParams = tensors.Values.Sum(t => t.Data.Length);
        Console.WriteLine($"Parameters: {totalParams:N0}");
        Console.WriteLine($"Weight memory (Half): {totalParams * 2.0 / (1024.0 * 1024.0):F1} MB  (half of F32)");
        Console.WriteLine();

        var tokenizer = MiniLMTokenizer.Load(Path.Combine("samples", "data", "minilm", "vocab.txt"));

        var sentences = new[]
        {
            "This is a cat.",
            "This is a dog.",
            "I love programming.",
            "The weather is nice today.",
            "I love coding."
        };

        Console.WriteLine($"Sentences ({sentences.Length}):");
        for (int i = 0; i < sentences.Length; i++)
            Console.WriteLine($"  [{i}] {sentences[i]}");
        Console.WriteLine();

        model.Eval();

        var embeddings = new float[sentences.Length][];
        var fwdSw = Stopwatch.StartNew();
        for (int s = 0; s < sentences.Length; s++)
        {
            var (tokenIds, attnMask, _) = MiniLMTokenizer.Encode(tokenizer, sentences[s], maxLen: 128);
            var intIds = Array.ConvertAll(tokenIds, x => (int)x);
            var mask = GradientUtils.Constant(Array.ConvertAll(attnMask, x => (Half)x));
            var output = model.ForwardWithMask(intIds, mask);
            var outputData = new float[output.Length];
            output.Data.TryGetSpan(out var outSpan);
            if (!outSpan.IsEmpty)
            {
                int take = Math.Min(outputData.Length, outSpan.Length);
                for (int i = 0; i < take; i++)
                    outputData[i] = (float)outSpan[i];
            }
            embeddings[s] = outputData;
        }
        fwdSw.Stop();

        double avgMs = fwdSw.ElapsedMilliseconds / (double)sentences.Length;
        Console.WriteLine($"Forward total: {fwdSw.ElapsedMilliseconds} ms across {sentences.Length} sentences ({avgMs:F1} ms/sentence)");
        Console.WriteLine();

        for (int i = 0; i < sentences.Length; i++)
        {
            var emb = embeddings[i];
            float norm = TensorPrimitives.Norm(emb.AsSpan());
            Console.WriteLine($"[{i}] {sentences[i]}");
            Console.Write($"    first 10: [");
            for (int j = 0; j < Math.Min(10, emb.Length); j++)
            {
                Console.Write($"{emb[j]:F6}");
                if (j < Math.Min(10, emb.Length) - 1) Console.Write(", ");
            }
            Console.WriteLine("]");
            Console.WriteLine($"    stats: min={TensorPrimitives.Min(emb.AsSpan()):F6}, max={TensorPrimitives.Max(emb.AsSpan()):F6}, mean={TensorPrimitives.Average(emb.AsSpan()):F6}, L2 norm={norm:F6}");
            Console.WriteLine();
        }

        Console.WriteLine("Cosine Similarity Matrix:");
        Console.Write("       ");
        for (int i = 0; i < sentences.Length; i++)
            Console.Write($"  [{i}]   ");
        Console.WriteLine();
        for (int i = 0; i < sentences.Length; i++)
        {
            Console.Write($"  [{i}]  ");
            for (int j = 0; j < sentences.Length; j++)
            {
                float sim = TensorPrimitives.CosineSimilarity(embeddings[i].AsSpan(), embeddings[j].AsSpan());
                Console.Write($"{sim,7:F4} ");
            }
            Console.WriteLine();
        }
        Console.WriteLine();

        string pyPath = Path.Combine("samples", "data", "compare_minilm_embeddings_py.bin");
        if (File.Exists(pyPath))
        {
            var rawBytes = File.ReadAllBytes(pyPath);
            float[] refData = new float[rawBytes.Length / 4];
            Buffer.BlockCopy(rawBytes, 0, refData, 0, rawBytes.Length);
            int rows = sentences.Length;
            int dim = refData.Length / rows;
            Console.WriteLine($"Cosine similarity vs F32 reference ({rows} sentences, dim {dim}):");
            for (int i = 0; i < rows; i++)
            {
                var csSpan = embeddings[i].AsSpan(0, Math.Min(embeddings[i].Length, dim));
                var pySpan = refData.AsSpan(i * dim, dim);
                float sim = TensorPrimitives.CosineSimilarity(csSpan, pySpan);
                Console.WriteLine($"  [{i}] cosine(C#, F32 reference) = {sim:F6}");
            }
            Console.WriteLine();
        }
        else
        {
            Console.WriteLine("F32 reference (compare_minilm_embeddings_py.bin) not found; skipping diff.");
            Console.WriteLine();
        }

        return 0;
    }
}
