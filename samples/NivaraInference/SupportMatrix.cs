using System.Text;

namespace NivaraInference;

internal enum PrecisionKind
{
    F32,
    Bf16,
    Fp16,
    Native,
}

internal enum DeviceKind
{
    Cpu,
    Silk,
}

internal sealed record MatrixEntry(string Model, string ModeLabel, DeviceKind Device, PrecisionKind Precision, bool Supported, string? RejectReason);

internal static class SupportMatrix
{
    // Keep deterministic ordering.
    private static readonly string[] ModelOrder =
    [
        "mobilenet_v2",
        "resnet18",
        "minilm",
        "distilbert",
        "distilbert_sst",
        "modernbert",
        "laya",
        "smollm",
        "qwen",
        "embeddinggemma2",
    ];

    private static string ModeDisplay(string mode) => mode.Length == 0 ? "(default)" : mode;

    private static bool IsVisionModel(string model) => model is "mobilenet_v2" or "resnet18";

    private static bool IsInSilkModes(string model, string mode)
        => Program.SilkModes.ContainsKey(model) && Program.SilkModes[model].Contains(mode);

    // Canonical narrow-path decision (single source for Program.Main and the matrix).
    // The dispatch selects the model's BFloat16/Half runner for these (model, mode) pairs, so a narrow
    // --precision is consumed exactly when this is true. 'synthetic' is the qwen benchmark shortcut,
    // which reaches a narrow runner without an explicit 'benchmark' token.
    internal static bool ConsumesNarrow(string model, string mode, bool synthetic, bool useSilk) => model switch
    {
        // CPU narrow dispatch for these BERT-family models supports only default/benchmark; compare/similarity/predict
        // narrow paths exist on Silk (#1649) but not on CPU, so CPU narrow + compare must reject loudly (no silent misdispatch).
        "minilm" or "distilbert" or "distilbert_sst" => useSilk || mode is "" or "benchmark",
        "smollm" => true,
        // Laya compare has narrow runners on CPU and Silk; train (both devices) is F32-only.
        "laya" => mode switch
        {
            "compare" => true,
            "train" or "compare_diag" => false,
            _ => true,
        },
        "modernbert" => mode switch
        {
            "compare" => useSilk,
            "compare_diag" => false,
            _ => true,
        },
        "qwen" => mode is "benchmark" or "distill" || synthetic,
        // Vision narrow compare is supported on Silk; compare_diag runs the F32 diag path.
        "mobilenet_v2" or "resnet18" => useSilk && mode is not "compare_diag",
        _ => false,
    };

    internal static bool IsSilkFp16Allowed(string model)
        => model is "minilm" or "distilbert" or "distilbert_sst" or "modernbert" or "laya" or "mobilenet_v2" or "resnet18";

    internal static bool IsNativePrecisionModel(string model, bool isDecisionNivara)
        => model is "smollm" or "qwen" or "laya" || isDecisionNivara;

    /// <summary>
    /// Single authoritative precision/native contract for the NivaraInference CLI.
    /// Returns <c>null</c> when accepted, or the CLI rejection message when rejected.
    /// Keeps message text stable for pinned tests; decision logic is shared with <see cref="Evaluate"/>.
    /// </summary>
    internal static string? ValidatePrecisionSelection(string model, string mode, DeviceKind device, PrecisionKind prec, bool synthetic, bool isDecisionNivara = false)
    {
        bool useSilk = device == DeviceKind.Silk;
        string got = $"{model}{(mode.Length > 0 ? " " + mode : "")}";

        if (prec == PrecisionKind.F32)
            return null;

        if (prec == PrecisionKind.Native)
        {
            if (!(model is "smollm" or "qwen" or "laya" || isDecisionNivara))
                return $"--precision native is a 'smollm'/'qwen'/'laya' option only (or 'decision nivara' in-process): smollm and qwen keep their BF16 snapshot weights and compute in F32; laya keeps its F16 snapshot weights and computes in F32; got '{got}'.";

            if (model == "smollm" && mode == "ab")
                return "--precision native has no 'ab' mode: 'smollm ab' compares the scalar and SIMD widen kernels within one narrow dtype; use --precision bf16 for the A/B.";

            if (model == "laya" && mode == "train")
            {
                string deviceSuffix = useSilk ? " --silk" : "";
                return $"--precision native is not supported for '{got}'{deviceSuffix}: train is F32-only (no silent widen).";
            }

            return null;
        }

        if (prec is PrecisionKind.Bf16 or PrecisionKind.Fp16)
        {
            if (model == "qwen" && prec == PrecisionKind.Fp16)
                return "Qwen2.5 precision error: fp16 is not supported for the qwen mode - Half's range/precision (5-bit exponent) is insufficient for the Qwen2.5-0.5B activations/RoPE/logits, and no fp16 parity path exists. Use --precision f32 (default; BF16-on-disk widened to F32 at load) or --precision bf16 (native BFloat16; benchmark/--synthetic-weights only).";

            // SmolLM fp16 (Half) generation is numerically unusable: a 10-bit mantissa cannot
            // hold the accumulating attention geometry across 30 layers, so logits go NaN and
            // decode collapses to all-pad tokens (0/32) (see docs/SMOLLM.md). NivaraInference is
            // a testbed and will not hide this behind a late NaN — reject up front, manual-car
            // style. `smollm ab` keeps fp16 because it only benchmarks the widen kernels and
            // already handles Half specially (single timed run, no A/B comparison).
            if (model == "smollm" && prec == PrecisionKind.Fp16 && !useSilk && mode != "ab")
                return "SmolLM precision error: fp16 (Half) is not supported for SmolLM generation - a 10-bit mantissa cannot hold the accumulating attention geometry across 30 layers, so logits go NaN and decode collapses to all-pad tokens (0/32). Use --precision f32, --precision bf16, or --precision native (default). See docs/SMOLLM.md. (`smollm ab --precision fp16` remains available for kernel benchmarking.)";

            if (useSilk && prec == PrecisionKind.Fp16 && !IsSilkFp16Allowed(model))
                return "--silk fp16 is supported only for minilm, distilbert, distilbert_sst, modernbert, laya, mobilenet_v2 and resnet18; use --precision bf16 or drop --silk for this model.";

            bool narrowOk = ConsumesNarrow(model, mode, synthetic, useSilk);
            // Qwen Silk bf16 is native for all modes (dispatch supports it); CPU bf16 remains benchmark/distill only.
            if (useSilk && model == "qwen" && prec == PrecisionKind.Bf16)
                narrowOk = true;
            // decision nivara in-process uses the Laya Silk precision contract.
            if (isDecisionNivara)
                narrowOk = true;

            if (!narrowOk)
            {
                string deviceSuffix = useSilk ? " --silk" : "";
                return model == "qwen"
                    ? "Qwen2.5 precision error: bf16 supports only the 'benchmark' and 'distill' modes; tools/default run F32 or native."
                    : $"--precision {(prec == PrecisionKind.Bf16 ? "bf16" : "fp16")} is not supported for '{got}'{deviceSuffix}: no narrow-precision path for this model/mode/device combination (no silent widen).";
            }

            return null;
        }

        return $"--precision {(prec == PrecisionKind.Bf16 ? "bf16" : prec == PrecisionKind.Fp16 ? "fp16" : "native")} is not supported for '{got}': unknown precision.";
    }

    public static IReadOnlyList<MatrixEntry> ComputeEntries()
    {
        var entries = new List<MatrixEntry>();

        foreach (var model in ModelOrder)
        {
            if (!Program.SupportedModes.TryGetValue(model, out var modes))
                continue;

            foreach (var mode in modes)
            {
                // CPU
                foreach (var prec in new[] { PrecisionKind.F32, PrecisionKind.Bf16, PrecisionKind.Fp16, PrecisionKind.Native })
                {
                    var (ok, reason) = Evaluate(model, mode, DeviceKind.Cpu, prec, synthetic: false);
                    entries.Add(new MatrixEntry(model, ModeDisplay(mode), DeviceKind.Cpu, prec, ok, reason));
                }

                // Silk (only if supported for this model+mode)
                if (Program.SilkModes.ContainsKey(model) && Program.SilkModes[model].Contains(mode))
                {
                    foreach (var prec in new[] { PrecisionKind.F32, PrecisionKind.Bf16, PrecisionKind.Fp16, PrecisionKind.Native })
                    {
                        var (ok, reason) = Evaluate(model, mode, DeviceKind.Silk, prec, synthetic: false);
                        entries.Add(new MatrixEntry(model, ModeDisplay(mode), DeviceKind.Silk, prec, ok, reason));
                    }
                }
            }
        }

        return entries;
    }

    private static (bool ok, string? reason) Evaluate(string model, string mode, DeviceKind device, PrecisionKind prec, bool synthetic)
    {
        string? rejection = ValidatePrecisionSelection(model, mode, device, prec, synthetic, isDecisionNivara: false);
        if (rejection is null)
            return (true, null);

        bool useSilk = device == DeviceKind.Silk;
        if (prec == PrecisionKind.Native)
        {
            if (model is not ("smollm" or "qwen" or "laya"))
                return (false, "reject (native only for smollm/qwen/laya)");
            if (model == "smollm" && mode == "ab")
                return (false, "reject (smollm ab has no native A/B path)");
            if (model == "laya" && mode == "train")
                return (false, "reject (train is F32-only; use f32)");
        }

        if (prec is PrecisionKind.Bf16 or PrecisionKind.Fp16)
        {
            if (model == "qwen" && prec == PrecisionKind.Fp16)
                return (false, "reject (Qwen fp16 unsupported)");
            if (model == "smollm" && prec == PrecisionKind.Fp16)
            {
                if (!useSilk && mode != "ab")
                    return (false, "reject (SmolLM fp16 generation unsupported on CPU; ab only)");
                if (useSilk)
                    return (false, "reject (Silk fp16 not supported for smollm)");
            }
            if (useSilk && prec == PrecisionKind.Fp16 && !IsSilkFp16Allowed(model))
                return (false, "reject (Silk fp16 not supported for this model)");

            if (model == "qwen" && prec == PrecisionKind.Bf16 && !useSilk)
                return (false, "reject (Qwen bf16 only for benchmark/distill/profile on CPU)");
            if (model == "modernbert" && !useSilk && mode == "compare")
                return (false, "reject (ModernBERT CPU narrow compare is F32-only)");
            if (model is "minilm" or "distilbert" or "distilbert_sst" && !useSilk && mode is not ("" or "benchmark"))
                return (false, "reject (no CPU narrow path for this mode)");
            if (model is "mobilenet_v2" or "resnet18")
            {
                if (!useSilk)
                    return (false, "reject (no CPU narrow path for vision)");
                if (mode == "compare_diag")
                    return (false, "reject (compare_diag is F32-only)");
            }
            if (model == "laya" && mode == "train")
                return (false, "reject (train is F32-only)");
            if (model == "modernbert" && mode == "compare_diag")
                return (false, "reject (compare_diag is F32-only)");
            return (false, "reject (no narrow path for this model/mode/device)");
        }

        return (false, "reject (unknown precision)");
    }

    public static string RenderMarkdown()
    {
        var sb = new StringBuilder();
        sb.AppendLine("### Precision/mode/device support matrix (authoritative)");
        sb.AppendLine();
        sb.AppendLine("This matrix is the single source of truth for `NivaraInference` CLI knob support. It is enforced by `tests/Nivara.Tests/Inference/InferenceCliArgumentTests.cs` and the guards in `samples/NivaraInference/Program.cs`; when behavior changes, update **this matrix and those tests together** (see issue #1653).");
        sb.AppendLine();
        sb.AppendLine("**Conventions**");
        sb.AppendLine("- `OK` = accepted by the CLI and dispatched to the corresponding precision path (where implemented).");
        sb.AppendLine("- `reject (...)` = rejected before model load with a clear message (no silent widen/fallback).");
        sb.AppendLine("- `native` = checkpoint/storage dtype retained, compute in F32 where defined: SmolLM keeps BF16 weights with F32 compute (default); Qwen keeps BF16 weights with F32 compute (default); Laya keeps F16 weights with F32 compute (default). `native` is only for those three models (or `decision nivara` in-process, same Laya contract).");
        sb.AppendLine("- \"(default) mode\" means no mode token (for vision, a non-mode token may be an image path for the default inference path).");
        sb.AppendLine("- `compare`/`compare_diag` are compare modes where listed. `compare_diag` is F32-only across exposed cases.");
        sb.AppendLine();
        sb.AppendLine("**Special cases (must read)**");
        sb.AppendLine("- **Qwen fp16 unsupported.** `--precision fp16` is rejected for all Qwen modes.");
        sb.AppendLine("- **SmolLM fp16 generation unsupported (CPU).** `--precision fp16` is rejected for `(default)`, `benchmark`, `generate`, `profile`; `smollm ab --precision fp16` is allowed for kernel A/B only. On Silk, SmolLM does not accept `fp16`.");
        sb.AppendLine("- **ModernBERT/Laya compare contracts.** ModernBERT CPU narrow `compare` is rejected (F32-only). ModernBERT Silk `compare` allows narrow `bf16`/`fp16`. Laya `compare` allows narrow `bf16`/`fp16`/`native` on CPU and on Silk (per supported narrow paths). `compare_diag` is F32-only where exposed.");
        sb.AppendLine("- **Compare mode exposure.** Exposed: `minilm/distilbert/distilbert_sst/modernbert/laya/mobilenet_v2/resnet18` (`compare`; `modernbert`/vision also `compare_diag` where noted). Not exposed: `smollm compare`, `qwen compare`.");
        sb.AppendLine("- **Quantization (canonical knob, smollm/qwen only).** `--quantization <none|int8|int4>` (default: `none`). `int8` is supported on CPU and Silk for smollm/qwen (INT8 block-32, F32 activations/accumulators). `int4` is experimental and requires `--silk` (CPU int4 rejected, no silent fallback). Env `NIVARA_QUANT_INT8=1|true` promotes unspecified to `int8` (explicit `--quantization` wins). Quantization is not a precision axis and is not modeled as a matrix column; unsupported combinations are rejected loudly.");
        sb.AppendLine("- **Synthetic-weights / decision exceptions.** `--synthetic-weights` is a separate flag scope (qwen/smollm/laya) and changes qwen narrow consumption for synthetic benchmark/profile; the matrix rows above are non-synthetic mode/device/precision decisions. `decision` is a demo client (not in this matrix): HTTP engines reject `--precision`; in-process `decision nivara` follows the Laya precision/native contract.");
        sb.AppendLine();

        var entries = ComputeEntries();

        foreach (var model in ModelOrder)
        {
            sb.AppendLine($"#### {model}");
            sb.AppendLine();
            // Build a small table: Mode | Device | f32 | bf16 | fp16 | native
            sb.AppendLine("| Mode | Device | f32 | bf16 | fp16 | native |");
            sb.AppendLine("|---|---|---|---|---|---|");

            var modelEntries = entries.Where(e => e.Model == model).ToList();
            foreach (var mode in Program.SupportedModes[model])
            {
                var modeLabel = ModeDisplay(mode);
                // CPU row(s)
                foreach (var dev in new[] { DeviceKind.Cpu, DeviceKind.Silk })
                {
                    // Only include Silk rows if any Silk entry exists for this model/mode
                    if (dev == DeviceKind.Silk && !IsInSilkModes(model, mode))
                        continue;

                    string f32 = Cell(modelEntries, modeLabel, dev, PrecisionKind.F32);
                    string bf16 = Cell(modelEntries, modeLabel, dev, PrecisionKind.Bf16);
                    string fp16 = Cell(modelEntries, modeLabel, dev, PrecisionKind.Fp16);
                    string nat = Cell(modelEntries, modeLabel, dev, PrecisionKind.Native);
                    sb.AppendLine($"| {modeLabel} | {(dev == DeviceKind.Cpu ? "CPU" : "Silk (`--silk`)")} | {f32} | {bf16} | {fp16} | {nat} |");
                }
            }
            sb.AppendLine();
        }

        sb.AppendLine("#### decision (HTTP / in-process demo)");
        sb.AppendLine();
        sb.AppendLine("`decision` is a decision-model client (`ollama`/`ollaya` over HTTP, or `nivara` in-process). The in-process `nivara` engine honours `--precision f32|bf16|fp16|native` (default: native F16 storage / F32 compute, same Laya contract); HTTP engines reject `--precision`. It does not use the `--silk`/`--blas` weight-backed matrix; see CLI help and `docs/DECISION-MODELS.md`.");
        sb.AppendLine();
        sb.AppendLine("#### LoRA adapter knobs (smollm / qwen)");
        sb.AppendLine();
        sb.AppendLine("`--adapter <path>` and `--merge-adapter <path>` are inference knobs for Llama-family `smollm` and `qwen` only (canonical `.nva`, PEFT adapter directory, or `.gguf`; unsupported configs fail loudly).");
        sb.AppendLine();
        sb.AppendLine("| Model | Modes (CPU/Silk where supported) | `--adapter` | `--merge-adapter` | Notes |");
        sb.AppendLine("|---|---|---|---|---|");
        sb.AppendLine("| smollm | default, benchmark, generate, profile | OK | OK | Reject on `ab` and `--synthetic-weights`. CPU requires float compute (`f32`/`native`); bf16/fp16 compute rejected. |");
        sb.AppendLine("| smollm | ab, synthetic | reject | reject | Microbenchmark/synthetic path, no checkpoint-backed adapter application. |");
        sb.AppendLine("| qwen | default/tools, benchmark, profile, `--plain` | OK | OK | Reject on `distill` and `--synthetic-weights`. CPU requires float compute (`f32`/`native`). |");
        sb.AppendLine("| qwen | distill, synthetic | reject | reject | Distill teacher adaptation is out of scope; synthetic has no checkpoint base. |");
        sb.AppendLine("| other models | all | reject | reject | Llama-family only. |");
        sb.AppendLine();
        sb.AppendLine("`--merge-adapter --silk` uses explicit CPU materialization (load+apply+merge on CPU, then run merged weights on Silk); no runtime adapter buffers are loaded into Silk and there is no silent CPU fallback during inference. If both flags are set, `--merge-adapter` wins (warning).");
        sb.AppendLine();
        sb.Append(SmolLmQwenParityMatrix.RenderMarkdown());

        return sb.ToString().TrimEnd() + "\n";
    }

    private static string Cell(List<MatrixEntry> entries, string modeLabel, DeviceKind dev, PrecisionKind prec)
    {
        var e = entries.FirstOrDefault(x => x.ModeLabel == modeLabel && x.Device == dev && x.Precision == prec);
        if (e == null) return "—";
        return e.Supported ? "OK" : (e.RejectReason ?? "reject");
    }
}
