using System.Text;

namespace NivaraFineTuning;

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

internal sealed record MatrixEntry(string ModelFamily, string ModeLabel, DeviceKind Device, PrecisionKind Precision, bool Supported, string? RejectReason);

internal static class SupportMatrix
{
    private static readonly string[] FtModes = ["ft-lora", "ft-eval", "ft-generate"];
    private static readonly string[] DistilBertModes = ["train", "eval", "predict"];

    private static string ModeDisplay(string mode) => mode;

    public static IReadOnlyList<MatrixEntry> ComputeEntries()
    {
        var entries = new List<MatrixEntry>();

        foreach (var mode in DistilBertModes)
        {
            foreach (var prec in new[] { PrecisionKind.F32, PrecisionKind.Bf16, PrecisionKind.Fp16, PrecisionKind.Native })
            {
                var (ok, reason) = EvaluateDistilBert(mode, DeviceKind.Cpu, prec);
                entries.Add(new MatrixEntry("distilbert (SST-2)", mode, DeviceKind.Cpu, prec, ok, reason));
            }

            // Silk exists for train/eval in DistilBERT paths (not predict).
            if (mode is "train" or "eval")
            {
                foreach (var prec in new[] { PrecisionKind.F32, PrecisionKind.Bf16, PrecisionKind.Fp16, PrecisionKind.Native })
                {
                    var (ok, reason) = EvaluateDistilBert(mode, DeviceKind.Silk, prec);
                    entries.Add(new MatrixEntry("distilbert (SST-2)", mode, DeviceKind.Silk, prec, ok, reason));
                }
            }
        }

        foreach (var mode in FtModes)
        {
            foreach (var prec in new[] { PrecisionKind.F32, PrecisionKind.Bf16, PrecisionKind.Fp16, PrecisionKind.Native })
            {
                var (ok, reason) = EvaluateFtLlama(mode, DeviceKind.Cpu, prec);
                entries.Add(new MatrixEntry("qwen/smollm (LoRA ft)", mode, DeviceKind.Cpu, prec, ok, reason));
            }

            if (mode is "ft-lora" or "ft-eval")
            {
                foreach (var prec in new[] { PrecisionKind.F32, PrecisionKind.Bf16, PrecisionKind.Fp16, PrecisionKind.Native })
                {
                    var (ok, reason) = EvaluateFtLlama(mode, DeviceKind.Silk, prec);
                    entries.Add(new MatrixEntry("qwen/smollm (LoRA ft)", mode, DeviceKind.Silk, prec, ok, reason));
                }
            }
        }

        return entries;
    }

    private static (bool ok, string? reason) EvaluateDistilBert(string mode, DeviceKind device, PrecisionKind prec)
    {
        if (prec is PrecisionKind.Native or PrecisionKind.Fp16)
            return (false, "reject (DistilBERT supports only f32/bf16)");
        return (true, null);
    }

    private static (bool ok, string? reason) EvaluateFtLlama(string mode, DeviceKind device, PrecisionKind prec)
    {
        if (mode == "ft-generate")
            return (true, null); // no model load; precision has no effect

        if (prec == PrecisionKind.Fp16)
            return (false, "reject (SmolLM/Qwen fp16 unsupported)");

        if (device == DeviceKind.Silk && prec == PrecisionKind.F32)
            return (false, "reject (Silk uses native BF16-storage/F32-compute; no silent widen/fallback)");

        // native/bf16 (alias) = BF16 storage + F32 compute; f32 = full f32. All OK on CPU.
        return (true, null);
    }

    public static string RenderMarkdown()
    {
        var sb = new StringBuilder();
        sb.AppendLine("### Precision/mode/device support matrix (authoritative)");
        sb.AppendLine();
        sb.AppendLine("This matrix is the single source of truth for `NivaraFineTuning` CLI precision support. It is enforced by `tests/Nivara.Tests/FineTuning/FineTuningCliArgumentTests.cs` and the guards in `samples/NivaraFineTuning/Program.cs`; when behavior changes, update **this matrix and those tests together**.");
        sb.AppendLine();
        sb.AppendLine("**Conventions**");
        sb.AppendLine("- `OK` = accepted by the CLI and dispatched to the corresponding precision path (where implemented).");
        sb.AppendLine("- `reject (...)` = rejected before model load with a clear message (no silent widen/fallback).");
        sb.AppendLine("- `native` = checkpoint dtype kept with F32 compute. For qwen/smollm ft-* this means BF16 storage + F32 compute (recommended; default for ft-lora/ft-eval).");
        sb.AppendLine("- `bf16` is accepted as an alias of `native` for qwen/smollm ft-* (same BF16 storage + F32 compute shape).");
        sb.AppendLine("- `f32` = full float32 weights + F32 compute.");
        sb.AppendLine("- `ft-generate` does not load a model; precision is accepted but has no effect.");
        sb.AppendLine();
        sb.AppendLine("**Special cases (must read)**");
        sb.AppendLine("- **SmolLM/Qwen fp16 unsupported.** `--precision fp16` is rejected for qwen/smollm ft-* modes (CPU and Silk).");
        sb.AppendLine("- **Silk ft-* is native-only.** `--silk` ft-lora/ft-eval uses the native BF16-storage/F32-compute device path; `--precision f32` is rejected on Silk (no silent widen/fallback). Use `native` or `bf16`.");
        sb.AppendLine("- **Silk ft-lora quantization (canonical knob, opt-in).** `--quantization <none|int8|int4>` is the canonical knob (default: `none`). `int8` quantizes frozen base projection weights to INT8 block-32 for the Silk LoRA trainer (`--silk ft-lora` only); `int4` is not supported for ft-lora (rejected loudly). Env `NIVARA_QUANT_INT8=1|true` promotes unspecified to `int8` (explicit `--quantization` wins). Aliases: `--quant-int8` / `--no-quant-int8` (conflict with `--quantization` is rejected). Non-none quantization outside `--silk ft-lora` is rejected (no silent fallback). Quantization is recorded in run reports/provenance.");
        sb.AppendLine("- **DistilBERT modes** (`train/eval/predict`) support only `f32|bf16` (existing behavior); `native`/`fp16` are rejected.");
        sb.AppendLine();

        var entries = ComputeEntries();
        foreach (var family in new[] { "qwen/smollm (LoRA ft)", "distilbert (SST-2)" })
        {
            sb.AppendLine($"#### {family}");
            sb.AppendLine();
            sb.AppendLine("| Mode | Device | f32 | bf16 | fp16 | native |");
            sb.AppendLine("|---|---|---|---|---|---|");

            var familyEntries = entries.Where(e => e.ModelFamily == family).ToList();
            var modes = family == "qwen/smollm (LoRA ft)" ? FtModes : DistilBertModes;
            foreach (var mode in modes)
            {
                foreach (var dev in new[] { DeviceKind.Cpu, DeviceKind.Silk })
                {
                    var devEntries = familyEntries.Where(e => e.ModeLabel == mode && e.Device == dev).ToList();
                    if (devEntries.Count == 0) continue;
                    string devLabel = dev == DeviceKind.Cpu ? "CPU" : "Silk (`--silk`)";
                    string Cell(PrecisionKind p)
                    {
                        var e = devEntries.First(x => x.Precision == p);
                        return e.Supported ? "OK" : e.RejectReason ?? "reject";
                    }
                    sb.AppendLine($"| {ModeDisplay(mode)} | {devLabel} | {Cell(PrecisionKind.F32)} | {Cell(PrecisionKind.Bf16)} | {Cell(PrecisionKind.Fp16)} | {Cell(PrecisionKind.Native)} |");
                }
            }

            sb.AppendLine();
        }

        return sb.ToString();
    }
}
