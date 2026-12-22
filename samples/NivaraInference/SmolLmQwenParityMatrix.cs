using System.Text;

namespace NivaraInference;

internal sealed record SmolLmQwenParityRow(
    string Model,
    string ModeLabel,
    bool CpuSupported,
    bool SilkSupported,
    string CpuPrecision,
    string SilkPrecision,
    string Synthetic,
    string Adapter,
    string Quantization,
    string FlashDecode,
    string KvCache,
    string ParityScope);

/// <summary>
/// Canonical mode/config parity contract for the SmolLM and Qwen causal-LM CLI surfaces.
/// Derives device/mode support from <see cref="Program.SupportedModes"/>/<see cref="Program.SilkModes"/>
/// and precision acceptance from <see cref="SupportMatrix"/> so the rendered matrix cannot drift from
/// the CLI guards.
/// </summary>
internal static class SmolLmQwenParityMatrix
{
    private static readonly string[] Models = ["smollm", "qwen"];
    private static readonly PrecisionKind[] PrecisionOrder =
        [PrecisionKind.F32, PrecisionKind.Bf16, PrecisionKind.Fp16, PrecisionKind.Native];

    private static string ModeDisplay(string mode) => mode.Length == 0 ? "(default)" : mode;

    private static bool SupportsSynthetic(string model, string mode)
        => model is "smollm" or "qwen" && mode is "" or "benchmark" or "profile";

    private static bool SupportsAdapter(string model, string mode) => model switch
    {
        "smollm" => mode is "" or "benchmark" or "generate" or "profile",
        "qwen" => mode is "" or "tools" or "benchmark" or "profile",
        _ => false,
    };

    private static string PrecisionList(string model, string mode, DeviceKind device)
    {
        bool useSilk = device == DeviceKind.Silk;
        var accepted = PrecisionOrder
            .Where(p => SupportMatrix.ValidatePrecisionSelection(model, mode, device, p, synthetic: false) is null)
            .Select(p => p switch
            {
                PrecisionKind.F32 => "f32",
                PrecisionKind.Bf16 => "bf16",
                PrecisionKind.Fp16 => "fp16",
                PrecisionKind.Native => "native",
                _ => p.ToString()
            })
            .ToArray();
        return accepted.Length == 0 ? "reject (all)" : string.Join(", ", accepted);
    }

    private static string SyntheticCell(string model, string mode)
        => SupportsSynthetic(model, mode) ? "OK (default/benchmark/profile)" : "reject";

    private static string AdapterCell(string model, string mode)
        => SupportsAdapter(model, mode) ? "OK (CPU requires f32/native)" : "reject";

    private static string QuantizationCell(bool silk)
        => silk ? "int8 CPU/Silk; int4 Silk-only" : "int8 CPU; int4 reject (requires --silk)";

    private static string FlashDecodeCell(bool silk)
        => silk ? "on/off (+ kv-chunk with on)" : "reject (requires --silk)";

    private static string KvCacheCell(string model, string mode)
        => model == "qwen" && mode is "" or "tools"
            ? "on; --no-kv-cache OK"
            : "on; --no-kv-cache reject";

    private static string ParityScopeCell(string model, string mode) => (model, mode) switch
    {
        ("smollm", "") => "real+synthetic: greedy token parity CPU<->Silk (f32/bf16/native, INT8, flash off/on+kv-chunk)",
        ("smollm", "benchmark") => "real+synthetic: finite/exit signal + config acceptance; no throughput parity",
        ("smollm", "ab") => "CPU-only narrow-kernel microbenchmark; no Silk parity claim",
        ("smollm", "generate") => "real: greedy token parity CPU<->Silk (f32/bf16/native, INT8, flash off/on+kv-chunk)",
        ("smollm", "profile") => "synthetic only: profile signal; real-weights profile rejected",
        ("qwen", "") => "real+synthetic: tools/plain prompt CPU<->Silk parity (KV on; flash off/on+kv-chunk)",
        ("qwen", "tools") => "real: tool-loop CPU<->Silk parity (KV on/off; flash off/on+kv-chunk)",
        ("qwen", "distill") => "real: teacher/token/distill completion CPU<->Silk parity (f32/bf16/native)",
        ("qwen", "benchmark") => "real+synthetic: finite/exit signal + config acceptance; no throughput parity",
        ("qwen", "profile") => "real+synthetic: phase-summary/exit signal; no numeric parity",
        _ => "unspecified",
    };

    internal static IReadOnlyList<SmolLmQwenParityRow> ComputeRows()
    {
        var rows = new List<SmolLmQwenParityRow>();
        foreach (string model in Models)
        {
            if (!Program.SupportedModes.TryGetValue(model, out var modes))
                continue;

            foreach (string mode in modes)
            {
                bool silk = Program.SilkModes.TryGetValue(model, out var silkModes) && silkModes.Contains(mode);
                rows.Add(new SmolLmQwenParityRow(
                    model,
                    ModeDisplay(mode),
                    CpuSupported: true,
                    SilkSupported: silk,
                    CpuPrecision: PrecisionList(model, mode, DeviceKind.Cpu),
                    SilkPrecision: silk ? PrecisionList(model, mode, DeviceKind.Silk) : "reject (not in SilkModes)",
                    Synthetic: SyntheticCell(model, mode),
                    Adapter: AdapterCell(model, mode),
                    Quantization: QuantizationCell(silk),
                    FlashDecode: FlashDecodeCell(silk),
                    KvCache: KvCacheCell(model, mode),
                    ParityScope: ParityScopeCell(model, mode)));
            }
        }
        return rows;
    }

    internal static string RenderMarkdown()
    {
        var sb = new StringBuilder();
        sb.AppendLine("#### SmolLM/Qwen mode/config parity contract");
        sb.AppendLine();
        sb.AppendLine("Derived from `Program.SupportedModes`/`Program.SilkModes` and `SupportMatrix.ValidatePrecisionSelection`. `OK` means the CLI accepts the combination; `reject` means it fails loudly before model load (no silent fallback/ignore). Every row accepts `f32` on CPU and Silk where exposed; precision cells list all accepted precisions (synthetic rows are separate and follow the same precision rules except `smollm profile` is synthetic-only).");
        sb.AppendLine();
        sb.AppendLine("- **Unsupported boundaries:** `smollm ab --silk` rejected (`ab` not in `SilkModes`); real-weights `smollm profile` rejected on CPU and Silk (synthetic-only); `smollm ab --precision native` rejected; Qwen `fp16` rejected on CPU and Silk for every mode; `--silk fp16` rejected for SmolLM; CPU `bf16` rejected for Qwen default/tools/profile (benchmark/distill only).");
        sb.AppendLine("- **Quantization (`smollm`/`qwen` only):** `--quantization <none|int8|int4>`; `int8` is INT8 block-32 with F32 activations/accumulators on CPU and Silk; `int4` requires `--silk` (CPU rejected); `--gguf` rejects quantization (including env); `NIVARA_QUANT_INT8=1|true` promotes unspecified to `int8` (explicit `--quantization` wins).");
        sb.AppendLine("- **Flash-decode:** `--flash-decode <on|off>` and `--flash-decode-kv-chunk <positive int>` require `--silk` and are supported only for `smollm`/`qwen`; `kv-chunk` requires explicit `--flash-decode on` (`off` rejects; no silent ignore).");
        sb.AppendLine("- **KV cache:** enabled by default on generation paths; `--no-kv-cache` is the `qwen tools` path only (bare `qwen` included; `--plain` rejects it; `smollm` and `qwen benchmark/profile/distill` reject it).");
        sb.AppendLine("- **Adapters:** `--adapter`/`--merge-adapter` apply to `smollm` default/benchmark/generate/profile and `qwen` default/tools/benchmark/profile; rejected for `smollm ab`, `qwen distill`, and `--synthetic-weights`; CPU adapter apply/merge requires float compute (`f32`/`native`); `--merge-adapter --silk` merges into Silk runtime weight buffers natively (no whole-model CPU materialization); INT8/INT4 quantized base weights are not supported for merge.");
        sb.AppendLine();
        sb.AppendLine("| Model | Mode | CPU | Silk (`--silk`) | Precision (CPU) | Precision (Silk) | Synthetic | Adapter/merge | Quantization | Flash-decode | KV-cache | Parity scope |");
        sb.AppendLine("|---|---|---|---|---|---|---|---|---|---|---|---|");

        foreach (var row in ComputeRows())
        {
            sb.AppendLine($"| {row.Model} | {row.ModeLabel} | {(row.CpuSupported ? "OK" : "reject")} | {(row.SilkSupported ? "OK" : "reject")} | {row.CpuPrecision} | {row.SilkPrecision} | {row.Synthetic} | {row.Adapter} | {row.Quantization} | {row.FlashDecode} | {row.KvCache} | {row.ParityScope} |");
        }

        sb.AppendLine();
        return sb.ToString();
    }
}
