using System.Text;

namespace NivaraChat;

internal enum DeviceKind
{
    Cpu,
    Silk,
}

internal sealed record MainModeContract(
    string Mode,
    bool SilkAccepted,
    bool RequiresOllama,
    bool RequiresEmbedder,
    string KnobGroups,
    string Notes);

internal sealed record SubModeContract(
    string Surface,
    string Mode,
    bool CpuSupported,
    bool SilkSupported,
    string Precision,
    string Quantization,
    string FlashDecode,
    string KvCache,
    string Adapter,
    string Notes);

internal static class SupportMatrix
{
    // Main CLI modes (non-delegated). Source of truth: NivaraChatCli.BuildModes() + Program dispatch.
    internal static readonly string[] MainModesInOrder =
    [
        "--train",
        "--workflow",
        "--interactive",
        "--agents",
        "--handoff",
        "--tools",
        "--critic",
        "--embed",
        "--rag",
        "--rag-adaptive",
        "--rag-adaptive-eval",
        "--rag-agent",
        "--rag-multiview",
        "--rag-eval",
        "--rag-learn",
        "--rag-space",
        "--intent-train",
        "--intent",
        "--online-learning",
    ];

    // Delegated sub-CLI surfaces. Source of truth: Program dispatch + SmollmMode/QwenMode/TransformerMode/ChatMode.
    internal static readonly string[] DelegatedModes = ["--tinyshakespeare", "--smollm", "--qwen", "--chat"];

    internal static readonly string[] SmollmSubModes = ["chat", "plain"];
    internal static readonly string[] QwenSubModes = ["tools-weather", "tools-nivara", "tools-space", "chat", "plain", "ecommerce-extract", "worklog"];
    internal static readonly string[] ChatSubModes = ["(default)"];

    public static IReadOnlyList<MainModeContract> ComputeMainModeEntries()
    {
        return
        [
            new("--train", true, false, false, "common(--text/--silk)", "Training path; --silk uses Silk/OpenCL trainers/classifiers where supported; no CPU fallback when --silk is selected and a Silk component is unavailable."),
            new("--workflow", true, false, false, "common + llm(--ollama/--model/--api-key)", "Workflow pipeline; --silk uses Silk classifiers where supported; no CPU fallback when --silk is selected and unavailable."),
            new("--interactive", true, false, false, "common + llm", "Interactive agents pipeline; --silk uses Silk classifiers where supported; no CPU fallback when --silk is selected and unavailable."),
            new("--agents", true, false, false, "common + llm", "Agents pipeline; --silk uses Silk classifiers where supported; no CPU fallback when --silk is selected and unavailable."),
            new("--handoff", true, true, false, "common + llm + --threshold", "Requires --ollama. --silk uses Silk classifiers where supported; no CPU fallback when --silk is selected and unavailable."),
            new("--tools", true, true, false, "common + llm", "Requires --ollama. --silk uses Silk classifiers where supported; no CPU fallback when --silk is selected and unavailable."),
            new("--critic", true, true, false, "common + llm", "Requires --ollama. --silk uses Silk classifiers where supported; no CPU fallback when --silk is selected and unavailable."),
            new("--embed", true, false, true, "common + embedder(--embedder/--embedder-model-dir)", "Requires --embedder. --silk uses Silk embedder; no CPU fallback when --silk is selected and unavailable."),
            new("--rag", true, false, false, "common + embedder + rag/index + llm(optional)", "RAG retrieval (LLM optional). --silk uses Silk embedder/index path where supported; no CPU fallback when --silk is selected and unavailable."),
            new("--rag-adaptive", true, false, false, "common + embedder + rag/index + llm(optional)", "Adaptive RAG (Laya decision layer). --silk uses Silk embeddings and Silk Laya encoder path where supported; no CPU fallback when --silk is selected and unavailable."),
            new("--rag-adaptive-eval", true, false, false, "common + embedder + rag/index + adaptive-eval knobs + llm(optional flags accepted)", "Adaptive eval (Laya). --silk uses Silk embeddings + Silk Laya encoder/head training path where supported; parity/diagnostic reporting; no CPU fallback when --silk is selected and unavailable."),
            new("--rag-agent", true, false, false, "common + embedder + rag/index + llm(optional)", "RAG agent. --silk uses Silk embedder/index path where supported; no CPU fallback when --silk is selected and unavailable."),
            new("--rag-multiview", true, false, false, "common + embedder + rag/index + multiview/explore/report/weights/queries", "Multi-view RAG. --silk uses Silk embedder/index path where supported; no CPU fallback when --silk is selected and unavailable."),
            new("--rag-eval", true, true, false, "common + embedder + rag/index + llm + eval knobs", "Requires --ollama. --silk uses Silk embedder/index path where supported; no CPU fallback when --silk is selected and unavailable."),
            new("--rag-learn", true, false, false, "common + embedder + rag/index + learn/multiview knobs", "Differentiable retrieval. --silk uses Silk embedder and Silk fusion training path where supported; no CPU fallback when --silk is selected and unavailable."),
            new("--rag-space", true, true, false, "common + embedder + rag/index + llm", "Requires --ollama. --silk uses Silk embedder/index path where supported; no CPU fallback when --silk is selected and unavailable."),
            new("--intent-train", true, false, false, "common(--text/--silk)", "Intent training. --silk uses Silk trainer path where supported; no CPU fallback when --silk is selected and unavailable."),
            new("--intent", true, true, true, "common + llm + embedder + --threshold", "Requires --ollama and --embedder. --silk uses Silk classifier/embedder paths where supported; no CPU fallback when --silk is selected and unavailable."),
            new("--online-learning", true, true, false, "common + llm + --threshold", "Requires --ollama. --silk uses Silk classifier/training path where supported; no CPU fallback when --silk is selected and unavailable."),
        ];
    }

    public static IReadOnlyList<SubModeContract> ComputeSubModeEntries()
    {
        var entries = new List<SubModeContract>();

        foreach (var mode in SmollmSubModes)
        {
            entries.Add(new SubModeContract(
                Surface: "smollm",
                Mode: mode,
                CpuSupported: true,
                SilkSupported: true,
                Precision: "default=native; accepted=f32|bf16|fp16|native (canonical). CPU fp16 rejected for SmolLM generation. Silk fp16 rejected.",
                Quantization: "default=none; accepted=none|int8|int4; non-none requires --silk (no silent fallback).",
                FlashDecode: "--flash-decode on|off (default off) + --flash-decode-kv-chunk <positive int> (default 256); requires --silk; kv-chunk requires explicit --flash-decode; kv-chunk with off rejected.",
                KvCache: "default on; --kv-cache / --no-kv-cache.",
                Adapter: "--adapter <path> and/or --merge-adapter <path> (.nva/.gguf/PEFT dir as supported by loader). --merge-adapter with --silk merges into Silk runtime weight buffers natively (no whole-model CPU materialization); INT8/INT4 quantized base weights are not supported for merge.",
                Notes: "Sub-CLI validates args and fails loudly on unknown/wrong/missing/invalid options. No CPU fallback when --silk is selected."));
        }

        foreach (var mode in QwenSubModes)
        {
            var modeNote = mode switch
            {
                "ecommerce-extract" => "Requires --silk and --adapter or --merge-adapter and --text. Silk-only showcase.",
                "worklog" => "Rejects --merge-adapter and sampling knobs (--temperature/--top-p/--seed). Greedy/deterministic showcase.",
                "tools-space" => "Accepts RAG/index/embedder knobs for corpus selection; LLM tool loop uses Silk/CPU Qwen path per --silk.",
                _ => "Qwen chat/tools/plain/worklog submode."
            };

            entries.Add(new SubModeContract(
                Surface: "qwen",
                Mode: mode,
                CpuSupported: mode != "ecommerce-extract",
                SilkSupported: true,
                Precision: "default=native; accepted=f32|bf16|fp16|native (canonical). fp16 rejected. bf16 rejected on CPU (non-Silk) for Qwen mode; f32/native accepted on CPU; Silk accepts f32/bf16/native.",
                Quantization: "default=none; accepted=none|int8|int4; non-none requires --silk (no silent fallback).",
                FlashDecode: "--flash-decode on|off (default off) + --flash-decode-kv-chunk <positive int> (default 256); requires --silk; kv-chunk requires explicit --flash-decode; kv-chunk with off rejected.",
                KvCache: "default on; --kv-cache / --no-kv-cache.",
                Adapter: "--adapter <path> and/or --merge-adapter <path> (.nva/.gguf/PEFT dir as supported by loader). If both set, merge wins (warning). --merge-adapter with --silk merges into Silk runtime weight buffers natively (no whole-model CPU materialization); INT8/INT4 quantized base weights are not supported for merge.",
                Notes: modeNote + " Sub-CLI validates args and fails loudly on unknown/wrong/missing/invalid options. No CPU fallback when --silk is selected."));
        }

        entries.Add(new SubModeContract(
            Surface: "tinyshakespeare",
            Mode: "(default)",
            CpuSupported: true,
            SilkSupported: true,
            Precision: "N/A (F32 training/generation path; no --precision knob).",
            Quantization: "N/A.",
            FlashDecode: "N/A.",
            KvCache: "default on; --kv-cache / --no-kv-cache.",
            Adapter: "N/A.",
            Notes: "Silk generation/training paths available via --silk. Sub-CLI validates args and fails loudly on unknown/wrong/missing options. No quantization/precision/flash-decode/adapter knobs."));

        foreach (var mode in ChatSubModes)
        {
            entries.Add(new SubModeContract(
                Surface: "chat",
                Mode: mode,
                CpuSupported: false,
                SilkSupported: true,
                Precision: "N/A (Phase 1 local GGUF/HF loader path; no --precision knob).",
                Quantization: "N/A.",
                FlashDecode: "N/A.",
                KvCache: "default on; --kv-cache / --no-kv-cache.",
                Adapter: "N/A.",
                Notes: "Local GGUF/HF chat (Silk-only). Requires --silk and --model <.gguf|hf-dir>. GGUF can load without --tokenizer when embedded tokenizer metadata is supported (gpt2 BPE with tokens+merges+token_type+known pre); --tokenizer <hf-dir> remains supported as explicit override. --template auto|qwen|llama (default auto). --text single-shot; omit for REPL. Generation knobs: --max-new-tokens/--temperature/--top-p/--seed. Unsupported features/options/tokenizer metadata fail loudly; no silent fallback; Silk-only (no CPU fallback)."));
        }

        return entries;
    }

    public static string RenderMarkdown()
    {
        var sb = new StringBuilder();
        sb.AppendLine("### NivaraChat Mode/knob support matrix (authoritative)");
        sb.AppendLine();
        sb.AppendLine("This matrix is the single source of truth for NivaraChat CLI mode/knob support. It is enforced by `tests/Nivara.Tests/Inference/SilkParityContractGateTests.cs` and must stay aligned with `samples/NivaraChat/NivaraChatCli.cs`, `samples/NivaraChat/Program.cs`, `samples/NivaraChat/SmolLM/SmollmMode.cs`, `samples/NivaraChat/Qwen/QwenMode.cs`, `samples/NivaraChat/Transformer/TransformerMode.cs`, and `samples/NivaraChat/Modes/ChatMode.cs`. When behavior changes, update this matrix, README, docs, and tests together.");
        sb.AppendLine();
        sb.AppendLine("**Conventions**");
        sb.AppendLine("- `OK` = accepted/supported by the CLI for that surface.");
        sb.AppendLine("- `required` = flag must be provided.");
        sb.AppendLine("- `-` / `N/A` = not applicable / not a supported knob for that surface (rejected when passed to a mode that does not accept it).");
        sb.AppendLine("- `--silk` means Silk/OpenCL backend requested. When selected, Silk-required components fail loudly if unavailable (no CPU fallback). CPU is used only when `--silk` is not selected.");
        sb.AppendLine("- Sub-CLIs (`--smollm`, `--qwen`, `--tinyshakespeare`, `--chat`) delegate arg validation to their own parsers and must fail loudly on unknown/wrong/invalid options.");

        sb.AppendLine();
        sb.AppendLine("#### Main CLI modes (NivaraChatCli/Program)");
        sb.AppendLine();
        sb.AppendLine("| Mode | `--silk` | `--ollama/--model/--api-key` | `--embedder` | Key knob groups | Notes |");
        sb.AppendLine("|---|---|---|---|---|---|");
        foreach (var e in ComputeMainModeEntries())
        {
            sb.AppendLine($"| `{e.Mode}` | {(e.SilkAccepted ? "OK" : "-")} | {(e.RequiresOllama ? "required (`--ollama`)" : "OK/- (mode-specific)")} | {(e.RequiresEmbedder ? "required (`--embedder`)" : "OK/- (mode-specific)")} | {Escape(e.KnobGroups)} | {Escape(e.Notes)} |");
        }

        sb.AppendLine();
        sb.AppendLine("#### Delegated sub-CLI surfaces (Silk-advertised)");
        sb.AppendLine();
        sb.AppendLine("| Surface | Mode/submode | CPU | Silk (`--silk`) | Precision | Quantization | Flash-decode | KV cache | Adapter / merge-adapter | Notes |");
        sb.AppendLine("|---|---|---|---|---|---|---|---|---|---|");
        foreach (var e in ComputeSubModeEntries())
        {
            sb.AppendLine($"| `{e.Surface}` | `{e.Mode}` | {(e.CpuSupported ? "OK" : "-")} | {(e.SilkSupported ? "OK" : "-")} | {Escape(e.Precision)} | {Escape(e.Quantization)} | {Escape(e.FlashDecode)} | {Escape(e.KvCache)} | {Escape(e.Adapter)} | {Escape(e.Notes)} |");
        }

        sb.AppendLine();
        sb.AppendLine("**Special cases (must read)**");
        sb.AppendLine("- **No silent fallback.** `--silk` means the Silk/OpenCL path is required for the components that support it in that mode; unavailable/misconfigured Silk fails loudly.");
        sb.AppendLine("- **SmolLM precision/quant/flash-decode.** `fp16` is rejected for SmolLM generation on CPU and rejected on Silk. Quantization non-none requires `--silk`. Flash-decode options require `--silk` and explicit/consistent values.");
        sb.AppendLine("- **Qwen precision/quant/flash-decode/mode constraints.** `fp16` is rejected. `bf16` is rejected on CPU (non-Silk) for Qwen modes; Silk accepts `f32/bf16/native`. `ecommerce-extract` is Silk-only and requires adapter/merge-adapter + text. `worklog` is greedy/deterministic and rejects `--merge-adapter` and sampling knobs.");
        sb.AppendLine("- **RAG / Laya adaptive surfaces.** `--rag*` and `--embed` use the Silk embedder/index path when `--silk` is selected. `--rag-adaptive` / `--rag-adaptive-eval` also use the Laya decision/encoder path (and adaptive-eval can use Silk head-training/parity paths) when `--silk` is selected.");
        sb.AppendLine("- **TinyShakespeare.** Supports `--silk` and KV-cache options; no precision/quantization/flash-decode/adapter knobs.");
        sb.AppendLine("- **Local GGUF/HF chat (`--chat`).** Silk-only. Requires `--model <.gguf|hf-dir>` and `--silk`. A GGUF model can load without `--tokenizer` when embedded tokenizer metadata is supported (gpt2 BPE with tokens+merges+token_type+known pre); `--tokenizer <hf-dir>` remains supported as an explicit override. Missing/unsupported embedded tokenizer metadata fails loudly with an actionable diagnostic. Supported knobs: `--template auto|qwen|llama`, `--text`, `--max-new-tokens`, `--temperature`, `--top-p`, `--seed`, `--kv-cache`/`--no-kv-cache`. Unknown/invalid options and unsupported model features/templates/tokenizers fail loudly (exit 1).");

        return sb.ToString();
    }

    static string Escape(string value) => value.Replace("|", "\\|").Replace("\r", " ").Replace("\n", " ");
}
