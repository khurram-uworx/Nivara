using Nivara.Silk;

namespace Nivara.AI;

internal static class LoraTargetMapping
{
    internal static readonly string[] PeftCanonicalOrder = ["q", "k", "v", "o", "gate", "up", "down"];
    internal static readonly string[] ManifestCanonicalOrder = ["q", "k", "v", "o", "gate", "up", "down", "ffn"];

    static readonly HashSet<string> KnownCanonicalTargets = new(StringComparer.OrdinalIgnoreCase)
    {
        "q", "k", "v", "o", "gate", "up", "down", "ffn"
    };

    internal static string[] ParseCanonicalTargets(string targets)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(targets);
        return NormalizeCanonicalTargets(targets.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries));
    }

    internal static string[] NormalizeCanonicalTargets(IReadOnlyList<string> targets)
    {
        ArgumentNullException.ThrowIfNull(targets);
        if (targets.Count == 0)
            throw new ArgumentException("Adapter targets must not be empty.", nameof(targets));

        var normalized = new string[targets.Count];
        var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        for (int i = 0; i < targets.Count; i++)
        {
            var raw = targets[i]?.Trim() ?? string.Empty;
            if (string.IsNullOrWhiteSpace(raw))
                throw new ArgumentException($"Adapter target at position {i} is empty.", nameof(targets));

            if (raw.Contains('.', StringComparison.Ordinal))
                raw = raw[(raw.LastIndexOf('.') + 1)..];

            var canonical = raw.ToLowerInvariant();
            if (!KnownCanonicalTargets.Contains(canonical))
                throw new ArgumentException($"Unknown LoRA target '{targets[i]}'. Expected q,k,v,o,gate,up,down,ffn.", nameof(targets));

            if (!seen.Add(canonical))
                throw new ArgumentException($"Duplicate LoRA target '{canonical}'. Adapter targets must be a distinct set.", nameof(targets));

            normalized[i] = canonical;
        }

        var canonicalOrder = normalized.OrderBy(CanonicalManifestOrderIndex).ThenBy(x => x, StringComparer.Ordinal).ToArray();
        if (!normalized.SequenceEqual(canonicalOrder, StringComparer.Ordinal))
            throw new ArgumentException($"LoRA adapter targets must be in canonical order. Expected [{string.Join(", ", canonicalOrder)}], got [{string.Join(", ", normalized)}].", nameof(targets));

        return normalized;
    }


    static int CanonicalManifestOrderIndex(string target)
    {
        for (int i = 0; i < ManifestCanonicalOrder.Length; i++)
        {
            if (string.Equals(target, ManifestCanonicalOrder[i], StringComparison.Ordinal))
                return i;
        }

        return int.MaxValue;
    }

    internal static string[] NormalizePeftTargets(IReadOnlyList<string> targets, string source)
    {
        var normalized = new List<string>(targets.Count);
        foreach (var target in targets)
        {
            if (string.IsNullOrWhiteSpace(target))
                throw new InvalidOperationException($"PEFT LoRA adapter '{source}' contains an empty target_modules entry.");

            var canonical = NormalizePeftTargetName(target);
            if (!normalized.Contains(canonical, StringComparer.Ordinal))
                normalized.Add(canonical);
        }

        if (normalized.Count == 0)
            throw new InvalidOperationException($"PEFT LoRA adapter '{source}' does not contain any supported target_modules.");

        // Preserve canonical order for deterministic artifact layout.
        return PeftCanonicalOrder.Where(normalized.Contains).ToArray();
    }

    internal static string NormalizePeftTargetName(string target)
    {
        var raw = target.Trim();
        if (raw.Contains('.', StringComparison.Ordinal))
            raw = raw[(raw.LastIndexOf('.') + 1)..];

        var canonical = raw.ToLowerInvariant() switch
        {
            "q" or "q_proj" => "q",
            "k" or "k_proj" => "k",
            "v" or "v_proj" => "v",
            "o" or "o_proj" => "o",
            "gate" or "gate_proj" => "gate",
            "up" or "up_proj" => "up",
            "down" or "down_proj" => "down",
            "ffn" => "ffn",
            _ => throw new InvalidOperationException($"Unsupported PEFT LoRA target module '{target}'. Supported targets: q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj.")
        };

        if (canonical == "ffn")
            throw new InvalidOperationException("PEFT LoRA target 'ffn' is ambiguous for PEFT import/export. Use explicit gate_proj,up_proj,down_proj targets.");

        return canonical;
    }

    internal static string ToPeftTargetName(string canonical) => canonical switch
    {
        "q" => "q_proj",
        "k" => "k_proj",
        "v" => "v_proj",
        "o" => "o_proj",
        "gate" => "gate_proj",
        "up" => "up_proj",
        "down" => "down_proj",
        _ => throw new InvalidOperationException($"Unsupported canonical LoRA target '{canonical}'.")
    };

    internal static string ToPeftModuleName(string canonical) => canonical switch
    {
        "q" => "self_attn.q_proj",
        "k" => "self_attn.k_proj",
        "v" => "self_attn.v_proj",
        "o" => "self_attn.o_proj",
        "gate" => "mlp.gate_proj",
        "up" => "mlp.up_proj",
        "down" => "mlp.down_proj",
        _ => throw new InvalidOperationException($"Unsupported canonical LoRA target '{canonical}'.")
    };

    internal static bool TryParsePeftTensorTarget(string proj, string moduleGroup, out string canonical)
    {
        canonical = proj.ToLowerInvariant() switch
        {
            "q_proj" when string.Equals(moduleGroup, "self_attn", StringComparison.OrdinalIgnoreCase) => "q",
            "k_proj" when string.Equals(moduleGroup, "self_attn", StringComparison.OrdinalIgnoreCase) => "k",
            "v_proj" when string.Equals(moduleGroup, "self_attn", StringComparison.OrdinalIgnoreCase) => "v",
            "o_proj" when string.Equals(moduleGroup, "self_attn", StringComparison.OrdinalIgnoreCase) => "o",
            "gate_proj" when string.Equals(moduleGroup, "mlp", StringComparison.OrdinalIgnoreCase) => "gate",
            "up_proj" when string.Equals(moduleGroup, "mlp", StringComparison.OrdinalIgnoreCase) => "up",
            "down_proj" when string.Equals(moduleGroup, "mlp", StringComparison.OrdinalIgnoreCase) => "down",
            _ => null!
        };

        return canonical is not null;
    }

    internal static SilkLlamaLoRATarget ParseSilkTargets(string targets)
    {
        var normalized = ParseCanonicalTargets(targets);
        return ParseNormalizedSilkTargets(normalized);
    }

    internal static SilkLlamaLoRATarget ParseSilkTargets(IReadOnlyList<string> targets)
    {
        var normalized = NormalizeCanonicalTargets(targets);
        return ParseNormalizedSilkTargets(normalized);
    }

    internal static SilkLlamaLoRATarget ParseNormalizedSilkTargets(IReadOnlyList<string> normalized)
    {
        var result = SilkLlamaLoRATarget.None;
        foreach (var part in normalized)
        {
            result |= part switch
            {
                "q" => SilkLlamaLoRATarget.Q,
                "k" => SilkLlamaLoRATarget.K,
                "v" => SilkLlamaLoRATarget.V,
                "o" => SilkLlamaLoRATarget.O,
                "gate" => SilkLlamaLoRATarget.Gate,
                "up" => SilkLlamaLoRATarget.Up,
                "down" => SilkLlamaLoRATarget.Down,
                "ffn" => SilkLlamaLoRATarget.FFN,
                _ => throw new ArgumentException($"Unknown LoRA target '{part}'. Expected q,k,v,o,gate,up,down,ffn.")
            };
        }

        if (result == SilkLlamaLoRATarget.None)
            result = SilkLlamaLoRATarget.Q | SilkLlamaLoRATarget.V;

        return result;
    }

    internal static string ToCanonicalTargetName(SilkLlamaLoRATarget target) => target switch
    {
        SilkLlamaLoRATarget.Q => "q",
        SilkLlamaLoRATarget.K => "k",
        SilkLlamaLoRATarget.V => "v",
        SilkLlamaLoRATarget.O => "o",
        SilkLlamaLoRATarget.Gate => "gate",
        SilkLlamaLoRATarget.Up => "up",
        SilkLlamaLoRATarget.Down => "down",
        _ => throw new ArgumentOutOfRangeException(nameof(target), target, "Unsupported single target.")
    };
}
