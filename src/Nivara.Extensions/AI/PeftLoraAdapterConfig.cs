using System.Text.Json.Serialization;

namespace Nivara.AI;

/// <summary>
/// Represents a Hugging Face PEFT LoRA adapter configuration (<c>adapter_config.json</c> subset).
/// </summary>
public sealed class PeftLoraAdapterConfig
{
    /// <summary>Gets or sets the PEFT type (expected: <c>LORA</c>).</summary>
    [JsonPropertyName("peft_type")]
    public string? PeftType { get; set; }

    /// <summary>Gets or sets the LoRA rank.</summary>
    [JsonPropertyName("r")]
    public int? Rank { get; set; }

    /// <summary>Gets or sets the LoRA alpha scaling factor.</summary>
    [JsonPropertyName("lora_alpha")]
    public float? LoraAlpha { get; set; }

    /// <summary>Gets or sets an alternate alpha field name used by some configs.</summary>
    [JsonPropertyName("alpha")]
    public float? Alpha { get; set; }

    /// <summary>Gets or sets the target module names.</summary>
    [JsonPropertyName("target_modules")]
    public List<string>? TargetModules { get; set; }

    /// <summary>Gets or sets the base model identifier/path.</summary>
    [JsonPropertyName("base_model_name_or_path")]
    public string? BaseModelNameOrPath { get; set; }

    /// <summary>Gets or sets the LoRA bias mode (supported: <c>none</c>).</summary>
    [JsonPropertyName("bias")]
    public string? Bias { get; set; }

    /// <summary>Gets or sets modules to save (unsupported when non-empty).</summary>
    [JsonPropertyName("modules_to_save")]
    public List<string>? ModulesToSave { get; set; }

    /// <summary>Gets or sets the optional task type.</summary>
    [JsonPropertyName("task_type")]
    public string? TaskType { get; set; }
}
