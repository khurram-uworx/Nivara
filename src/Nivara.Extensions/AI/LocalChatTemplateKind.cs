namespace Nivara.AI;

/// <summary>
/// Chat template family used by a local Llama-family chat bundle.
/// </summary>
public enum LocalChatTemplateKind
{
    /// <summary>Qwen ChatML template (<c>&lt;|im_start|&gt;</c>/<c>&lt;|im_end|&gt;</c>, Qwen system default).</summary>
    Qwen,

    /// <summary>Llama/SmolLM ChatML template (<c>&lt;|im_start|&gt;</c>/<c>&lt;|im_end|&gt;</c>).</summary>
    Llama,

    /// <summary>Mistral/Llama-instruct template (<c>[INST]</c>/<c>[/INST]</c> with BOS/EOS).</summary>
    Mistral
}
