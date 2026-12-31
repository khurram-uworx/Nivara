namespace Nivara.AI;

/// <summary>
/// Minimal tokenizer surface used by local GGUF/HF chat loading and prompt rendering.
/// </summary>
public interface ILocalChatTokenizer
{
    /// <summary>Gets the vocabulary size.</summary>
    int VocabSize { get; }

    /// <summary>Returns the token id for an exact token string, or -1 when unknown.</summary>
    int TokenId(string token);

    /// <summary>Encodes text to token ids.</summary>
    IReadOnlyList<int> Encode(string text);

    /// <summary>Decodes token ids to text.</summary>
    string Decode(IReadOnlyList<int> ids);
}
