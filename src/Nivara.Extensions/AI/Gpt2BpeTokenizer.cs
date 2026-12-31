using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace Nivara.AI;

/// <summary>
/// GPT-2 byte-level BPE tokenizer (as used by SmolLM's <c>GPT2Tokenizer</c>, with
/// <c>add_prefix_space:false</c>). Loads <c>vocab.json</c> + <c>merges.txt</c>, maps raw
/// bytes to printable unicode (HF <c>bytes_to_unicode</c>), pretokenizes with the GPT-2
/// regex, and applies BPE merges. This reproduces HuggingFace token IDs exactly, which the
/// Microsoft <c>BpeTokenizer</c> cannot (it has no byte-level normalizer/pretokenizer).
/// </summary>
public sealed class Gpt2BpeTokenizer : ILocalChatTokenizer
{
    static readonly Regex BytePretoken = new(
        "'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+",
        RegexOptions.Compiled | RegexOptions.CultureInvariant);

    readonly Dictionary<string, int> vocab;
    readonly Dictionary<int, string> idToToken;
    readonly Dictionary<(string, string), int> mergeRanks;
    readonly Dictionary<char, string> byteToChar;
    readonly Dictionary<string, char> charToByte;
    readonly Dictionary<string, int> addedTokens;
    readonly HashSet<int> addedTokenIds;
    readonly int unkTokenId;

    /// <summary>
    /// When the tokenizer.json declares a <c>Split</c> pretokenizer with a regex (Qwen-style
    /// pipeline), that regex is applied to the RAW normalized text first and each resulting
    /// chunk is byte-mapped afterwards — matching HuggingFace's Split + ByteLevel(use_regex:false)
    /// composition. Null applies the built-in GPT-2 pattern to the RAW text, the same order, which
    /// is what SmolLM's <c>Gpt2BpeTokenizer(vocab, merges)</c> construction relies on.
    /// </summary>
    readonly Regex? declaredSplitRegex;

    /// <summary>
    /// When true, text is NFC-normalized before pretokenizing, for tokenizers whose serialized
    /// <c>normalizer</c> declares NFC (ModernBERT does). Off unless
    /// <see cref="LoadFromTokenizerJson"/> is asked for it, so the SmolLM and Qwen encode paths
    /// stay byte-identical.
    /// </summary>
    readonly bool normalizeNfc;

    /// <summary>
    /// Gets the number of distinct token ids this tokenizer knows. Added tokens whose id is already
    /// claimed by the base vocab do not add an id — ModernBERT declares <c>|||IP_ADDRESS|||</c> at id
    /// 0 and <c>&lt;|padding|&gt;</c> at id 1, both of which exist in the 50280-entry base vocab, so
    /// its 116 added tokens span 50368 distinct ids in total, not 50396. That matches
    /// HuggingFace's <c>len(tokenizer)</c> and the model's <c>vocab_size</c>.
    /// </summary>
    public int VocabSize => idToToken.Count;

    /// <summary>Gets the unknown-token id.</summary>
    public int UnknownTokenId => unkTokenId;

    /// <summary>
    /// Returns the token id for an exact token — either a base-vocab entry or an added token
    /// (special tokens such as <c>&lt;|im_start|&gt;</c> that byte-level BPE would otherwise split).
    /// Returns -1 when the token is not known.
    /// </summary>
    public int TokenId(string token)
    {
        ArgumentNullException.ThrowIfNull(token);
        if (vocab.TryGetValue(token, out var id))
            return id;
        return addedTokens.TryGetValue(token, out id) ? id : -1;
    }

    /// <summary>
    /// Loads the tokenizer from <c>vocab.json</c> and <c>merges.txt</c>, optionally merging the
    /// added tokens declared in a <c>tokenizer.json</c> (either the Qwen-style <c>added_tokens</c>
    /// array or the HF <c>added_tokens_decoder</c> dict).
    /// </summary>
    /// <param name="vocabPath">Path to vocab.json</param>
    /// <param name="mergesPath">Path to merges.txt</param>
    /// <param name="unkToken">Unknown-token string (must be a known token); defaults to &lt;|endoftext|&gt;</param>
    /// <param name="tokenizerJsonPath">Optional path to tokenizer.json whose added tokens are merged in</param>
    /// <param name="normalizeNfc">Optional override for NFC normalization behavior.</param>
    public Gpt2BpeTokenizer(
        string vocabPath,
        string mergesPath,
        string unkToken = "<|endoftext|>",
        string? tokenizerJsonPath = null,
        bool? normalizeNfc = null)
        : this(JsonVocab(File.ReadAllText(vocabPath)), ReadMergesFile(mergesPath), tokenizerJsonPath, unkToken, normalizeNfc)
    {
    }

    Gpt2BpeTokenizer(
        Dictionary<string, int> vocab,
        List<(string, string)> merges,
        string? tokenizerJsonPath,
        string unkToken,
        bool? normalizeNfcOverride = null)
        : this(vocab, merges, tokenizerJsonPath, unkToken, normalizeNfcOverride, null, null)
    {
    }

    Gpt2BpeTokenizer(
        Dictionary<string, int> vocab,
        List<(string, string)> merges,
        string? tokenizerJsonPath,
        string unkToken,
        bool? normalizeNfcOverride,
        Regex? declaredSplitRegexOverride,
        IEnumerable<KeyValuePair<string, int>>? addedTokenOverrides)
    {
        this.vocab = vocab;
        idToToken = new Dictionary<int, string>(vocab.Count);
        foreach (var (token, id) in vocab)
            idToToken[id] = token;

        addedTokens = new Dictionary<string, int>();
        addedTokenIds = new HashSet<int>();
        declaredSplitRegex = null;
        if (tokenizerJsonPath != null)
        {
            var json = File.ReadAllText(tokenizerJsonPath);
            MergeAddedTokens(json);
            declaredSplitRegex = LoadSplitRegex(json);
            bool derived = ReadNormalizer(json);
            this.normalizeNfc = normalizeNfcOverride ?? derived;
        }
        else
        {
            this.normalizeNfc = normalizeNfcOverride ?? false;
        }

        if (declaredSplitRegexOverride != null)
            declaredSplitRegex = declaredSplitRegexOverride;

        if (addedTokenOverrides != null)
        {
            foreach (var kvp in addedTokenOverrides)
                AddAddedToken(kvp.Key, kvp.Value);
        }

        if (!vocab.TryGetValue(unkToken, out unkTokenId) && !addedTokens.TryGetValue(unkToken, out unkTokenId))
            throw new InvalidOperationException($"Unknown token '{unkToken}' not present in vocab. Vocab has {vocab.Count} tokens.");

        (byteToChar, charToByte) = BuildByteMap();

        mergeRanks = new Dictionary<(string, string), int>(merges.Count);
        for (int i = 0; i < merges.Count; i++)
            mergeRanks[merges[i]] = i;
    }

    /// <summary>
    /// Loads a byte-level BPE tokenizer from a <c>tokenizer.json</c> alone, reading the inline
    /// <c>model.vocab</c> map and <c>model.merges</c> list. Checkpoints that ship only the
    /// serialized tokenizer — ModernBERT, for instance — have no <c>vocab.json</c> / <c>merges.txt</c>
    /// pair to read.
    /// </summary>
    /// <param name="tokenizerJsonPath">Path to tokenizer.json</param>
    /// <param name="unkToken">Unknown-token string (must be a known token)</param>
    /// <param name="normalizeNfc">Apply NFC normalization before pretokenizing, for tokenizers whose
    /// <c>normalizer</c> declares it. Off by default so the SmolLM and Qwen paths are unaffected.</param>
    public static Gpt2BpeTokenizer LoadFromTokenizerJson(
        string tokenizerJsonPath,
        string unkToken = "<|endoftext|>",
        bool? normalizeNfc = null)
    {
        var json = File.ReadAllText(tokenizerJsonPath);
        using var doc = JsonDocument.Parse(json);
        if (!doc.RootElement.TryGetProperty("model", out var model) || model.ValueKind != JsonValueKind.Object)
            throw new InvalidOperationException(
                $"'{tokenizerJsonPath}' has no top-level 'model' object, so it is not a BPE tokenizer.json.");
        if (!model.TryGetProperty("vocab", out var vocabElement))
            throw new InvalidOperationException($"'{tokenizerJsonPath}' has no 'model.vocab'.");
        if (!model.TryGetProperty("merges", out var mergesElement) || mergesElement.ValueKind != JsonValueKind.Array)
            throw new InvalidOperationException($"'{tokenizerJsonPath}' has no 'model.merges' array.");

        return new Gpt2BpeTokenizer(
            JsonVocab(vocabElement),
            ReadInlineMerges(mergesElement),
            tokenizerJsonPath,
            unkToken,
            normalizeNfc);
    }

    internal static Gpt2BpeTokenizer CreateFromGgufGpt2Bpe(
        IReadOnlyList<string> tokens,
        IReadOnlyList<string> merges,
        IReadOnlyList<int> tokenTypes,
        string pre,
        int unkTokenId,
        string source)
    {
        ArgumentNullException.ThrowIfNull(tokens);
        ArgumentNullException.ThrowIfNull(merges);
        ArgumentNullException.ThrowIfNull(tokenTypes);
        ArgumentException.ThrowIfNullOrWhiteSpace(pre);
        ArgumentException.ThrowIfNullOrWhiteSpace(source);

        if (tokens.Count == 0)
            throw new NotSupportedException($"Unsupported embedded GGUF tokenizer in '{source}': tokenizer.ggml.tokens is empty.");
        if (merges.Count == 0)
            throw new NotSupportedException($"Unsupported embedded GGUF tokenizer in '{source}': tokenizer.ggml.merges is empty.");
        if (tokenTypes.Count != tokens.Count)
            throw new NotSupportedException($"Unsupported embedded GGUF tokenizer in '{source}': tokenizer.ggml.token_type length ({tokenTypes.Count}) does not match tokens length ({tokens.Count}).");
        if (unkTokenId < 0 || unkTokenId >= tokens.Count)
            throw new NotSupportedException($"Unsupported embedded GGUF tokenizer in '{source}': unknown_token_id {unkTokenId} is outside token range [0, {tokens.Count}).");

        var vocab = new Dictionary<string, int>(tokens.Count, StringComparer.Ordinal);
        for (int i = 0; i < tokens.Count; i++)
        {
            var token = tokens[i] ?? throw new NotSupportedException($"Unsupported embedded GGUF tokenizer in '{source}': tokenizer.ggml.tokens[{i}] is null.");
            if (!vocab.TryAdd(token, i))
                throw new NotSupportedException($"Unsupported embedded GGUF tokenizer in '{source}': duplicate token string at id {i}.");
        }

        var mergePairs = new List<(string, string)>(merges.Count);
        for (int i = 0; i < merges.Count; i++)
        {
            var merge = merges[i] ?? throw new NotSupportedException($"Unsupported embedded GGUF tokenizer in '{source}': tokenizer.ggml.merges[{i}] is null.");
            int space = merge.IndexOf(' ');
            if (space <= 0 || space >= merge.Length - 1)
                throw new NotSupportedException($"Unsupported embedded GGUF tokenizer in '{source}': tokenizer.ggml.merges[{i}] is not a valid BPE merge entry.");
            mergePairs.Add((merge[..space], merge[(space + 1)..]));
        }

        Regex? pretokenizeRegex = pre switch
        {
            "qwen2" => new Regex(
                @"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
                RegexOptions.Compiled | RegexOptions.CultureInvariant),
            "gpt-2" or "gpt2" => null, // use built-in GPT-2 BytePretoken path
            _ => throw new NotSupportedException($"Unsupported embedded GGUF tokenizer in '{source}': no proven pretokenizer mapping for tokenizer.ggml.pre='{pre}' (no guessing). Supported pre values: qwen2, gpt-2, gpt2.")
        };

        // Control (3) and user-defined (4) tokens are treated as added/special tokens.
        var added = new List<KeyValuePair<string, int>>();
        for (int i = 0; i < tokens.Count; i++)
        {
            int type = tokenTypes[i];
            if (type is 3 or 4)
                added.Add(new KeyValuePair<string, int>(tokens[i], i));
        }

        string unkToken = tokens[unkTokenId];
        return new Gpt2BpeTokenizer(vocab, mergePairs, tokenizerJsonPath: null, unkToken: unkToken, normalizeNfcOverride: false, pretokenizeRegex, added);
    }

    /// <summary>
    /// Encodes text and wraps it in the BERT-family post-processor convention
    /// (<c>[CLS] … [SEP]</c>), matching a <c>TemplateProcessing</c> single sequence.
    /// </summary>
    public IReadOnlyList<int> EncodeWithSpecialTokens(
        string text,
        string clsToken = "[CLS]",
        string sepToken = "[SEP]")
    {
        int clsId = RequireTokenId(clsToken);
        int sepId = RequireTokenId(sepToken);

        var body = Encode(text);
        var ids = new List<int>(body.Count + 2);
        ids.Add(clsId);
        ids.AddRange(body);
        ids.Add(sepId);
        return ids;
    }

    int RequireTokenId(string token)
    {
        int id = TokenId(token);
        if (id < 0)
            throw new InvalidOperationException(
                $"Token '{token}' is not in the vocabulary, so special-token wrapping is not possible.");
        return id;
    }

    static List<(string, string)> ReadMergesFile(string mergesPath)
    {
        var merges = new List<(string, string)>();
        foreach (var line in File.ReadAllLines(mergesPath))
        {
            if (line.Length == 0 || line[0] == '#')
                continue;
            int sp = line.IndexOf(' ');
            if (sp <= 0 || sp == line.Length - 1)
                continue;
            merges.Add((line.Substring(0, sp), line.Substring(sp + 1)));
        }
        return merges;
    }

    /// <summary>
    /// Reads the inline <c>model.merges</c> array. Two encodings are in the wild and both must be
    /// accepted: the <c>"left right"</c> space-separated string (ModernBERT, SmolLM) and the
    /// two-element array (Laya, and current <c>tokenizers</c> builds).
    /// </summary>
    /// <remarks>
    /// The distinction is not cosmetic. A tokenizer whose merges all fail to parse still produces
    /// ids, because any chunk that happens to be a whole vocabulary entry is looked up directly and
    /// only the leftovers fall back to ranked BPE. The result is a tokenizer that agrees with the
    /// reference on well-known words and silently diverges on everything else - which is exactly how
    /// a missing-merge bug stays invisible.
    /// </remarks>
    static List<(string, string)> ReadInlineMerges(JsonElement merges)
    {
        var result = new List<(string, string)>(merges.GetArrayLength());
        foreach (var item in merges.EnumerateArray())
        {
            string? left = null;
            string? right = null;

            if (item.ValueKind == JsonValueKind.Array)
            {
                if (item.GetArrayLength() == 2)
                {
                    left = item[0].GetString();
                    right = item[1].GetString();
                }
            }
            else if (item.ValueKind == JsonValueKind.String)
            {
                string? line = item.GetString();
                if (line != null)
                {
                    int sp = line.IndexOf(' ');
                    if (sp > 0)
                    {
                        left = line[..sp];
                        right = line[(sp + 1)..];
                    }
                }
            }

            if (left is { Length: > 0 } && right is { Length: > 0 })
                result.Add((left, right));
        }
        return result;
    }

    /// <summary>Encodes text into token ids (no special-token wrapping). Added tokens declared in
    /// the tokenizer are emitted as their single ids wherever they appear; everything else is
    /// byte-level BPE encoded.</summary>
    public IReadOnlyList<int> Encode(string text)
    {
        ArgumentNullException.ThrowIfNull(text);
        if (normalizeNfc)
            text = text.Normalize(NormalizationForm.FormC);

        var ids = new List<int>();
        int pos = 0;
        int segmentStart = 0;
        while (pos < text.Length)
        {
            if (TryMatchAddedToken(text, pos, out var token, out var id))
            {
                if (pos > segmentStart)
                    ids.AddRange(EncodeBpeSegment(text[segmentStart..pos]));
                ids.Add(id);
                pos += token.Length;
                segmentStart = pos;
            }
            else
            {
                pos++;
            }
        }
        if (segmentStart < text.Length)
            ids.AddRange(EncodeBpeSegment(text[segmentStart..]));
        return ids;
    }

    /// <summary>Encodes text as byte-level pieces (no special-token wrapping), for diagnostics.
    /// Added tokens are kept as single whole-token pieces.</summary>
    public IReadOnlyList<string> EncodePieces(string text)
    {
        ArgumentNullException.ThrowIfNull(text);
        if (normalizeNfc)
            text = text.Normalize(NormalizationForm.FormC);

        var result = new List<string>();
        int pos = 0;
        int segmentStart = 0;
        while (pos < text.Length)
        {
            if (TryMatchAddedToken(text, pos, out var token, out _))
            {
                if (pos > segmentStart)
                    result.AddRange(BpePieces(text[segmentStart..pos]));
                result.Add(token);
                pos += token.Length;
                segmentStart = pos;
            }
            else
            {
                pos++;
            }
        }
        if (segmentStart < text.Length)
            result.AddRange(BpePieces(text[segmentStart..]));
        return result;
    }

    /// <summary>Runs the byte-level BPE pipeline over a text chunk that contains no added tokens.</summary>
    IReadOnlyList<int> EncodeBpeSegment(string text)
    {
        var ids = new List<int>();

        if (declaredSplitRegex != null)
        {
            // Qwen pipeline: split the RAW normalized text with the declared regex (Isolated),
            //  byte-map each chunk, then BPE per chunk — merges never cross chunk boundaries.
            var normalized = normalizeNfc ? text.Normalize(NormalizationForm.FormC) : text;
            foreach (var chunk in PretokenizeSplit(normalized, declaredSplitRegex))
                AppendChunkIds(ids, chunk);
            return ids;
        }

        foreach (var chunk in ByteMappedChunks(text))
            AppendMappedChunkIds(ids, chunk);
        return ids;
    }

    /// <summary>
    /// Splits <paramref name="text"/> with the GPT-2 pre-tokenizer pattern and byte-maps each chunk.
    /// </summary>
    /// <remarks>
    /// The pattern runs over the RAW text, never over the byte-mapped string. Byte level maps a
    /// space (0x20) to <c>Ġ</c> (U+0120), which <c>\p{L}</c> classifies as a letter, so matching on
    /// the mapped string splits <c>" 2026"</c> into the chunks <c>Ġ</c> and <c>2026</c> and loses
    /// HuggingFace's <c>Ġ20</c> + <c>26</c>. Mapping first also puts the leading space in the wrong
    /// class before punctuation, so <c>" - x"</c> became three chunks instead of two. Chunk
    /// boundaries always fall between chars, so each chunk's UTF-8 bytes stay intact.
    /// </remarks>
    IEnumerable<string> ByteMappedChunks(string text)
    {
        foreach (Match match in BytePretoken.Matches(text))
            yield return MapBytesToChars(match.Value);
    }

    /// <summary>Appends the ids for one already byte-mapped chunk.</summary>
    void AppendMappedChunkIds(List<int> ids, string mapped)
    {
        if (vocab.TryGetValue(mapped, out var directId))
        {
            ids.Add(directId);
            return;
        }

        foreach (var piece in Bpe(mapped))
            ids.Add(vocab.TryGetValue(piece, out var id) ? id : unkTokenId);
    }

    /// <summary>Runs the byte-level BPE pipeline over a text chunk that contains no added tokens,
    /// returning the BPE pieces (not ids).</summary>
    IReadOnlyList<string> BpePieces(string text)
    {
        var result = new List<string>();

        if (declaredSplitRegex != null)
        {
            var normalized = normalizeNfc ? text.Normalize(NormalizationForm.FormC) : text;
            foreach (var chunk in PretokenizeSplit(normalized, declaredSplitRegex))
                foreach (var piece in Bpe(MapBytesToChars(chunk)))
                    result.Add(piece);
            return result;
        }

        foreach (var chunk in ByteMappedChunks(text))
            result.AddRange(Bpe(chunk));
        return result;
    }

    /// <summary>
    /// Encodes a single pretoken chunk: maps its bytes to the byte-level alphabet, emits the
    /// whole chunk when it is a known vocab entry, otherwise applies ranked BPE merges.
    /// </summary>
    void AppendChunkIds(List<int> ids, string chunk)
    {
        var mapped = MapBytesToChars(chunk);
        if (vocab.TryGetValue(mapped, out var directId))
        {
            ids.Add(directId);
            return;
        }

        foreach (var piece in Bpe(mapped))
            ids.Add(vocab.TryGetValue(piece, out var id) ? id : unkTokenId);
    }

    /// <summary>Splits raw text on a declared regex with HuggingFace "Isolated" semantics:
    /// the regex matches (and every gap between consecutive matches) each becomes a chunk.</summary>
    static IEnumerable<string> PretokenizeSplit(string text, Regex regex)
    {
        int last = 0;
        foreach (Match m in regex.Matches(text))
        {
            if (m.Index > last)
                yield return text[last..m.Index];
            if (m.Length > 0)
                yield return m.Value;
            last = m.Index + m.Length;
        }
        if (last < text.Length)
            yield return text[last..];
    }

    /// <summary>Decodes token ids back to text.</summary>
    public string Decode(IReadOnlyList<int> ids)
    {
        ArgumentNullException.ThrowIfNull(ids);
        var sb = new StringBuilder();
        foreach (var id in ids)
        {
            if (!idToToken.TryGetValue(id, out var token))
            {
                sb.Append(' ');
                continue;
            }

            if (addedTokenIds.Contains(id))
            {
                sb.Append(token);
                continue;
            }

            foreach (var c in token)
                sb.Append(charToByte.TryGetValue(c.ToString(), out var b) ? (char)b : c);
        }
        return sb.ToString();
    }

    /// <summary>Merges the added tokens declared in a tokenizer.json into the token↔id maps so
    /// special tokens resolve as single atomic tokens. Accepts both the Qwen <c>added_tokens</c>
    /// array form and the HF <c>added_tokens_decoder</c> dict form.</summary>
    void MergeAddedTokens(string json)
    {
        using var doc = JsonDocument.Parse(json);
        var root = doc.RootElement;

        if (root.TryGetProperty("added_tokens", out var addedTokensEl)
            && addedTokensEl.ValueKind == JsonValueKind.Array)
        {
            foreach (var item in addedTokensEl.EnumerateArray())
            {
                if (!item.TryGetProperty("id", out var idEl) || !item.TryGetProperty("content", out var contentEl))
                    continue;
                int id = idEl.GetInt32();
                string content = contentEl.GetString()!;
                AddAddedToken(content, id);
            }
            return;
        }

        if (root.TryGetProperty("added_tokens_decoder", out var decoderEl)
            && decoderEl.ValueKind == JsonValueKind.Object)
        {
            foreach (var prop in decoderEl.EnumerateObject())
            {
                if (!int.TryParse(prop.Name, out int id) || !prop.Value.TryGetProperty("content", out var contentEl))
                    continue;
                AddAddedToken(contentEl.GetString()!, id);
            }
        }
    }

    /// <summary>
    /// Extracts the <c>Split</c> pretokenizer regex from a tokenizer.json (Qwen-style
    /// <c>Sequence</c> of Split + ByteLevel), or null when none is declared (e.g. SmolLM's
    /// Digits + ByteLevel-UseRegex pipeline, which the legacy GPT-2 path already matches).
    /// </summary>
    static Regex? LoadSplitRegex(string json)
    {
        using var doc = JsonDocument.Parse(json);
        if (!doc.RootElement.TryGetProperty("pre_tokenizer", out var pre)
            || pre.ValueKind != JsonValueKind.Object)
            return null;

        string? pattern = null;
        if (pre.TryGetProperty("type", out var type) && type.GetString() == "Split")
            pattern = TryReadRegexPattern(pre);

        if (pattern == null && pre.TryGetProperty("pretokenizers", out var list)
            && list.ValueKind == JsonValueKind.Array)
        {
            foreach (var item in list.EnumerateArray())
            {
                if (item.TryGetProperty("type", out var itemType) && itemType.GetString() == "Split")
                {
                    pattern = TryReadRegexPattern(item);
                    if (pattern != null)
                        break;
                }
            }
        }

        return pattern == null
            ? null
            : new Regex(pattern, RegexOptions.Compiled | RegexOptions.CultureInvariant);
    }

    /// <summary>
    /// Reads the <c>normalizer</c> block from a tokenizer.json and returns whether NFC
    /// normalization should be applied. Throws <see cref="InvalidOperationException"/> when
    /// the file declares a transform this tokenizer does not support, naming that transform.
    /// </summary>
    static bool ReadNormalizer(string json)
    {
        using var doc = JsonDocument.Parse(json);
        if (!doc.RootElement.TryGetProperty("normalizer", out var norm) || norm.ValueKind == JsonValueKind.Null)
            return false;
        return ReadNormalizerElement(norm);
    }

    static bool ReadNormalizerElement(JsonElement element)
    {
        if (element.ValueKind == JsonValueKind.Null)
            return false;

        if (element.ValueKind == JsonValueKind.Array)
        {
            bool any = false;
            foreach (var item in element.EnumerateArray())
                any |= ReadNormalizerElement(item);
            return any;
        }

        if (element.ValueKind == JsonValueKind.String)
        {
            string? type = element.GetString();
            return type switch
            {
                "NFC" => true,
                null or "" or "None" or "Identity" => false,
                _ => throw new InvalidOperationException(
                    $"Unsupported normalizer transform '{type}'."),
            };
        }

        if (element.ValueKind != JsonValueKind.Object)
            throw new InvalidOperationException(
                $"Unsupported normalizer block '{element.ValueKind}'.");

        string? t = element.TryGetProperty("type", out var typeEl) ? typeEl.GetString() : null;
        return t switch
        {
            null or "" or "None" or "Identity" => false,
            "NFC" => true,
            "Sequence" => element.TryGetProperty("normalizers", out var list) && list.ValueKind == JsonValueKind.Array
                ? ReadNormalizerElement(list)
                : false,
            _ => throw new InvalidOperationException(
                $"Unsupported normalizer transform '{t}'."),
        };
    }

    static string? TryReadRegexPattern(JsonElement split)
        => split.TryGetProperty("pattern", out var pat) && pat.TryGetProperty("Regex", out var regex)
            ? regex.GetString()
            : null;

    void AddAddedToken(string content, int id)
    {
        addedTokens[content] = id;
        idToToken[id] = content;
        addedTokenIds.Add(id);
    }

    /// <summary>Finds the longest added token starting at <paramref name="pos"/>, so overlapping
    /// prefixes (e.g. <c>&lt;|im_|&gt;</c> vs <c>&lt;|im_start|&gt;</c>) resolve to the full token.</summary>
    bool TryMatchAddedToken(string text, int pos, out string token, out int id)
    {
        token = "";
        id = -1;
        int bestLength = -1;
        foreach (var (content, contentId) in addedTokens)
        {
            if (content.Length <= bestLength)
                continue;
            if (pos + content.Length <= text.Length
                && string.CompareOrdinal(text, pos, content, 0, content.Length) == 0)
            {
                bestLength = content.Length;
                token = content;
                id = contentId;
            }
        }
        return id >= 0;
    }

    static Dictionary<string, int> JsonVocab(string json)
    {
        using var doc = JsonDocument.Parse(json);
        return JsonVocab(doc.RootElement);
    }

    static Dictionary<string, int> JsonVocab(JsonElement vocabElement)
    {
        var dict = new Dictionary<string, int>(vocabElement.EnumerateObject().Count());
        foreach (var prop in vocabElement.EnumerateObject())
            dict[prop.Name] = prop.Value.GetInt32();
        return dict;
    }

    static (Dictionary<char, string>, Dictionary<string, char>) BuildByteMap()
    {
        var bs = new List<int>();   // byte values that keep their own codepoint
        for (int i = '!'; i <= '~'; i++) bs.Add(i);
        for (int i = 0xA1; i <= 0xAC; i++) bs.Add(i);
        for (int i = 0xAE; i <= 0xFF; i++) bs.Add(i);

        var bsSet = new HashSet<int>(bs);
        var cs = new List<int>(bs);
        int n = 0;
        for (int b = 0; b < 256; b++)
        {
            if (!bsSet.Contains(b))
            {
                bs.Add(b);
                cs.Add(256 + n);
                n++;
            }
        }

        var byteToChar = new Dictionary<char, string>();
        var charToByte = new Dictionary<string, char>();
        for (int i = 0; i < bs.Count; i++)
        {
            byteToChar[(char)bs[i]] = ((char)cs[i]).ToString();
            charToByte[((char)cs[i]).ToString()] = (char)bs[i];
        }
        return (byteToChar, charToByte);
    }

    /// <summary>
    /// Applies the ranked BPE merge to a single pretoken (canonical GPT-2 algorithm).
    /// </summary>
    IReadOnlyList<string> Bpe(string token)
    {
        if (token.Length == 0)
            return [];

        var word = new List<string>();
        foreach (var c in token)
            word.Add(c.ToString());

        while (word.Count > 1)
        {
            var (bestRank, bestPair) = LowestRankPair(word);
            if (bestPair == null)
                break;

            var (first, second) = bestPair.Value;
            var merged = new List<string>(word.Count);
            int i = 0;
            while (i < word.Count)
            {
                // Find next occurrence of 'first' at or after i.
                int j = IndexOf(word, first, i);
                if (j < 0)
                {
                    for (int k = i; k < word.Count; k++)
                        merged.Add(word[k]);
                    break;
                }

                for (int k = i; k < j; k++)
                    merged.Add(word[k]);

                if (j < word.Count - 1 && word[j + 1] == second)
                {
                    merged.Add(first + second);
                    i = j + 2;
                }
                else
                {
                    merged.Add(word[j]);
                    i = j + 1;
                }
            }
            word = merged;

            if (word.Count == 1)
                break;
        }

        return word;
    }

    (int Rank, (string, string)? Pair) LowestRankPair(IReadOnlyList<string> word)
    {
        int bestRank = int.MaxValue;
        (string, string)? best = null;
        for (int i = 0; i < word.Count - 1; i++)
        {
            var pair = (word[i], word[i + 1]);
            if (mergeRanks.TryGetValue(pair, out var rank) && rank < bestRank)
            {
                bestRank = rank;
                best = pair;
            }
        }
        return (bestRank, best);
    }

    static int IndexOf(IReadOnlyList<string> list, string value, int start)
    {
        for (int i = start; i < list.Count; i++)
            if (list[i] == value)
                return i;
        return -1;
    }

    string MapBytesToChars(string text)
    {
        var bytes = Encoding.UTF8.GetBytes(text);
        var sb = new StringBuilder(bytes.Length);
        foreach (var b in bytes)
            sb.Append(byteToChar.TryGetValue((char)b, out var mapped) ? mapped : ((char)b).ToString());
        return sb.ToString();
    }
}
