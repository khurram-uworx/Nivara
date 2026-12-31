namespace Nivara.AI;

internal static class GgufSentencePieceModelBuilder
{
    // Builds a SentencePiece ModelProto from GGUF llama tokenizer metadata.
    // Witness-driven: validated against Mistral-7B-Instruct-v0.1 GGUF (model=llama, scores, no merges).
    public static byte[] BuildModelProto(
        IReadOnlyList<string> tokens,
        IReadOnlyList<float> scores,
        IReadOnlyList<int> tokenTypes,
        int bosId,
        int eosId,
        int unkId,
        int padId)
    {
        using var ms = new MemoryStream(tokens.Count * 24);
        using var w = new BinaryWriter(ms);

        for (int i = 0; i < tokens.Count; i++)
        {
            // SentencePiece piece message: piece(1)=string, score(2)=float, type(3)=varint
            var piece = System.Text.Encoding.UTF8.GetBytes(tokens[i]);
            int pieceMsgLen = LenFieldSize(1, piece.Length) + Fixed32FieldSize(2) + VarintFieldSize(3, (uint)tokenTypes[i]);
            WriteTag(w, 1, 2); // pieces = field 1, wire 2
            WriteVarint(w, (uint)pieceMsgLen);
            WriteBytesField(w, 1, piece);
            WriteFixed32Field(w, 2, scores[i]);
            WriteVarintField(w, 3, (uint)tokenTypes[i]);
        }

        // trainer_spec (field 2)
        byte[] trainer = BuildTrainerSpec(tokens.Count, bosId, eosId, unkId, padId);
        WriteBytesField(w, 2, trainer);

        // normalizer_spec (field 3)
        byte[] normalizer = BuildNormalizerSpec();
        WriteBytesField(w, 3, normalizer);

        w.Flush();
        return ms.ToArray();
    }

    static byte[] BuildTrainerSpec(int vocabSize, int bosId, int eosId, int unkId, int padId)
    {
        using var ms = new MemoryStream();
        using var w = new BinaryWriter(ms);
        // model_type = BPE (2) - matches Mistral SentencePiece model (witness)
        WriteVarintField(w, 3, 2);
        // vocab_size
        WriteVarintField(w, 4, (uint)vocabSize);
        // input_format
        WriteBytesField(w, 7, "text"u8.ToArray());
        // max_sentence_length
        WriteVarintField(w, 18, 4192);
        // max_sentencepiece_length
        WriteVarintField(w, 20, 16);
        // split_by_unicode_script
        WriteVarintField(w, 21, 1);
        // split_by_whitespace
        WriteVarintField(w, 22, 1);
        // split_by_number
        WriteVarintField(w, 23, 1);
        // treat_whitespace_as_suffix
        WriteVarintField(w, 24, 0);
        // hard_vocab_limit
        WriteVarintField(w, 25, 1);
        // add_dummy_prefix
        WriteVarintField(w, 26, 1);
        // remove_extra_whitespaces / split_digits / other flags seen in real model
        WriteVarintField(w, 32, 1);
        WriteVarintField(w, 33, 1);
        WriteVarintField(w, 34, 0);
        // byte_fallback
        WriteVarintField(w, 35, 1);
        // unk/bos/eos/pad ids
        WriteVarintFieldSigned(w, 40, unkId);
        WriteVarintFieldSigned(w, 41, bosId);
        WriteVarintFieldSigned(w, 42, eosId);
        WriteVarintFieldSigned(w, 43, padId);
        // pieces
        WriteBytesField(w, 45, System.Text.Encoding.UTF8.GetBytes("<unk>"));
        WriteBytesField(w, 46, System.Text.Encoding.UTF8.GetBytes("<s>"));
        WriteBytesField(w, 47, System.Text.Encoding.UTF8.GetBytes("</s>"));
        WriteBytesField(w, 48, System.Text.Encoding.UTF8.GetBytes("<pad>"));
        WriteBytesField(w, 44, System.Text.Encoding.UTF8.GetBytes(" \u2047 ")); // unk_surface
        w.Flush();
        return ms.ToArray();
    }

    static byte[] BuildNormalizerSpec()
    {
        using var ms = new MemoryStream();
        using var w = new BinaryWriter(ms);
        // name
        WriteBytesField(w, 1, "identity"u8.ToArray());
        // precompiled_charsmap (empty)
        WriteBytesField(w, 2, []);
        // add_dummy_prefix
        WriteVarintField(w, 3, 1);
        // remove_extra_whitespaces
        WriteVarintField(w, 4, 0);
        // escape_whitespaces (field 5 default true in proto, but keep minimal)
        WriteBytesField(w, 6, []);
        w.Flush();
        return ms.ToArray();
    }

    static void WriteBytesField(BinaryWriter w, int field, ReadOnlySpan<byte> data)
    {
        WriteTag(w, field, 2);
        WriteVarint(w, (uint)data.Length);
        w.Write(data);
    }

    static void WriteFixed32Field(BinaryWriter w, int field, float value)
    {
        WriteTag(w, field, 5);
        w.Write(value);
    }

    static void WriteVarintField(BinaryWriter w, int field, uint value)
    {
        WriteTag(w, field, 0);
        WriteVarint(w, value);
    }

    static void WriteVarintFieldSigned(BinaryWriter w, int field, int value)
    {
        WriteTag(w, field, 0);
        WriteVarint64(w, (ulong)(long)value);
    }

    static void WriteTag(BinaryWriter w, int field, int wireType)
        => WriteVarint(w, (uint)((field << 3) | wireType));

    static void WriteVarint(BinaryWriter w, uint value)
    {
        while (value > 0x7F)
        {
            w.Write((byte)((value & 0x7F) | 0x80));
            value >>= 7;
        }
        w.Write((byte)value);
    }

    static void WriteVarint64(BinaryWriter w, ulong value)
    {
        while (value > 0x7F)
        {
            w.Write((byte)((value & 0x7F) | 0x80));
            value >>= 7;
        }
        w.Write((byte)value);
    }

    static int LenFieldSize(int field, int len)
        => VarintSize((uint)((field << 3) | 2)) + VarintSize((uint)len) + len;

    static int Fixed32FieldSize(int field)
        => VarintSize((uint)((field << 3) | 5)) + 4;

    static int VarintFieldSize(int field, uint value)
        => VarintSize((uint)((field << 3) | 0)) + VarintSize(value);

    static int VarintSize(uint value)
    {
        int size = 1;
        while (value > 0x7F) { size++; value >>= 7; }
        return size;
    }
}
