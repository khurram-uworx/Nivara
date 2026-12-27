using System.Buffers;
using System.Text;
using System.Text.Json;

namespace Nivara.AI;

public sealed partial record OutcomeDecisionLog
{
    /// <summary>
    /// Writes this log as one compact JSON object.
    /// Property order is fixed. Option and metadata keys are sorted ordinal.
    /// Evidence-id list order is preserved. Null scalars are JSON null.
    /// This is a projection for external evaluation, not an estimator.
    /// </summary>
    public string ToJson()
    {
        RequireExportable();
        var buffer = new ArrayBufferWriter<byte>();
        using (var writer = new Utf8JsonWriter(buffer))
        {
            WriteJson(writer);
            writer.Flush();
        }

        return Encoding.UTF8.GetString(buffer.WrittenSpan);
    }

    /// <summary>
    /// Writes one compact JSON object per log, each terminated by a newline.
    /// An empty sequence returns an empty string. A null entry throws.
    /// </summary>
    /// <param name="logs">The logs to write, in order.</param>
    public static string ToJsonLines(IEnumerable<OutcomeDecisionLog> logs)
    {
        ArgumentNullException.ThrowIfNull(logs);
        var builder = new StringBuilder();
        foreach (var log in logs)
        {
            if (log is null)
                throw new ArgumentException("Log must not be null.", nameof(logs));
            builder.Append(log.ToJson());
            builder.Append('\n');
        }

        return builder.ToString();
    }

    /// <summary>
    /// Projects logs to one frame row each, in input order.
    /// <c>evidence_ids</c> is the same JSON object <see cref="ToJson"/> writes for evidence.
    /// <c>metadata</c> is that object, or null when <see cref="Metadata"/> was not supplied.
    /// An empty sequence is a zero-row frame with the same columns. This is not an estimator.
    /// </summary>
    /// <param name="logs">The logs to project, in order.</param>
    public static NivaraFrame ToFrame(IEnumerable<OutcomeDecisionLog> logs)
    {
        ArgumentNullException.ThrowIfNull(logs);
        var list = new List<OutcomeDecisionLog>();
        foreach (var log in logs)
        {
            if (log is null)
                throw new ArgumentException("Log must not be null.", nameof(logs));
            log.RequireExportable();
            list.Add(log);
        }

        int count = list.Count;
        var stateId = new string[count];
        var answer = new string[count];
        var action = new string?[count];
        var actionProbability = new double?[count];
        var exploratory = new bool[count];
        var goal = new string[count];
        var k = new int?[count];
        var minSupport = new int?[count];
        var distanceMetric = new string?[count];
        var readAfterWrite = new string?[count];
        var unsupportedValue = new double?[count];
        var evidenceIds = new string[count];
        var metadata = new string?[count];

        for (int i = 0; i < count; i++)
        {
            var log = list[i];
            stateId[i] = log.StateId;
            answer[i] = log.Answer;
            action[i] = log.Action;
            actionProbability[i] = log.ActionProbability;
            exploratory[i] = log.Exploratory;
            goal[i] = log.Goal;
            k[i] = log.K;
            minSupport[i] = log.MinSupport;
            distanceMetric[i] = log.DistanceMetric;
            readAfterWrite[i] = log.ReadAfterWrite;
            unsupportedValue[i] = log.UnsupportedValue;
            evidenceIds[i] = log.EvidenceJson();
            metadata[i] = log.Metadata is null ? null : log.MetadataJson();
        }

        return NivaraFrame.Create(
            ("state_id", NivaraColumn.Create(stateId)),
            ("answer", NivaraColumn.Create(answer)),
            ("action", NivaraColumn.Create(action)),
            ("action_probability", NivaraColumn.CreateFromNullable(actionProbability)),
            ("exploratory", NivaraColumn.Create(exploratory)),
            ("goal", NivaraColumn.Create(goal)),
            ("k", NivaraColumn.CreateFromNullable(k)),
            ("min_support", NivaraColumn.CreateFromNullable(minSupport)),
            ("distance_metric", NivaraColumn.Create(distanceMetric)),
            ("read_after_write", NivaraColumn.Create(readAfterWrite)),
            ("unsupported_value", NivaraColumn.CreateFromNullable(unsupportedValue)),
            ("evidence_ids", NivaraColumn.Create(evidenceIds)),
            ("metadata", NivaraColumn.Create(metadata)));
    }

    void RequireExportable()
    {
        if (EvidenceIdsByOption is null)
            throw new ArgumentNullException(nameof(EvidenceIdsByOption));
        if (ActionProbability is { } probability && !double.IsFinite(probability))
            throw new ArgumentException("ActionProbability must be finite.", nameof(ActionProbability));
        if (UnsupportedValue is { } prior && !double.IsFinite(prior))
            throw new ArgumentException("UnsupportedValue must be finite.", nameof(UnsupportedValue));
    }

    void WriteJson(Utf8JsonWriter writer)
    {
        writer.WriteStartObject();
        writer.WriteString("StateId", StateId);
        writer.WriteString("Answer", Answer);
        writer.WriteString("Action", Action);
        WriteNullableNumber(writer, "ActionProbability", ActionProbability);
        writer.WriteBoolean("Exploratory", Exploratory);
        writer.WriteString("Goal", Goal);
        WriteNullableNumber(writer, "K", K);
        WriteNullableNumber(writer, "MinSupport", MinSupport);
        writer.WriteString("DistanceMetric", DistanceMetric);
        writer.WriteString("ReadAfterWrite", ReadAfterWrite);
        WriteNullableNumber(writer, "UnsupportedValue", UnsupportedValue);
        writer.WritePropertyName("EvidenceIdsByOption");
        WriteEvidence(writer, EvidenceIdsByOption);
        writer.WritePropertyName("Metadata");
        if (Metadata is null)
            writer.WriteNullValue();
        else
            WriteMetadata(writer, Metadata);
        writer.WriteEndObject();
    }

    string EvidenceJson()
    {
        var buffer = new ArrayBufferWriter<byte>();
        using (var writer = new Utf8JsonWriter(buffer))
        {
            WriteEvidence(writer, EvidenceIdsByOption);
            writer.Flush();
        }

        return Encoding.UTF8.GetString(buffer.WrittenSpan);
    }

    string MetadataJson()
    {
        var buffer = new ArrayBufferWriter<byte>();
        using (var writer = new Utf8JsonWriter(buffer))
        {
            WriteMetadata(writer, Metadata!);
            writer.Flush();
        }

        return Encoding.UTF8.GetString(buffer.WrittenSpan);
    }

    static void WriteEvidence(Utf8JsonWriter writer, IReadOnlyDictionary<string, IReadOnlyList<string>> evidence)
    {
        writer.WriteStartObject();
        foreach (var key in OrderedKeys(evidence))
        {
            writer.WritePropertyName(key);
            var ids = evidence[key];
            if (ids is null)
            {
                writer.WriteNullValue();
                continue;
            }

            writer.WriteStartArray();
            foreach (var id in ids)
                writer.WriteStringValue(id);
            writer.WriteEndArray();
        }

        writer.WriteEndObject();
    }

    static void WriteMetadata(Utf8JsonWriter writer, IReadOnlyDictionary<string, string> metadata)
    {
        writer.WriteStartObject();
        foreach (var key in OrderedKeys(metadata))
            writer.WriteString(key, metadata[key]);
        writer.WriteEndObject();
    }

    static void WriteNullableNumber(Utf8JsonWriter writer, string name, double? value)
    {
        if (value is { } number)
            writer.WriteNumber(name, number);
        else
            writer.WriteNull(name);
    }

    static void WriteNullableNumber(Utf8JsonWriter writer, string name, int? value)
    {
        if (value is { } number)
            writer.WriteNumber(name, number);
        else
            writer.WriteNull(name);
    }

    static string[] OrderedKeys<T>(IReadOnlyDictionary<string, T> map)
    {
        var keys = new string[map.Count];
        int index = 0;
        foreach (var key in map.Keys)
            keys[index++] = key;
        Array.Sort(keys, StringComparer.Ordinal);
        return keys;
    }
}
