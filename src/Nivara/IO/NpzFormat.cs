using System.Text.Json;
using System.Text.Json.Serialization;

namespace Nivara.IO;

internal static class NpzFormat
{
    internal const string ManifestEntryName = "__schema__.json";
    internal const string FormatName = "nivara-npz";
    internal const int CurrentVersion = 1;
    internal const string NullMaskSemantic = "nivara_true_means_null";
    internal const string NullMaskSuffix = ".__nullmask__";

    internal static readonly JsonSerializerOptions ManifestJsonOptions = new()
    {
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull,
        WriteIndented = false
    };

    internal static readonly Dictionary<Type, NpzTypeInfo> TypeByClr = new()
    {
        [typeof(bool)] = new("bool", typeof(bool), "|b1", 1),
        [typeof(sbyte)] = new("int8", typeof(sbyte), "|i1", 1),
        [typeof(byte)] = new("uint8", typeof(byte), "|u1", 1),
        [typeof(short)] = new("int16", typeof(short), "<i2", 2),
        [typeof(ushort)] = new("uint16", typeof(ushort), "<u2", 2),
        [typeof(int)] = new("int32", typeof(int), "<i4", 4),
        [typeof(uint)] = new("uint32", typeof(uint), "<u4", 4),
        [typeof(long)] = new("int64", typeof(long), "<i8", 8),
        [typeof(ulong)] = new("uint64", typeof(ulong), "<u8", 8),
        [typeof(Half)] = new("float16", typeof(Half), "<f2", 2),
        [typeof(float)] = new("float32", typeof(float), "<f4", 4),
        [typeof(double)] = new("float64", typeof(double), "<f8", 8),
    };

    internal static readonly Dictionary<string, NpzTypeInfo> TypeByCode = TypeByClr.Values.ToDictionary(v => v.TypeCode, StringComparer.Ordinal);
    internal static readonly Dictionary<string, NpzTypeInfo> TypeByDescr = TypeByClr.Values.ToDictionary(v => v.Descr, StringComparer.Ordinal);

    internal static NpzTypeInfo GetTypeInfo(Type clrType)
    {
        var t = Nullable.GetUnderlyingType(clrType) ?? clrType;
        if (TypeByClr.TryGetValue(t, out var info))
            return info;

        throw new UnsupportedTypeException(t, $"Supported .npz scalar types are: {string.Join(", ", TypeByClr.Keys.Select(k => k.Name))}. Strings and non-numeric/complex types are unsupported.");
    }

    internal static NpzTypeInfo GetTypeInfoByCode(string typeCode, string? source = null, string? columnName = null)
    {
        if (TypeByCode.TryGetValue(typeCode, out var info))
            return info;

        var where = columnName is null ? string.Empty : $" for column '{columnName}'";
        throw NpyFormat.Corrupt(source, $"Unsupported or unknown typeCode '{typeCode}'{where}.");
    }

    internal static NpzTypeInfo GetTypeInfoByDescr(string descr, string? source = null, string? context = null)
    {
        // Accept native-equal forms for single-byte types? We emit canonical; on read be strict about endianness.
        if (descr.Length > 0 && descr[0] == '>')
            throw NpyFormat.Corrupt(source, $"{context ?? "NPY"} uses big-endian dtype '{descr}', which is unsupported. Only little-endian/native '|' dtypes are supported.");

        if (TypeByDescr.TryGetValue(descr, out var info))
            return info;

        throw NpyFormat.Corrupt(source, $"{context ?? "NPY"} uses unsupported dtype '{descr}'. Supported numeric dtypes: {string.Join(", ", TypeByDescr.Keys)}.");
    }

    internal static void ValidateManifest(NpzManifest manifest, string? source)
    {
        if (!string.Equals(manifest.Format, FormatName, StringComparison.Ordinal))
            throw NpyFormat.Corrupt(source, $"Unsupported NPZ manifest format '{manifest.Format}'. Expected '{FormatName}'.");

        if (manifest.Version != CurrentVersion)
            throw NpyFormat.Corrupt(source, $"Unsupported {FormatName} manifest version {manifest.Version}. Supported version is {CurrentVersion}.");

        if (manifest.Columns is null)
            throw NpyFormat.Corrupt(source, "NPZ manifest is missing required field 'columns'.");

        if (manifest.NullMaskSemantic is not null && !string.Equals(manifest.NullMaskSemantic, NullMaskSemantic, StringComparison.Ordinal))
            throw NpyFormat.Corrupt(source, $"Unsupported null mask semantic '{manifest.NullMaskSemantic}'. Expected '{NullMaskSemantic}' or absent.");

        var seen = new HashSet<string>(StringComparer.Ordinal);
        for (int i = 0; i < manifest.Columns.Count; i++)
        {
            var col = manifest.Columns[i] ?? throw NpyFormat.Corrupt(source, $"NPZ manifest column definition at index {i} is null.");
            if (string.IsNullOrWhiteSpace(col.Name))
                throw NpyFormat.Corrupt(source, $"NPZ manifest column definition at index {i} has a missing or empty name.");
            if (!seen.Add(col.Name))
                throw NpyFormat.Corrupt(source, $"NPZ manifest contains duplicate column name '{col.Name}'.");
            if (string.IsNullOrWhiteSpace(col.TypeCode))
                throw NpyFormat.Corrupt(source, $"NPZ manifest column '{col.Name}' is missing typeCode.");
            _ = GetTypeInfoByCode(col.TypeCode!, source, col.Name);
            if (string.IsNullOrWhiteSpace(col.NpyEntry))
                throw NpyFormat.Corrupt(source, $"NPZ manifest column '{col.Name}' is missing npyEntry.");
        }
    }

    internal static string ColumnEntryName(string columnName) => $"{columnName}.npy";
    internal static string NullMaskEntryName(string columnName) => $"{columnName}{NullMaskSuffix}.npy";
}

internal sealed class NpzManifest
{
    [JsonPropertyName("format")]
    public string? Format { get; set; }

    [JsonPropertyName("version")]
    public int Version { get; set; }

    [JsonPropertyName("nullMaskSemantic")]
    public string? NullMaskSemantic { get; set; }

    [JsonPropertyName("columns")]
    public List<NpzColumnDef>? Columns { get; set; }
}

internal sealed class NpzColumnDef
{
    [JsonPropertyName("name")]
    public string? Name { get; set; }

    [JsonPropertyName("typeCode")]
    public string? TypeCode { get; set; }

    [JsonPropertyName("nullable")]
    public bool Nullable { get; set; }

    [JsonPropertyName("npyEntry")]
    public string? NpyEntry { get; set; }

    [JsonPropertyName("nullMaskEntry")]
    public string? NullMaskEntry { get; set; }
}

internal readonly record struct NpzTypeInfo(string TypeCode, Type ClrType, string Descr, int Size);
