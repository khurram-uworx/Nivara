using System.Globalization;

namespace Nivara.Samples;

/// <summary>
/// Minimal argument parsing/validation helper for samples. Keeps CLI behavior consistent
/// (required options fail loudly with clear messages; no silent fallbacks).
/// </summary>
public static class SampleArgs
{
    public static string? Get(string[] args, string name)
    {
        ArgumentNullException.ThrowIfNull(args);
        ArgumentException.ThrowIfNullOrWhiteSpace(name);
        for (int i = args.Length - 2; i >= 0; i--)
            if (args[i].Equals(name, StringComparison.OrdinalIgnoreCase))
                return args[i + 1];
        return null;
    }

    public static bool HasFlag(string[] args, string name)
    {
        ArgumentNullException.ThrowIfNull(args);
        return args.Any(a => a.Equals(name, StringComparison.OrdinalIgnoreCase));
    }

    public static string Require(string[] args, string name, string message)
    {
        var value = Get(args, name);
        if (string.IsNullOrWhiteSpace(value))
            throw new ArgumentException(message);
        return value;
    }

    public static string RequireChoice(string[] args, string name, params string[] allowed)
    {
        string value = Require(args, name,
            $"Missing required {name}. Choose one: {string.Join(" | ", allowed.Select(a => name + " " + a))}.");
        if (!allowed.Any(a => a.Equals(value, StringComparison.OrdinalIgnoreCase)))
            throw new ArgumentException($"Unknown {name} value '{value}'. Allowed: {string.Join(", ", allowed)}.");
        return value;
    }

    public static int GetInt(string[] args, string name, int defaultValue)
    {
        string? value = Get(args, name);
        if (value is null)
            return defaultValue;
        if (!int.TryParse(value, NumberStyles.Integer, CultureInfo.InvariantCulture, out int parsed))
            throw new ArgumentException($"Invalid value '{value}' for {name}. Expected an integer.");
        return parsed;
    }

    public static long GetLong(string[] args, string name, long defaultValue)
    {
        string? value = Get(args, name);
        if (value is null)
            return defaultValue;
        if (!long.TryParse(value, NumberStyles.Integer, CultureInfo.InvariantCulture, out long parsed))
            throw new ArgumentException($"Invalid value '{value}' for {name}. Expected an integer.");
        return parsed;
    }

    public static float GetFloat(string[] args, string name, float defaultValue)
    {
        string? value = Get(args, name);
        if (value is null)
            return defaultValue;
        if (!float.TryParse(value, NumberStyles.Float, CultureInfo.InvariantCulture, out float parsed))
            throw new ArgumentException($"Invalid value '{value}' for {name}. Expected a number.");
        return parsed;
    }

    public static double GetDouble(string[] args, string name, double defaultValue)
    {
        string? value = Get(args, name);
        if (value is null)
            return defaultValue;
        if (!double.TryParse(value, NumberStyles.Float, CultureInfo.InvariantCulture, out double parsed))
            throw new ArgumentException($"Invalid value '{value}' for {name}. Expected a number.");
        return parsed;
    }
}
