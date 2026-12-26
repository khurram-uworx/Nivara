using System.Diagnostics;
using System.Globalization;
using System.Runtime.InteropServices;

namespace Nivara.PerformanceTests;

/// <summary>
/// <c>--string-layout</c>: issue 2081. Measures whether a variable-binary string layout is
/// worth landing. 1,000,000 ASCII rows, three cardinalities, sort and a groupby-style
/// hash aggregation. Ratio = median(<c>string[]</c> ms) / median(variable-binary ms).
/// Prints <c>bar: hit</c> or <c>bar: missed</c>. It does not authorize a storage change.
/// </summary>
/// <remarks>
/// The 2026-12-26 Release run used culture-sensitive <c>string.CompareTo</c> and hit the
/// 1.30 bar on groupby at all distinct only (1.785, 30/30). The other five cells missed.
/// The product decision, recorded in this project's README, is not to land. The sort cell
/// now uses ordinal comparison, matching production string order. Re-running this probe
/// does not authorize a storage change.
/// </remarks>
static class VariableBinaryStringProbe
{
    const int RowCount = 1_000_000;
    const int Rounds = 30;
    const int Warmups = 5;
    const int Seed = 2081;
    const double NoiseBand = 0.03;
    const double LandBar = 1.30;
    const int TableCapacity = 1 << 21;

    static readonly int[] Cardinalities = [100, 10_000, RowCount];

    static string[] strings = [];
    static byte[] bytes = [];
    static int[] offsets = [];
    static int[] hashes = [];
    static int[] indices = [];
    static int[] slots = [];
    static long sink;

    public static int Run()
    {
        Console.WriteLine("=== #2081 variable-binary string layout ===");
        Console.WriteLine($"Runtime: {Environment.Version}  Platform: {RuntimeInformation.OSArchitecture}  LittleEndian: {BitConverter.IsLittleEndian}");
        Console.WriteLine($"Culture: {CultureInfo.CurrentCulture.Name}");
        Console.WriteLine($"Rows: {RowCount:N0}  seed: {Seed}  lengths: 16-32 ASCII  cardinalities: 100, 10000, all distinct");
        Console.WriteLine("Sort: string.CompareOrdinal vs ReadOnlySpan<char>.CompareTo(Ordinal). Argsort of indices.");
        Console.WriteLine("Groupby: hashes filled before timing (string.GetHashCode). Timed work is equality:");
        Console.WriteLine("  string.Equals vs SequenceEqual on the char span.");
        Console.WriteLine($"Interleaved: {Rounds} rounds, {Warmups} warmups, first side alternates. Noise band +/-{NoiseBand:P0}.");
        Console.WriteLine($"Ratio = median(string[]) / median(variable-binary). > 1 means the byte layout is faster. Bar = {LandBar:F2}.");
        Console.WriteLine("A hit is not a landing order. The product decision is in this project's README.");
        if (IsDebugBuild())
        {
            Console.WriteLine();
            Console.WriteLine("  *** DEBUG BUILD - numbers are NOT evidence. Run with -c Release.");
            return 2;
        }

        int contract = CheckContract();
        if (contract != 0)
            return contract;

        indices = new int[RowCount];
        slots = new int[TableCapacity];
        var results = new List<CellResult>();

        foreach (int cardinality in Cardinalities)
        {
            string label = cardinality == RowCount ? "all-distinct" : cardinality.ToString();
            Console.WriteLine();
            Console.WriteLine($"########## cardinality {label} ({cardinality:N0} distinct) ##########");
            Build(cardinality);
            int layout = CheckLayout();
            if (layout != 0)
                return layout;

            ClearTable();
            long stringGroups = Aggregate(new StringRowEqual());
            ClearTable();
            long binaryGroups = Aggregate(new BinaryRowEqual());
            if (stringGroups != binaryGroups)
            {
                Console.WriteLine($"  groupby contract fail: string[] groups {stringGroups} vs variable-binary {binaryGroups}");
                return 3;
            }

            Console.WriteLine($"  bytes {bytes.Length:N0}  offsets {offsets.Length:N0}  groups {stringGroups:N0}");
            results.Add(Measure("sort", label, TimeStringSort, TimeBinarySort));
            results.Add(Measure("groupby", label, TimeStringGroup, TimeBinaryGroup));
        }

        Console.WriteLine();
        Console.WriteLine("Legend: ratio = median(string[] ms) / median(variable-binary ms). > 1 means the byte layout is faster.");
        CellResult? best = null;
        bool land = false;
        foreach (CellResult cell in results)
        {
            if (best is null || cell.Ratio > best.Ratio)
                best = cell;
            if (cell.Ratio >= LandBar)
                land = true;
        }

        Console.WriteLine(land
            ? $"bar: hit  (best {best!.Operation} @ {best.Cardinality} ratio {best.Ratio:F3})  not a landing order"
            : $"bar: missed  (best {best!.Operation} @ {best.Cardinality} ratio {best.Ratio:F3})");
        Console.WriteLine($"sink {sink}");
        return 0;
    }

    static int CheckContract()
    {
        (string Left, string Right)[] pairs =
        [
            ("apple", "banana"),
            ("Apple", "apple"),
            ("i", "I"),
            ("e", "\u00e9"),
            ("", "a"),
            ("abc", "abc"),
            ("abc", "abcd"),
            ("resume", "r\u00e9sum\u00e9"),
        ];

        foreach ((string left, string right) in pairs)
        {
            int ordinalSign = Math.Sign(string.CompareOrdinal(left, right));
            int spanSign = Math.Sign(left.AsSpan().CompareTo(right.AsSpan(), StringComparison.Ordinal));
            if (ordinalSign != spanSign)
            {
                Console.WriteLine($"contract fail: CompareOrdinal sign {ordinalSign} vs span Ordinal {spanSign} for '{left}' / '{right}'");
                return 3;
            }

            if (left.Equals(right) != left.AsSpan().SequenceEqual(right.AsSpan()))
            {
                Console.WriteLine($"contract fail: Equals vs SequenceEqual for '{left}' / '{right}'");
                return 3;
            }
        }

        var sample = new string[8];
        for (int i = 0; i < sample.Length; i++)
            sample[i] = MakeString(i * 17, 16 + (i % 17));
        var order = new int[sample.Length];
        for (int i = 0; i < order.Length; i++)
            order[i] = i;
        order.AsSpan().Sort((a, b) => string.CompareOrdinal(sample[a], sample[b]));
        for (int i = 1; i < order.Length; i++)
        {
            string previous = sample[order[i - 1]];
            string current = sample[order[i]];
            int ordinalCmp = string.CompareOrdinal(previous, current);
            int spanCmp = previous.AsSpan().CompareTo(current.AsSpan(), StringComparison.Ordinal);
            if (ordinalCmp > 0 || Math.Sign(ordinalCmp) != Math.Sign(spanCmp))
            {
                Console.WriteLine("contract fail: sample argsort sign disagreed with span Ordinal");
                return 3;
            }
        }

        int culture = Math.Sign("i".CompareTo("I"));
        int ordinal = Math.Sign(string.CompareOrdinal("i", "I"));
        Console.WriteLine($"contract: span Ordinal matches CompareOrdinal; SequenceEqual matches string.Equals; i vs I culture sign {culture}, ordinal sign {ordinal}");
        return 0;
    }

    static void Build(int cardinality)
    {
        var rng = new Random(Seed);
        var pool = new string[cardinality];
        for (int i = 0; i < cardinality; i++)
            pool[i] = MakeString(i, 16 + rng.Next(17));

        strings = new string[RowCount];
        if (cardinality == RowCount)
        {
            for (int i = 0; i < RowCount; i++)
                strings[i] = pool[i];
        }
        else
        {
            for (int i = 0; i < RowCount; i++)
                strings[i] = pool[rng.Next(cardinality)];
        }

        int chars = 0;
        for (int i = 0; i < RowCount; i++)
            chars += strings[i].Length;

        bytes = new byte[chars * sizeof(char)];
        offsets = new int[RowCount + 1];
        int pos = 0;
        for (int i = 0; i < RowCount; i++)
        {
            offsets[i] = pos;
            ReadOnlySpan<char> text = strings[i];
            MemoryMarshal.AsBytes(text).CopyTo(bytes.AsSpan(pos));
            pos += text.Length * sizeof(char);
        }

        offsets[RowCount] = pos;
        hashes = new int[RowCount];
        for (int i = 0; i < RowCount; i++)
            hashes[i] = strings[i].GetHashCode();
    }

    static int CheckLayout()
    {
        int[] samples = [0, 1, RowCount / 2, RowCount - 1];
        foreach (int index in samples)
        {
            if (!Row(index).SequenceEqual(strings[index]))
            {
                Console.WriteLine($"layout fail: row {index} did not round-trip");
                return 3;
            }
        }

        return 0;
    }

    static string MakeString(int id, int length)
    {
        var chars = new char[length];
        string hex = id.ToString("x8");
        for (int i = 0; i < 8; i++)
            chars[i] = hex[i];
        for (int i = 8; i < length; i++)
            chars[i] = (char)('a' + ((id + i) % 26));
        return new string(chars);
    }

    static ReadOnlySpan<char> Row(int index)
    {
        int start = offsets[index];
        int byteLength = offsets[index + 1] - start;
        return MemoryMarshal.Cast<byte, char>(bytes.AsSpan(start, byteLength));
    }

    static CellResult Measure(string operation, string cardinality, Action stringSide, Action binarySide)
    {
        for (int warmup = 0; warmup < Warmups; warmup++)
        {
            Prepare(operation);
            stringSide();
            Prepare(operation);
            binarySide();
        }

        var stringTicks = new long[Rounds];
        var binaryTicks = new long[Rounds];
        for (int round = 0; round < Rounds; round++)
        {
            if ((round & 1) == 0)
            {
                Prepare(operation);
                stringTicks[round] = Time(stringSide);
                Prepare(operation);
                binaryTicks[round] = Time(binarySide);
            }
            else
            {
                Prepare(operation);
                binaryTicks[round] = Time(binarySide);
                Prepare(operation);
                stringTicks[round] = Time(stringSide);
            }
        }

        double[] stringMs = ToMs(stringTicks);
        double[] binaryMs = ToMs(binaryTicks);
        double medianString = Median(stringMs);
        double medianBinary = Median(binaryMs);
        double ratio = medianBinary == 0 ? 0 : medianString / medianBinary;
        int binaryWins = 0;
        for (int i = 0; i < Rounds; i++)
        {
            if (binaryTicks[i] < stringTicks[i])
                binaryWins++;
        }

        string noise = ratio >= 1 - NoiseBand && ratio <= 1 + NoiseBand ? "  inside noise" : "";
        Console.WriteLine($"  {operation,-8} {cardinality,-13}  string {medianString,8:F3} ms  vb {medianBinary,8:F3} ms  ratio {ratio,6:F3}  wins {binaryWins,2}/{Rounds}  (min/max vb {binaryMs.Min():F3}/{binaryMs.Max():F3}){noise}");
        return new CellResult(operation, cardinality, medianString, medianBinary, ratio, binaryWins);
    }

    static void Prepare(string operation)
    {
        if (operation == "sort")
        {
            for (int i = 0; i < RowCount; i++)
                indices[i] = i;
            return;
        }

        ClearTable();
    }

    static void TimeStringSort()
    {
        indices.AsSpan().Sort(new StringIndexComparer());
        sink += indices[0] + indices[RowCount / 2] + indices[RowCount - 1];
    }

    static void TimeBinarySort()
    {
        indices.AsSpan().Sort(new BinaryIndexComparer());
        sink += indices[0] + indices[RowCount / 2] + indices[RowCount - 1];
    }

    static void TimeStringGroup() => sink += Aggregate(new StringRowEqual());

    static void TimeBinaryGroup() => sink += Aggregate(new BinaryRowEqual());

    static long Aggregate<TEqual>(TEqual equal) where TEqual : IRowEqual
    {
        int mask = TableCapacity - 1;
        long groups = 0;
        for (int row = 0; row < RowCount; row++)
        {
            int slot = hashes[row] & mask;
            int probes = 0;
            while (true)
            {
                if (probes++ == TableCapacity)
                    throw new InvalidOperationException("groupby table filled");

                int rep = slots[slot];
                if (rep < 0)
                {
                    slots[slot] = row;
                    groups++;
                    break;
                }

                if (equal.Equal(rep, row))
                    break;

                slot = (slot + 1) & mask;
            }
        }

        return groups;
    }

    static void ClearTable() => Array.Fill(slots, -1);

    static long Time(Action action)
    {
        long start = Stopwatch.GetTimestamp();
        action();
        return Stopwatch.GetTimestamp() - start;
    }

    static double[] ToMs(long[] ticks)
    {
        var ms = new double[ticks.Length];
        for (int i = 0; i < ticks.Length; i++)
            ms[i] = ticks[i] * 1000.0 / Stopwatch.Frequency;
        return ms;
    }

    static double Median(double[] values)
    {
        var sorted = (double[])values.Clone();
        Array.Sort(sorted);
        int middle = sorted.Length / 2;
        return (sorted.Length & 1) == 1
            ? sorted[middle]
            : (sorted[middle - 1] + sorted[middle]) / 2.0;
    }

    static bool IsDebugBuild()
    {
#if DEBUG
        return true;
#else
        return false;
#endif
    }

    interface IRowEqual
    {
        bool Equal(int left, int right);
    }

    readonly struct StringRowEqual : IRowEqual
    {
        public bool Equal(int left, int right) => strings[left].Equals(strings[right]);
    }

    readonly struct BinaryRowEqual : IRowEqual
    {
        public bool Equal(int left, int right) => Row(left).SequenceEqual(Row(right));
    }

    readonly struct StringIndexComparer : IComparer<int>
    {
        public int Compare(int x, int y) => string.CompareOrdinal(strings[x], strings[y]);
    }

    readonly struct BinaryIndexComparer : IComparer<int>
    {
        public int Compare(int x, int y) => Row(x).CompareTo(Row(y), StringComparison.Ordinal);
    }

    sealed class CellResult(string operation, string cardinality, double stringMs, double binaryMs, double ratio, int binaryWins)
    {
        public string Operation { get; } = operation;
        public string Cardinality { get; } = cardinality;
        public double StringMs { get; } = stringMs;
        public double BinaryMs { get; } = binaryMs;
        public double Ratio { get; } = ratio;
        public int BinaryWins { get; } = binaryWins;
    }
}
