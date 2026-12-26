using Nivara.AI;
using System.Diagnostics;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Text;

namespace Nivara.PerformanceTests;

/// <summary>
/// <c>--vdm-head-profile</c>: Release timings for <see cref="VdmLinearChoiceHead.CalibrateTemperature"/>
/// and one <see cref="VdmLinearChoiceHead.Train(IReadOnlyList{LabeledExample}, int)"/> epoch at the sizes in issue #1909.
/// Synthetic embeddings only. Human-run; not part of the scenario gate.
/// </summary>
static class VdmHeadProfileProbe
{
    static readonly int[] ExampleCounts = [1_000, 10_000];
    static readonly int[] OptionCounts = [3, 20, 100];
    static readonly int[] Dimensions = [384, 768];
    const int Warmups = 1;
    const int Samples = 3;

    public static int Run()
    {
        var lines = new List<string>();
        void Write(string line)
        {
            Console.WriteLine(line);
            lines.Add(line);
        }

        Write("=== VDM linear choice head profile (human-run) ===");
        Write($"Runtime: {Environment.Version}  Platform: {RuntimeInformation.OSArchitecture}  Culture: {CultureInfo.CurrentCulture.Name}");
        if (IsDebugBuild())
            Write("WARNING: Debug build — numbers are not representative. Run with -c Release.");
        Write("Synthetic embeddings, Random(1). Calibration is apply:false. Train is one epoch on a fresh head per sample.");
        Write("Median of 3 after 1 warmup. The 9 x 300 cell is a single timed run, no warmup, for the issue note.");
        Write("");
        Write($"{"leg",-12} {"examples",10} {"options",8} {"dim",6} {"ms",12} {"bytes",14}");

        foreach (int examples in ExampleCounts)
        {
            foreach (int options in OptionCounts)
            {
                foreach (int dimensions in Dimensions)
                {
                    var labeled = BuildExamples(examples, options, dimensions, seed: 1);
                    var optionNames = OptionNames(options);

                    var calibration = Measure(() =>
                    {
                        using var head = new VdmLinearChoiceHead(dimensions, optionNames);
                        _ = head.CalibrateTemperature(labeled, apply: false);
                    });
                    Write(Row("calibrate", examples, options, dimensions, calibration));

                    var train = Measure(() =>
                    {
                        using var head = new VdmLinearChoiceHead(dimensions, optionNames);
                        _ = head.Train(labeled, epochs: 1);
                    });
                    Write(Row("train-1ep", examples, options, dimensions, train));
                }
            }
        }

        var demoExamples = BuildExamples(9, 3, 384, seed: 1);
        var demoOptions = OptionNames(3);
        var demoWatch = Stopwatch.StartNew();
        long demoBefore = GC.GetAllocatedBytesForCurrentThread();
        using (var demoHead = new VdmLinearChoiceHead(384, demoOptions, learningRate: 0.05f))
            _ = demoHead.Train(demoExamples, epochs: 300);
        demoWatch.Stop();
        long demoBytes = GC.GetAllocatedBytesForCurrentThread() - demoBefore;
        Write(Row("train-300ep", 9, 3, 384, (demoWatch.Elapsed.TotalMilliseconds, demoBytes)));

        Write("");
        Write("No pass/fail threshold. Compare medians across runs; do not treat one sample as a regression.");

        string? root = FindRepoRoot();
        if (root is null)
        {
            Write("Repo root not found; table was not written to release/vCurrent.");
            return 0;
        }

        string dir = Path.Combine(root, "release", "vCurrent");
        Directory.CreateDirectory(dir);
        string path = Path.Combine(dir, "vdm-head-profile.txt");
        File.WriteAllText(path, string.Join(Environment.NewLine, lines) + Environment.NewLine, Encoding.UTF8);
        Write($"Wrote {path}");
        return 0;
    }

    public static int RunBatch()
    {
        var lines = new List<string>();
        void Write(string line)
        {
            Console.WriteLine(line);
            lines.Add(line);
        }

        Write("=== VDM linear choice head mini-batch profile (human-run) ===");
        Write($"Runtime: {Environment.Version}  Platform: {RuntimeInformation.OSArchitecture}");
        if (IsDebugBuild())
            Write("WARNING: Debug build — numbers are not representative. Run with -c Release.");
        Write("One epoch. Median of 3 after 1 warmup. batchSize 1 is the per-example trajectory; larger batches are a different Adam trajectory.");
        Write("");
        Write($"{"examples",10} {"options",8} {"dim",6} {"batch",8} {"ms",12} {"bytes",14}");

        foreach (int examples in new[] { 1_000, 10_000 })
        {
            foreach (int dimensions in new[] { 384, 768 })
            {
                const int options = 100;
                var labeled = BuildExamples(examples, options, dimensions, seed: 1);
                var optionNames = OptionNames(options);
                foreach (int batchSize in new[] { 1, 32, 256, examples })
                {
                    var measured = Measure(() =>
                    {
                        using var head = new VdmLinearChoiceHead(dimensions, optionNames);
                        _ = head.Train(labeled, epochs: 1, batchSize: batchSize);
                    });
                    Write($"{examples,10} {options,8} {dimensions,6} {batchSize,8} {measured.MedianMs,12:F3} {measured.Bytes,14}");
                }
            }
        }

        string? root = FindRepoRoot();
        if (root is null)
        {
            Write("Repo root not found; table was not written to release/vCurrent.");
            return 0;
        }

        string dir = Path.Combine(root, "release", "vCurrent");
        Directory.CreateDirectory(dir);
        string path = Path.Combine(dir, "vdm-head-batch.txt");
        File.WriteAllText(path, string.Join(Environment.NewLine, lines) + Environment.NewLine, Encoding.UTF8);
        Write($"Wrote {path}");
        return 0;
    }

    static string Row(string leg, int examples, int options, int dimensions, (double MedianMs, long Bytes) measurement)
        => $"{leg,-12} {examples,10} {options,8} {dimensions,6} {measurement.MedianMs,12:F3} {measurement.Bytes,14}";

    static string[] OptionNames(int count)
    {
        var names = new string[count];
        for (int i = 0; i < count; i++)
            names[i] = "opt" + i.ToString(CultureInfo.InvariantCulture);
        return names;
    }

    static LabeledExample[] BuildExamples(int count, int options, int dimensions, int seed)
    {
        var random = new Random(seed);
        var names = OptionNames(options);
        var examples = new LabeledExample[count];
        for (int i = 0; i < count; i++)
        {
            var embedding = new float[dimensions];
            for (int d = 0; d < dimensions; d++)
                embedding[d] = (float)(random.NextDouble() * 2.0 - 1.0);
            examples[i] = new LabeledExample(embedding, names[i % options]);
        }
        return examples;
    }

    static (double MedianMs, long Bytes) Measure(Action operation)
    {
        for (int i = 0; i < Warmups; i++)
            operation();

        var timings = new double[Samples];
        long bestBytes = long.MaxValue;
        for (int i = 0; i < Samples; i++)
        {
            long beforeBytes = GC.GetAllocatedBytesForCurrentThread();
            var stopwatch = Stopwatch.StartNew();
            operation();
            stopwatch.Stop();
            long afterBytes = GC.GetAllocatedBytesForCurrentThread();
            timings[i] = stopwatch.Elapsed.TotalMilliseconds;
            bestBytes = Math.Min(bestBytes, afterBytes - beforeBytes);
        }

        Array.Sort(timings);
        return (timings[Samples / 2], bestBytes);
    }

    static string? FindRepoRoot()
    {
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir is not null)
        {
            if (File.Exists(Path.Combine(dir.FullName, "Nivara.slnx")))
                return dir.FullName;
            dir = dir.Parent;
        }
        return null;
    }

#if DEBUG
    static bool IsDebugBuild() => true;
#else
    static bool IsDebugBuild() => false;
#endif
}
