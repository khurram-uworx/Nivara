using Nivara.AI;
using NUnit.Framework;
using System.Globalization;

namespace Nivara.Tests.Samples;

/// <summary>
/// Guard for the NivaraVdm sample modes that must stay runnable without model weights.
/// <c>--decision-log</c> (#1919) is the compile-checked example for batch decisions,
/// epsilon metadata, ranking, and outcome logs. Propensity numbers are same-runtime only.
/// <c>--choice-heads</c> (#1927) is the compile-checked example for cosine, custom, and
/// AutoDiff heads through <c>VdmDecisionClient</c>. Hash overlap and learned loss are
/// same-runtime; hash is not a semantic claim. <c>--serve-head</c> with <c>--no-serve</c>
/// prints the decision the endpoint client would serve and does not bind a port.
/// <c>--org</c> trains four agent heads and one reconciling head. Hash selections are
/// same-runtime; they are not a semantic claim.
/// </summary>
[TestFixture]
public class NivaraVdmCliArgumentTests
{
    static int ProcessTimeoutMs = 30_000;
    static readonly string DllPath = SampleCliProcess.ResolveDllPath("NivaraVdm.dll");
    static readonly string CliWorkingDirectory = SampleCliProcess.CreateEmptyWorkingDirectory("nivara-vdm-cli-");

    [OneTimeSetUp]
    public void TheSampleMustBeBuilt()
    {
        SampleCliProcess.AssertBuilt(DllPath);
        ProcessTimeoutMs = SampleCliProcess.CalibratedTimeoutMs(DllPath, CliWorkingDirectory);
    }

    [OneTimeTearDown]
    public void RemoveCliWorkingDirectory() => SampleCliProcess.DeleteWorkingDirectory(CliWorkingDirectory);

    [Test]
    public void DecisionLog_MissingEmbedder_FailsBeforeTheMode()
    {
        var result = Run("--decision-log");

        Assert.That(result.ExitCode, Is.Not.EqualTo(0),
            $"expected a non-zero exit, got {result.ExitCode}. stderr:{Environment.NewLine}{result.StdErr}");
        Assert.That(result.StdErr, Does.Contain("Missing required --embedder"));
        Assert.That(result.StdOut, Does.Not.Contain("decision-log state="));
    }

    [Test]
    public void DecisionLog_HashEmbedder_PrintsLogsAndTieBreakAndRepeats()
    {
        var first = Run("--decision-log", "--embedder", "hash");
        var second = Run("--decision-log", "--embedder", "hash");

        AssertCompleted(first);
        AssertCompleted(second);
        Assert.That(StableLines(second.StdOut), Is.EqualTo(StableLines(first.StdOut)),
            "two hash runs did not print the same decision-log lines");
    }

    [Test]
    public void ChoiceHeads_MissingEmbedder_FailsBeforeTheMode()
    {
        var result = Run("--choice-heads");

        Assert.That(result.ExitCode, Is.Not.EqualTo(0),
            $"expected a non-zero exit, got {result.ExitCode}. stderr:{Environment.NewLine}{result.StdErr}");
        Assert.That(result.StdErr, Does.Contain("Missing required --embedder"));
        Assert.That(result.StdOut, Does.Not.Contain("choice-heads "));
    }

    [Test]
    public void ChoiceHeads_HashEmbedder_PrintsHeadsFallbackRefusalAndLearnedLoss()
    {
        var first = Run("--choice-heads", "--embedder", "hash");
        var second = Run("--choice-heads", "--embedder", "hash");

        AssertChoiceHeadsCompleted(first);
        AssertChoiceHeadsCompleted(second);
        Assert.That(ChoiceHeadLines(second.StdOut), Is.EqualTo(ChoiceHeadLines(first.StdOut)),
            "two hash runs did not print the same choice-heads lines");
    }

    [Test]
    public void ServeHead_MissingEmbedder_FailsBeforeTheMode()
    {
        var result = Run("--serve-head", "cosine");

        Assert.That(result.ExitCode, Is.Not.EqualTo(0),
            $"expected a non-zero exit, got {result.ExitCode}. stderr:{Environment.NewLine}{result.StdErr}");
        Assert.That(result.StdErr, Does.Contain("Missing required --embedder"));
        Assert.That(result.StdOut, Does.Not.Contain("serve-head "));
    }

    [Test]
    public void ServeHead_UnknownValue_FailsBeforeADecision()
    {
        var result = Run("--serve-head", "bogon", "--embedder", "hash");

        Assert.That(result.ExitCode, Is.Not.EqualTo(0),
            $"expected a non-zero exit, got {result.ExitCode}. stderr:{Environment.NewLine}{result.StdErr}");
        Assert.That(result.StdErr, Does.Contain("Unknown --serve-head value 'bogon'"));
        Assert.That(result.StdErr, Does.Contain("linear, cosine, keyword, learned"));
        Assert.That(result.StdOut, Does.Not.Contain("serve-head "));
        Assert.That(result.StdOut, Does.Not.Contain("Serving decision endpoint"));
    }

    [Test]
    public void ServeHead_NoServeHash_PrintsCosineKeywordAndLearned()
    {
        var cosine = Run("--serve-head", "cosine", "--no-serve", "--embedder", "hash");
        var keyword = Run("--serve-head", "keyword", "--no-serve", "--embedder", "hash");
        var learned = Run("--serve-head", "learned", "--no-serve", "--embedder", "hash");

        AssertServeHead(cosine, "cosine", "headId=cosine", "selected=billing", "source=head");
        AssertServeHead(keyword, "keyword", "headId=keyword-margin", "selected=billing", "source=head");
        AssertServeHead(learned, "learned", "headId=sample-linear", "selected=billing", "source=head");
    }

    [Test]
    public void Org_MissingEmbedder_FailsBeforeTheMode()
    {
        var result = Run("--org");

        Assert.That(result.ExitCode, Is.Not.EqualTo(0),
            $"expected a non-zero exit, got {result.ExitCode}. stderr:{Environment.NewLine}{result.StdErr}");
        Assert.That(result.StdErr, Does.Contain("Missing required --embedder"));
        Assert.That(result.StdOut, Does.Not.Contain("org-decision "));
    }

    [Test]
    public void Org_HashEmbedder_PrintsAgentDecisionsAndReconciles()
    {
        var first = Run("--org", "--embedder", "hash");
        var second = Run("--org", "--embedder", "hash");

        AssertOrg(first);
        AssertOrg(second);
        Assert.That(OrgLines(second.StdOut), Is.EqualTo(OrgLines(first.StdOut)),
            "two hash runs did not print the same org-decision lines");
    }

    static void AssertOrg(SampleCliResult result)
    {
        Assert.That(result.ExitCode, Is.EqualTo(0),
            $"expected exit 0, got {result.ExitCode}. stderr:{Environment.NewLine}{result.StdErr}{Environment.NewLine}stdout:{Environment.NewLine}{result.StdOut}");
        Assert.That(result.StdOut, Does.Not.Contain("Serving decision endpoint"));
        Assert.That(result.StdOut, Does.Contain("--org: demo complete."));

        var lines = OrgLines(result.StdOut);
        Assert.That(lines, Has.Length.EqualTo(5));
        AssertLine(lines[0], "org-decision finance:", "selected=reject", "source=head", "headId=finance");
        AssertLine(lines[1], "org-decision engineering:", "selected=revise", "source=head", "headId=engineering");
        AssertLine(lines[2], "org-decision security:", "selected=reject", "source=head", "headId=security");
        AssertLine(lines[3], "org-decision commercial:", "selected=approve", "source=head", "headId=commercial");
        AssertLine(lines[4], "org-decision org:", "selected=reject", "source=head", "headId=org");
        foreach (var line in lines)
        {
            double loss = Field(line, "loss", greaterThanZero: true);
            Assert.That(loss, Is.LessThan(0.01d), line);
        }
    }

    static string[] OrgLines(string stdout) =>
        stdout.Split(['\r', '\n'], StringSplitOptions.RemoveEmptyEntries)
            .Where(line => line.StartsWith("org-decision ", StringComparison.Ordinal))
            .ToArray();

    static void AssertServeHead(SampleCliResult result, string name, params string[] parts)
    {
        Assert.That(result.ExitCode, Is.EqualTo(0),
            $"expected exit 0, got {result.ExitCode}. stderr:{Environment.NewLine}{result.StdErr}{Environment.NewLine}stdout:{Environment.NewLine}{result.StdOut}");
        Assert.That(result.StdOut, Does.Not.Contain("Serving decision endpoint"));
        Assert.That(result.StdOut, Does.Contain("--serve-head: demo complete."));
        var line = result.StdOut.Split(['\r', '\n'], StringSplitOptions.RemoveEmptyEntries)
            .Single(item => item.StartsWith("serve-head ", StringComparison.Ordinal));
        Assert.That(line, Does.StartWith($"serve-head {name}: "));
        foreach (var part in parts)
            Assert.That(line, Does.Contain(part), line);
    }

    static void AssertChoiceHeadsCompleted(SampleCliResult result)
    {
        Assert.That(result.ExitCode, Is.EqualTo(0),
            $"expected exit 0, got {result.ExitCode}. stderr:{Environment.NewLine}{result.StdErr}{Environment.NewLine}stdout:{Environment.NewLine}{result.StdOut}");
        Assert.That(result.StdOut, Does.Not.Contain("Serving decision endpoint"));
        Assert.That(result.StdOut, Does.Not.Contain("served head:"));
        Assert.That(result.StdOut, Does.Contain("--choice-heads: demo complete."));

        var lines = ChoiceHeadLines(result.StdOut);
        Assert.That(lines, Has.Length.EqualTo(8));
        AssertLine(lines[0], "cosine:", "answer=choice selected=billing", "source=head", "headId=cosine", "abstained=False", "fallback=-");
        AssertLine(lines[1], "cosine-missing-question:", "source=nearest_outcome", "headId=cosine", "fallback=missing_question");
        AssertLine(lines[2], "cosine-none-label:", "source=nearest_outcome", "headId=cosine", "fallback=none_label");
        AssertLine(lines[3], "custom-decide:", "answer=choice selected=billing", "source=head", "headId=keyword-margin", "fallback=-");
        AssertLine(lines[4], "custom-defer:", "source=nearest_outcome", "headId=keyword-margin", "fallback=not_applicable");
        AssertLine(lines[5], "custom-refuse:", "answer=unanswered reason=refusal", "source=head", "headId=keyword-margin", "abstained=True", "abstention=threshold");
        AssertLine(lines[6], "learned-before:", "answer=choice selected=account", "source=head", "headId=sample-linear", "calibrated=False");
        AssertLine(lines[7], "learned-after:", "answer=choice selected=billing", "source=head", "headId=sample-linear", "calibrated=False");

        double before = Loss(lines[6]);
        double after = Loss(lines[7]);
        Assert.That(after, Is.LessThan(before), $"learned loss did not drop: before={before} after={after}");
        Assert.That(Bias0(lines[6]), Is.EqualTo(0d));
        Assert.That(Bias0(lines[7]), Is.Not.EqualTo(0d));
    }

    static void AssertLine(string line, params string[] parts)
    {
        foreach (var part in parts)
            Assert.That(line, Does.Contain(part), line);
    }

    static double Loss(string line) => Field(line, "loss", greaterThanZero: true);

    static double Bias0(string line) => Field(line, "bias0", greaterThanZero: false);

    static double Field(string line, string name, bool greaterThanZero)
    {
        string value = line.Split($" {name}=")[1].Split(' ')[0];
        Assert.That(double.TryParse(value, NumberStyles.Float, CultureInfo.InvariantCulture, out double parsed), Is.True, line);
        Assert.That(double.IsFinite(parsed), Is.True, line);
        if (greaterThanZero)
            Assert.That(parsed, Is.GreaterThan(0d), line);
        return parsed;
    }

    static string[] ChoiceHeadLines(string stdout) =>
        stdout.Split(['\r', '\n'], StringSplitOptions.RemoveEmptyEntries)
            .Where(line => line.StartsWith("choice-heads ", StringComparison.Ordinal))
            .ToArray();

    static void AssertCompleted(SampleCliResult result)
    {
        Assert.That(result.ExitCode, Is.EqualTo(0),
            $"expected exit 0, got {result.ExitCode}. stderr:{Environment.NewLine}{result.StdErr}{Environment.NewLine}stdout:{Environment.NewLine}{result.StdOut}");
        Assert.That(result.StdOut, Does.Not.Contain("Serving decision endpoint"));
        Assert.That(result.StdOut, Does.Contain("--decision-log: demo complete."));

        var lines = StableLines(result.StdOut);
        Assert.That(lines, Has.Length.EqualTo(4));
        Assert.That(lines[0], Does.StartWith("decision-log state=state-0 "));
        Assert.That(lines[1], Does.StartWith("decision-log state=state-1 "));
        Assert.That(lines[2], Does.StartWith("decision-log state=state-2 "));
        AssertLogShape(lines[0]);
        AssertLogShape(lines[1]);
        AssertLogShape(lines[2]);
        Assert.That(lines[3], Does.StartWith("decision-log ranking: acct-3:0.9, bill-3:0.9, ship-3:0.4 | "));
        Assert.That(lines[3], Does.Contain(VdmRanking.DefaultSemantics));
    }

    static void AssertLogShape(string line)
    {
        Assert.That(line, Does.Contain(" answer="));
        Assert.That(line, Does.Contain(" action="));
        Assert.That(line, Does.Not.Contain("action=null"));
        Assert.That(line, Does.Match(@"exploratory=(True|False)"));
        Assert.That(line, Does.Match(@"evidence=account:\[[^\[\]]+\]"));
        Assert.That(line, Does.Match(@";billing:\[[^\[\]]+\]"));
        Assert.That(line, Does.Match(@";shipping:\[[^\[\]]+\]"));

        string propensity = line.Split(" propensity=")[1].Split(' ')[0];
        Assert.That(double.TryParse(propensity, NumberStyles.Float, CultureInfo.InvariantCulture, out double value), Is.True, line);
        Assert.That(double.IsFinite(value), Is.True, line);
        Assert.That(value, Is.GreaterThan(0d).And.LessThanOrEqualTo(1d));
    }

    static string[] StableLines(string stdout) =>
        stdout.Split(['\r', '\n'], StringSplitOptions.RemoveEmptyEntries)
            .Where(line => line.StartsWith("decision-log ", StringComparison.Ordinal))
            .ToArray();

    static SampleCliResult Run(params string[] args) =>
        SampleCliProcess.Run(DllPath, CliWorkingDirectory, ProcessTimeoutMs, args);
}
