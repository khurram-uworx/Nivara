using System.Globalization;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace NivaraFineTuning;

public sealed record WorklogLogTimeCall(string Ticket, decimal Hours, string Date);

public sealed record WorklogEvalCase(
    string UserText,
    string ExpectedAssistant,
    IReadOnlyList<WorklogLogTimeCall> ExpectedCalls,
    bool ExpectedClarification);

public sealed record WorklogPerCaseResult(
    int Index,
    string CaseKind,
    string Expected,
    string Predicted,
    string ParsedCalls,
    bool Success,
    string Reason);

public sealed record WorklogEvalMetrics(
    int Total,
    int ValidStructure,
    int TicketCorrect,
    int HoursCorrect,
    int DateCorrect,
    int MultiTicketCorrect,
    int MultiTicketTotal,
    int ClarificationCorrect,
    int ClarificationTotal,
    int ConventionCorrect,
    int ConventionTotal,
    int CaseSuccessCorrect = 0,
    int CaseSuccessTotal = 0)
{
    public double ValidStructureRate => Total == 0 ? 0 : (double)ValidStructure / Total;
    public double TicketAccuracy => Total == 0 ? 0 : (double)TicketCorrect / Total;
    public double HoursAccuracy => Total == 0 ? 0 : (double)HoursCorrect / Total;
    public double DateAccuracy => Total == 0 ? 0 : (double)DateCorrect / Total;
    public double MultiTicketAccuracy => MultiTicketTotal == 0 ? 1 : (double)MultiTicketCorrect / MultiTicketTotal;
    public double ClarificationAccuracy => ClarificationTotal == 0 ? 1 : (double)ClarificationCorrect / ClarificationTotal;
    public double ConventionAccuracy => ConventionTotal == 0 ? 1 : (double)ConventionCorrect / ConventionTotal;
    public double CaseSuccessRate => CaseSuccessTotal == 0 ? 0 : (double)CaseSuccessCorrect / CaseSuccessTotal;

    public string ToReport(string label)
    {
        static string Pct(double value) => string.Create(CultureInfo.InvariantCulture, $"{value * 100:0.0}%");
        return $"""
{label}
  case_success={CaseSuccessCorrect}/{CaseSuccessTotal} ({Pct(CaseSuccessRate)})
  total={Total}
  valid_structure={ValidStructure}/{Total} ({Pct(ValidStructureRate)})
  ticket={TicketCorrect}/{Total} ({Pct(TicketAccuracy)})
  hours={HoursCorrect}/{Total} ({Pct(HoursAccuracy)})
  date={DateCorrect}/{Total} ({Pct(DateAccuracy)})
  multi_ticket={MultiTicketCorrect}/{MultiTicketTotal} ({Pct(MultiTicketAccuracy)})
  clarification={ClarificationCorrect}/{ClarificationTotal} ({Pct(ClarificationAccuracy)})
  convention={ConventionCorrect}/{ConventionTotal} ({Pct(ConventionAccuracy)})
""";
    }
}

public static class WorklogSftEvaluator
{
    static readonly Regex ToolCallRegex = new(@"<tool_call>\s*<function>\s*LogTime\s*</function>(?<body>.*?)</tool_call>", RegexOptions.Singleline | RegexOptions.IgnoreCase | RegexOptions.Compiled);
    static readonly Regex ParamRegex = new(@"<parameter=(?<name>[^>]+)>(?<value>.*?)</parameter>", RegexOptions.Singleline | RegexOptions.IgnoreCase | RegexOptions.Compiled);

    public static IReadOnlyList<WorklogLogTimeCall> ParseLogTimeCalls(string text)
    {
        if (string.IsNullOrWhiteSpace(text)) return [];
        var calls = new List<WorklogLogTimeCall>();
        foreach (Match m in ToolCallRegex.Matches(text))
        {
            var body = m.Groups["body"].Value;
            string? ticket = null;
            string? hoursRaw = null;
            string? date = null;
            foreach (Match p in ParamRegex.Matches(body))
            {
                var name = p.Groups["name"].Value.Trim().ToLowerInvariant();
                var value = p.Groups["value"].Value.Trim();
                switch (name)
                {
                    case "ticket": ticket = value; break;
                    case "hours": hoursRaw = value; break;
                    case "date": date = value; break;
                }
            }
            if (ticket is null || hoursRaw is null || date is null) continue;
            if (!decimal.TryParse(hoursRaw, NumberStyles.Number, CultureInfo.InvariantCulture, out var hours)) continue;
            calls.Add(new WorklogLogTimeCall(ticket, hours, date));
        }
        return calls;
    }

    public static bool IsClarification(string text)
    {
        if (string.IsNullOrWhiteSpace(text)) return false;
        if (ParseLogTimeCalls(text).Count > 0) return false;
        var lower = text.ToLowerInvariant();
        return lower.Contains("clarif") || lower.Contains("which ticket") || lower.Contains("how many hours") || lower.Contains("what date") || lower.Contains("could you") || lower.Contains("can you specify");
    }

    public static WorklogEvalCase FromExample(WorklogSftExample ex)
    {
        var user = ex.Messages.LastOrDefault(m => string.Equals(m.Role, "user", StringComparison.OrdinalIgnoreCase))?.Content ?? "";
        var assistant = ex.Messages.LastOrDefault(m => string.Equals(m.Role, "assistant", StringComparison.OrdinalIgnoreCase))?.Content ?? "";
        var calls = ParseLogTimeCalls(assistant);
        bool clarification = calls.Count == 0 && IsClarification(assistant);
        return new WorklogEvalCase(user, assistant, calls, clarification);
    }

    public static WorklogEvalMetrics Evaluate(IReadOnlyList<WorklogSftExample> examples, Func<WorklogSftExample, string> predict)
        => EvaluateDetailed(examples, predict).Metrics;

    public static (WorklogEvalMetrics Metrics, IReadOnlyList<WorklogPerCaseResult> Cases) EvaluateDetailed(
        IReadOnlyList<WorklogSftExample> examples,
        Func<WorklogSftExample, string> predict)
    {
        ArgumentNullException.ThrowIfNull(examples);
        ArgumentNullException.ThrowIfNull(predict);

        int total = examples.Count;
        int valid = 0, ticket = 0, hours = 0, date = 0, multiOk = 0, multiTotal = 0, clarOk = 0, clarTotal = 0, convOk = 0, convTotal = 0, caseSuccess = 0;
        var cases = new List<WorklogPerCaseResult>(examples.Count);

        for (int i = 0; i < examples.Count; i++)
        {
            var ex = examples[i];
            var expected = FromExample(ex);
            string predText = predict(ex) ?? "";
            var predCalls = ParseLogTimeCalls(predText);
            bool predClar = predCalls.Count == 0 && IsClarification(predText);

            bool structureOk = expected.ExpectedClarification ? predClar : predCalls.Count > 0;
            if (structureOk) valid++;

            bool caseOk = expected.ExpectedClarification
                ? predClar
                : predCalls.Count > 0 && predCalls.Count == expected.ExpectedCalls.Count && AllTuplesMatch(expected.ExpectedCalls, predCalls);
            if (caseOk) caseSuccess++;

            string caseKind = expected.ExpectedClarification ? "clarification"
                : expected.ExpectedCalls.Count > 1 ? "multi_ticket"
                : "tool_call";
            string reason = caseOk ? "ok"
                : expected.ExpectedClarification
                    ? (predCalls.Count > 0 ? "unexpected_tool_call" : "missing_clarification")
                    : predCalls.Count == 0 ? "missing_tool_call"
                    : predCalls.Count != expected.ExpectedCalls.Count ? "call_count_mismatch"
                    : !AllTuplesMatch(expected.ExpectedCalls, predCalls) ? "tuple_mismatch"
                    : "invalid";

            if (expected.ExpectedClarification)
            {
                clarTotal++;
                if (predClar) clarOk++;
            }
            else
            {
                bool exactCount = predCalls.Count == expected.ExpectedCalls.Count;
                bool allTickets = AllFieldMatches(expected.ExpectedCalls, predCalls, static (e, p) => string.Equals(p.Ticket, e.Ticket, StringComparison.OrdinalIgnoreCase));
                bool allHours = AllFieldMatches(expected.ExpectedCalls, predCalls, static (e, p) => p.Hours == e.Hours);
                bool allDates = AllFieldMatches(expected.ExpectedCalls, predCalls, static (e, p) => string.Equals(p.Date, e.Date, StringComparison.OrdinalIgnoreCase));
                bool exactTuples = exactCount && AllTuplesMatch(expected.ExpectedCalls, predCalls);

                if (allTickets && exactCount) ticket++;
                if (allHours && exactCount) hours++;
                if (allDates && exactCount) date++;

                if (expected.ExpectedCalls.Count > 1)
                {
                    multiTotal++;
                    if (exactTuples) multiOk++;
                }

                var convention = DetectConvention(expected.UserText);
                if (convention is not null)
                {
                    convTotal++;
                    if (ConventionSatisfied(convention, predCalls)) convOk++;
                    else if (caseKind == "tool_call") caseKind = "convention";
                }
            }

            cases.Add(new WorklogPerCaseResult(
                i,
                caseKind,
                string.Join(" | ", expected.ExpectedCalls.Select(c => $"{c.Ticket}:{c.Hours.ToString(CultureInfo.InvariantCulture)}:{c.Date}")),
                predText,
                string.Join(" | ", predCalls.Select(c => $"{c.Ticket}:{c.Hours.ToString(CultureInfo.InvariantCulture)}:{c.Date}")),
                caseOk,
                reason));
        }

        var metrics = new WorklogEvalMetrics(total, valid, ticket, hours, date, multiOk, multiTotal, clarOk, clarTotal, convOk, convTotal, caseSuccess, total);
        return (metrics, cases);
    }

    static string? DetectConvention(string userText)
    {
        var lower = userText.ToLowerInvariant();
        if (lower.Contains("all day") || lower.Contains("full day")) return "all-day";
        if (lower.Contains("half day") || lower.Contains("half-day")) return "half-day";
        return null;
    }

    static bool ConventionSatisfied(string convention, IReadOnlyList<WorklogLogTimeCall> calls)
    {
        if (calls.Count == 0) return false;
        return convention switch
        {
            "all-day" => calls.All(c => c.Hours == 8m),
            "half-day" => calls.All(c => c.Hours == 4m),
            _ => true
        };
    }

    static bool AllFieldMatches(
        IReadOnlyList<WorklogLogTimeCall> expected,
        IReadOnlyList<WorklogLogTimeCall> predicted,
        Func<WorklogLogTimeCall, WorklogLogTimeCall, bool> match)
    {
        var remaining = predicted.ToList();
        foreach (var e in expected)
        {
            int idx = remaining.FindIndex(p => match(e, p));
            if (idx < 0) return false;
            remaining.RemoveAt(idx);
        }
        return true;
    }

    static bool AllTuplesMatch(IReadOnlyList<WorklogLogTimeCall> expected, IReadOnlyList<WorklogLogTimeCall> predicted)
    {
        var remaining = predicted.ToList();
        foreach (var e in expected)
        {
            int idx = remaining.FindIndex(p =>
                string.Equals(p.Ticket, e.Ticket, StringComparison.OrdinalIgnoreCase)
                && p.Hours == e.Hours
                && string.Equals(p.Date, e.Date, StringComparison.OrdinalIgnoreCase));
            if (idx < 0) return false;
            remaining.RemoveAt(idx);
        }
        return remaining.Count == 0;
    }

    public static void WritePerCaseJsonl(string path, IReadOnlyList<WorklogPerCaseResult> cases)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        ArgumentNullException.ThrowIfNull(cases);
        var dir = Path.GetDirectoryName(path);
        if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);

        using var stream = new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.Read);
        using var writer = new StreamWriter(stream);
        foreach (var c in cases)
        {
            writer.WriteLine(JsonSerializer.Serialize(new
            {
                index = c.Index,
                caseKind = c.CaseKind,
                expected = c.Expected,
                predicted = c.Predicted,
                parsedCalls = c.ParsedCalls,
                success = c.Success,
                reason = c.Reason
            }));
        }
    }
}
