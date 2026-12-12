using Microsoft.Extensions.AI;
using System.ComponentModel;
using System.Globalization;
using System.Text.RegularExpressions;

namespace Nivara.Samples.Chat.Qwen;

/// <summary>One parsed worklog <c>LogTime</c> call.</summary>
internal sealed record WorklogLogTimeCall(string Ticket, decimal Hours, string Date);

/// <summary>
/// The worklog adapter's Hermes tool-call dialect, kept separate from
/// <see cref="QwenToolCallParser"/> (which handles Qwen's JSON dialect). The regexes mirror the
/// run-of-record evaluator in <c>NivaraFineTuning.WorklogSftEvaluator</c>.
/// </summary>
internal static class WorklogToolCalls
{
    public const string LogTimeName = "LogTime";

    static readonly Regex ToolCallRegex = new(
        @"<tool_call>\s*<function>\s*LogTime\s*</function>(?<body>.*?)</tool_call>",
        RegexOptions.Singleline | RegexOptions.IgnoreCase | RegexOptions.Compiled);

    static readonly Regex ParamRegex = new(
        @"<parameter=(?<name>[^>]+)>(?<value>.*?)</parameter>",
        RegexOptions.Singleline | RegexOptions.IgnoreCase | RegexOptions.Compiled);

    public static IReadOnlyList<WorklogLogTimeCall> Parse(string text)
    {
        if (string.IsNullOrWhiteSpace(text))
            return [];

        var calls = new List<WorklogLogTimeCall>();
        foreach (Match match in ToolCallRegex.Matches(text))
        {
            string? ticket = null, hoursRaw = null, date = null;
            foreach (Match p in ParamRegex.Matches(match.Groups["body"].Value))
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

            if (ticket is null || hoursRaw is null || date is null)
                continue;
            if (!decimal.TryParse(hoursRaw, NumberStyles.Number, CultureInfo.InvariantCulture, out var hours))
                continue;
            calls.Add(new WorklogLogTimeCall(ticket, hours, date));
        }

        return calls;
    }

    public static bool IsClarification(string text)
    {
        if (string.IsNullOrWhiteSpace(text) || Parse(text).Count > 0)
            return false;
        var lower = text.ToLowerInvariant();
        return lower.Contains("clarif") || lower.Contains("which ticket") || lower.Contains("how many hours")
            || lower.Contains("what date") || lower.Contains("could you") || lower.Contains("can you specify");
    }

    /// <summary>Order-insensitive multiset match (the run-of-record case-success rule).</summary>
    public static bool Matches(IReadOnlyList<WorklogLogTimeCall> expected, IReadOnlyList<WorklogLogTimeCall> predicted)
    {
        if (expected.Count != predicted.Count)
            return false;

        var remaining = predicted.ToList();
        foreach (var e in expected)
        {
            int index = remaining.FindIndex(p =>
                string.Equals(p.Ticket, e.Ticket, StringComparison.OrdinalIgnoreCase)
                && p.Hours == e.Hours
                && string.Equals(p.Date, e.Date, StringComparison.OrdinalIgnoreCase));
            if (index < 0)
                return false;
            remaining.RemoveAt(index);
        }

        return true;
    }

    public static AIFunction CreateLogTimeFunction(string label = LogTimeName, Action<string>? sink = null)
    {
        var tool = new LogTimeTool(label, sink ?? Console.WriteLine);
        return AIFunctionFactory.Create((Func<string, double, string, string>)tool.LogTime, name: LogTimeName);
    }

    sealed class LogTimeTool
    {
        readonly string label;
        readonly Action<string> write;

        internal LogTimeTool(string label, Action<string> write)
        {
            this.label = label;
            this.write = write;
        }

        [Description("Logs time worked against a ticket and returns the logged entry.")]
        internal string LogTime(
            [Description("Ticket ID, e.g. UI-77")] string ticket,
            [Description("Hours worked (decimal)")] double hours,
            [Description("ISO date, YYYY-MM-DD")] string date)
        {
            var line = $"[{label}] {ticket} | {hours.ToString("0.##", CultureInfo.InvariantCulture)}h | {date}";
            write(line);
            return line;
        }
    }
}

/// <summary>
/// Bridges the worklog adapter's Hermes output into the Microsoft.Extensions.AI function loop.
/// The first inner call exposes the model's decoded text and turns parsed <c>LogTime</c> blocks
/// into <see cref="FunctionCallContent"/>. After MEAI invokes the functions, the follow-up inner
/// call is intercepted with a neutral final message: the adapter was trained on
/// <c>[system,user] → tool call</c> only, so asking it to consume a <c>&lt;tool_response&gt;</c>
/// turn would be out of distribution.
/// </summary>
internal sealed class WorklogToolCallClient : DelegatingChatClient
{
    readonly Action<string>? onText;

    public WorklogToolCallClient(IChatClient innerClient, Action<string>? onText = null)
        : base(innerClient)
        => this.onText = onText;

    public override async Task<ChatResponse> GetResponseAsync(
        IEnumerable<ChatMessage> messages,
        ChatOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(messages);
        var history = messages as IReadOnlyList<ChatMessage> ?? messages.ToList();

        var results = history
            .SelectMany(m => m.Contents?.OfType<FunctionResultContent>() ?? [])
            .ToArray();

        if (results.Length > 0)
        {
            var text = results.Length == 1 ? "Logged 1 time entry." : $"Logged {results.Length} time entries.";
            return new ChatResponse(new ChatMessage(ChatRole.Assistant, text));
        }

        var response = await base.GetResponseAsync(history, options, cancellationToken).ConfigureAwait(false);
        var raw = response.Text ?? "";
        onText?.Invoke(raw);

        var calls = WorklogToolCalls.Parse(raw);
        if (calls.Count == 0)
            return response;

        var message = new ChatMessage(ChatRole.Assistant, (string?)null);
        foreach (var call in calls)
        {
            message.Contents.Add(new FunctionCallContent(
                $"call_{Guid.NewGuid():N}",
                WorklogToolCalls.LogTimeName,
                new Dictionary<string, object?>(StringComparer.Ordinal)
                {
                    ["ticket"] = call.Ticket,
                    ["hours"] = (double)call.Hours,
                    ["date"] = call.Date,
                }));
        }

        return new ChatResponse(message);
    }
}
