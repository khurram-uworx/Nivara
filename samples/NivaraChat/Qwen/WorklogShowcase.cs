using Microsoft.Extensions.AI;
using Nivara.AI;
using Nivara.AutoDiff.Nn;
using Nivara.Samples;
using Nivara.Samples.Chat.Qwen;
using Nivara.Silk;
using System.Globalization;
using System.Numerics;
using System.Security.Cryptography;
using System.Text.Json;

namespace NivaraChat.Qwen;

/// <summary>
/// The <c>--qwen worklog</c> showcase (issue #1764): load the committed worklog LoRA adapter over
/// in-process Qwen, run the worklog prompts greedy, and show base vs adapted where the adapted
/// model's Hermes <c>LogTime</c> output is dispatched as a Microsoft.Extensions.AI tool call.
/// </summary>
internal static class WorklogShowcase
{
    const string BaseModelId = "qwen2.5-0.5b-instruct";
    const int GreedySeed = 42;

    public static async Task RunCpu<TWeight>(
        LlamaForCausalLM<float, TWeight> model,
        Gpt2BpeTokenizer tokenizer,
        LlamaConfig config,
        QwenMode.QwenOptions options)
        where TWeight : struct, IFloatingPointIeee754<TWeight>
    {
        var cases = LoadCases(options);
        var artifact = LoadArtifact(options.AdapterPath!);
        PrintHeader("CPU", options, cases.Count, artifact);

        Console.WriteLine("Base pass (no adapter):");
        var baseOutcomes = await RunCasesAsync(
            NewCpuClient(model, tokenizer, config, options),
            cases,
            disposeClient: true);

        Console.WriteLine($"Applying LoRA adapter (rank {artifact.Manifest.Rank}, alpha {artifact.Manifest.Alpha.ToString(CultureInfo.InvariantCulture)}, targets {string.Join(",", artifact.Manifest.Targets)})...");
        QwenMode.ApplyCpuAdapterFromArtifact(model, artifact);

        Console.WriteLine("Adapted pass:");
        var adaptedOutcomes = await RunCasesAsync(
            NewCpuClient(model, tokenizer, config, options),
            cases,
            disposeClient: true);

        PrintSummary(baseOutcomes, adaptedOutcomes);
    }

    public static async Task RunSilk(
        SilkQwenSession session,
        Gpt2BpeTokenizer tokenizer,
        LlamaConfig config,
        QwenMode.QwenOptions options)
    {
        var cases = LoadCases(options);
        var artifact = LoadArtifact(options.AdapterPath!);
        PrintHeader("Silk/OpenCL", options, cases.Count, artifact);

        Console.WriteLine("Base pass (no adapter):");
        var baseOutcomes = await RunCasesAsync(
            NewSilkClient(session, tokenizer, config, options),
            cases,
            disposeClient: false);

        Console.WriteLine($"Applying LoRA adapter (rank {artifact.Manifest.Rank}, alpha {artifact.Manifest.Alpha.ToString(CultureInfo.InvariantCulture)}, targets {string.Join(",", artifact.Manifest.Targets)})...");
        session.LoadAdapterBundle(options.AdapterPath!);

        Console.WriteLine("Adapted pass:");
        var adaptedOutcomes = await RunCasesAsync(
            NewSilkClient(session, tokenizer, config, options),
            cases,
            disposeClient: false);

        PrintSummary(baseOutcomes, adaptedOutcomes);
    }

    static QwenChatClient<float, TWeight> NewCpuClient<TWeight>(
        LlamaForCausalLM<float, TWeight> model,
        Gpt2BpeTokenizer tokenizer,
        LlamaConfig config,
        QwenMode.QwenOptions options)
        where TWeight : struct, IFloatingPointIeee754<TWeight>
        => new(
            model, tokenizer, config,
            maxNewTokens: options.MaxNewTokens,
            temperature: 0f,
            topP: 1f,
            seed: GreedySeed,
            useKvCache: options.UseKvCache,
            knownToolNames: null);

    static SilkQwenChatClient NewSilkClient(
        SilkQwenSession session,
        Gpt2BpeTokenizer tokenizer,
        LlamaConfig config,
        QwenMode.QwenOptions options)
        => new(
            session, tokenizer, config,
            maxNewTokens: options.MaxNewTokens,
            temperature: 0f,
            topP: 1f,
            seed: GreedySeed,
            useKvCache: options.UseKvCache,
            knownToolNames: null);

    static async Task<List<CaseOutcome>> RunCasesAsync(
        IChatClient client,
        IReadOnlyList<WorklogCase> cases,
        bool disposeClient)
    {
        try
        {
            var outcomes = new List<CaseOutcome>(cases.Count);
            for (int i = 0; i < cases.Count; i++)
            {
                var item = cases[i];
                Console.WriteLine($"[{i + 1}/{cases.Count}] {item.User}");
                Console.WriteLine($"  expected : {DescribeExpected(item)}");

                var outcome = await RunCaseAsync(client, item);
                outcomes.Add(outcome);
                PrintOutcome(outcome);
            }

            return outcomes;
        }
        finally
        {
            if (disposeClient)
                client.Dispose();
        }
    }

    static async Task<CaseOutcome> RunCaseAsync(IChatClient client, WorklogCase item)
    {
        string raw = "";
        var logTime = WorklogToolCalls.CreateLogTimeFunction("LogTime");
        var toolClient = new WorklogToolCallClient(client, text => raw = text);
        var loop = new FunctionInvokingChatClient(toolClient)
        {
            MaximumIterationsPerRequest = 2,
        };

        var messages = new ChatMessage[]
        {
            new(ChatRole.System, item.System),
            new(ChatRole.User, item.User),
        };

        // Do not dispose the loop or the wrapper: DelegatingChatClient.Dispose forwards to the
        // inner client, and a Silk client disposes the shared session the caller still owns.
        var response = await loop.GetResponseAsync(messages, new ChatOptions { Tools = [logTime] });

        var trace = new List<string>();
        foreach (var message in response.Messages)
        {
            foreach (var content in message.Contents ?? [])
            {
                switch (content)
                {
                    case FunctionCallContent call:
                        trace.Add($"{call.Name}({FormatArguments(call.Arguments)})");
                        break;
                    case FunctionResultContent result when result.Result is not null:
                        trace.Add($"-> {result.Result}");
                        break;
                }
            }
        }

        var calls = WorklogToolCalls.Parse(raw);
        bool matched = item.ExpectationKnown && (item.ExpectedClarification
            ? calls.Count == 0 && WorklogToolCalls.IsClarification(raw)
            : WorklogToolCalls.Matches(item.ExpectedCalls, calls));

        return new CaseOutcome(item, raw, calls, trace, matched);
    }

    static void PrintOutcome(CaseOutcome outcome)
    {
        if (outcome.Calls.Count > 0)
            Console.WriteLine($"  calls    : {string.Join(" | ", outcome.Calls.Select(FormatCall))}");
        else
            Console.WriteLine($"  model    : {Shorten(outcome.RawText)}");

        foreach (var line in outcome.Trace)
            Console.WriteLine($"  {line}");

        Console.WriteLine($"  verdict  : {Verdict(outcome)}");
        Console.WriteLine();
    }

    static void PrintHeader(string backend, QwenMode.QwenOptions options, int caseCount, LoraAdapterArtifact artifact)
    {
        var sha = Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(options.AdapterPath!))).ToLowerInvariant();
        Console.WriteLine($"Worklog LoRA showcase - Qwen2.5-0.5B-Instruct ({backend})");
        Console.WriteLine($"  Adapter : {options.AdapterPath}");
        Console.WriteLine($"            SHA256 {sha}");
        Console.WriteLine($"            base={artifact.Manifest.BaseModelId} rank={artifact.Manifest.Rank} alpha={artifact.Manifest.Alpha.ToString(CultureInfo.InvariantCulture)} targets={string.Join(",", artifact.Manifest.Targets)} template={artifact.Manifest.Template}");
        Console.WriteLine($"  Cases   : {caseCount} from {options.WorklogData} (greedy, maxNewTokens={options.MaxNewTokens})");
        Console.WriteLine();
    }

    static void PrintSummary(IReadOnlyList<CaseOutcome> baseOutcomes, IReadOnlyList<CaseOutcome> adaptedOutcomes)
    {
        int known = baseOutcomes.Count(o => o.Case.ExpectationKnown);
        if (known > 0)
        {
            int baseMatched = baseOutcomes.Count(o => o.Case.ExpectationKnown && o.Matched);
            int adaptedMatched = adaptedOutcomes.Count(o => o.Case.ExpectationKnown && o.Matched);
            Console.WriteLine($"Summary: base {baseMatched}/{known} | adapted {adaptedMatched}/{known} matched (worklog LogTime cases).");
        }
        else
        {
            Console.WriteLine("Summary: custom input - no fixed expectation; see the emitted LogTime calls above.");
        }

        Console.WriteLine("Scope: worklog LogTime domain only; this is not a general tool-calling claim.");
    }

    static IReadOnlyList<WorklogCase> LoadCases(QwenMode.QwenOptions options)
    {
        var path = options.WorklogData!;
        if (!File.Exists(path))
            throw new FileNotFoundException($"Worklog dataset not found: {path}", path);

        string system = "";
        var cases = new List<WorklogCase>();
        int lineNumber = 0;
        foreach (var line in File.ReadLines(path))
        {
            lineNumber++;
            if (string.IsNullOrWhiteSpace(line))
                continue;

            WorklogCase parsed;
            try
            {
                parsed = ParseLine(line);
            }
            catch (Exception ex) when (ex is JsonException or KeyNotFoundException or InvalidOperationException)
            {
                throw new InvalidOperationException($"Failed to parse worklog case at {path}:{lineNumber}: {ex.Message}", ex);
            }

            if (system.Length == 0)
                system = parsed.System;
            cases.Add(parsed);
            if (options.Text is not null || cases.Count >= options.MaxCases)
                break;
        }

        if (cases.Count == 0)
            throw new InvalidOperationException($"Worklog dataset has no cases: {path}");

        if (options.Text is not null)
        {
            var custom = new WorklogCase(system, options.Text, [], ExpectedClarification: false, ExpectationKnown: false);
            return [custom];
        }

        return cases;
    }

    static WorklogCase ParseLine(string line)
    {
        using var doc = JsonDocument.Parse(line);
        var messages = doc.RootElement.GetProperty("messages");
        string system = "", user = "", assistant = "";
        foreach (var message in messages.EnumerateArray())
        {
            var role = message.GetProperty("role").GetString();
            var content = message.GetProperty("content").GetString() ?? "";
            switch (role)
            {
                case "system" when system.Length == 0: system = content; break;
                case "user": user = content; break;
                case "assistant": assistant = content; break;
            }
        }

        if (system.Length == 0)
            throw new InvalidOperationException("Worklog case has no system message.");
        if (user.Length == 0)
            throw new InvalidOperationException("Worklog case has no user message.");

        var calls = WorklogToolCalls.Parse(assistant);
        bool clarification = calls.Count == 0 && WorklogToolCalls.IsClarification(assistant);
        return new WorklogCase(system, user, calls, clarification, ExpectationKnown: true);
    }

    static LoraAdapterArtifact LoadArtifact(string path)
    {
        if (!File.Exists(path))
            throw new FileNotFoundException($"LoRA adapter not found: {path}", path);

        var artifact = LoraAdapterIO.Load(path);
        LoraAdapterIO.Validate(artifact, expectedBaseModelId: BaseModelId);
        if (!string.Equals(artifact.Manifest.Template, "qwen", StringComparison.OrdinalIgnoreCase))
            throw new InvalidOperationException(
                $"The worklog showcase requires a qwen-template adapter; '{path}' declares template '{artifact.Manifest.Template}'.");
        return artifact;
    }

    static string DescribeExpected(WorklogCase item)
    {
        if (!item.ExpectationKnown)
            return "(custom input - no fixed expectation)";
        if (item.ExpectedClarification)
            return "(clarification)";
        return string.Join(" | ", item.ExpectedCalls.Select(FormatCall));
    }

    static string FormatCall(WorklogLogTimeCall call)
        => $"{call.Ticket}:{call.Hours.ToString("0.##", CultureInfo.InvariantCulture)}:{call.Date}";

    static string FormatArguments(IDictionary<string, object?>? arguments)
        => arguments is null
            ? ""
            : string.Join(", ", arguments.Select(kv => $"{kv.Key}={kv.Value}"));

    static string Verdict(CaseOutcome outcome)
    {
        if (!outcome.Case.ExpectationKnown)
            return outcome.Calls.Count == 0 ? "no LogTime call" : $"{outcome.Calls.Count} LogTime call(s)";

        var expected = outcome.Case.ExpectedClarification ? 0 : outcome.Case.ExpectedCalls.Count;
        return outcome.Matched
            ? $"match ({outcome.Calls.Count}/{expected} call(s))"
            : $"miss ({outcome.Calls.Count}/{expected} call(s))";
    }

    static string Shorten(string text)
    {
        var single = string.Join(' ', text.Split(['\r', '\n'], StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries));
        if (single.Length == 0)
            return "(no text)";
        return single.Length <= 160 ? $"\"{single}\"" : $"\"{single[..157]}...\"";
    }

    sealed record WorklogCase(
        string System,
        string User,
        IReadOnlyList<WorklogLogTimeCall> ExpectedCalls,
        bool ExpectedClarification,
        bool ExpectationKnown);

    sealed record CaseOutcome(
        WorklogCase Case,
        string RawText,
        IReadOnlyList<WorklogLogTimeCall> Calls,
        IReadOnlyList<string> Trace,
        bool Matched);
}
