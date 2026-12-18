using Microsoft.Agents.AI;
using Microsoft.Agents.AI.Workflows;
using Microsoft.Extensions.AI;
using Nivara.Samples.Chat.Helpers;
using Nivara.Samples.Chat.Modes;
using NivaraChat.Shared;

namespace NivaraChat.Modes;

/// <summary>
/// --rag-space: "Retrieval Space Inspector". Builds the RAG index and exposes
/// corpus-bound SpaceOps tools (membership, outlier, nearest-reference, population shift)
/// as MEAI AIFunctions for an LLM agent to orchestrate. Geometric signals only; not posteriors.
/// </summary>
public static class RagSpaceMode
{
    public static async Task Run(ModeContext ctx)
    {
        Console.WriteLine("=== NivaraChat - RAG Space Inspector (SpaceOps AI Functions) ===\n");

        if (!ctx.UseOllama)
        {
            Console.Error.WriteLine("Error: --rag-space requires --ollama (the LLM orchestrates SpaceOps tools via function calling).");
            Environment.Exit(1);
            return;
        }

        if (string.Equals(ctx.Store, "inmemory", StringComparison.OrdinalIgnoreCase))
        {
            Console.Error.WriteLine("Error: --rag-space requires the frame store (--store frame). SpaceOps tools operate on the indexed NivaraFrame; --store inmemory is not supported.");
            Environment.Exit(1);
            return;
        }

        using var index = await RagIndex.BuildAsync(ctx);
        if (index is null) return;

        if (!index.UseFrame || index.Frame is null)
        {
            Console.Error.WriteLine("Error: --rag-space requires a frame-backed index. Rebuild without --store inmemory.");
            Environment.Exit(1);
            return;
        }

        var chatClient = LlmClientFactory.Create(ctx);
        if (chatClient == null)
        {
            Console.Error.WriteLine("Error: Unable to connect to Ollama. Check your connection and try again.");
            return;
        }
        Console.WriteLine("LLM connected.\n");

        IReadOnlyList<AIFunction> spaceTools;
        try
        {
            spaceTools = RagSpaceOpsTools.CreateAll(index, defaultTopN: Math.Max(1, ctx.TopK));
        }
        catch (Exception ex) when (ex is ArgumentException or InvalidOperationException)
        {
            Console.Error.WriteLine($"Error: {ex.Message}");
            return;
        }

        Console.WriteLine("SpaceOps tools (geometric, not posteriors):");
        foreach (var tool in spaceTools)
            Console.WriteLine($"  - {tool.Name}: {tool.Description}");
        Console.WriteLine();
        Console.WriteLine("Caveats: scores/margins/distances are geometric signals; p-value is not P(shifted); no tool output is a calibrated probability.");
        Console.WriteLine("Type a question (or 'quit' to exit):\n");

        var agent = new ChatClientAgent(chatClient,
            instructions: "You are a retrieval-space inspector for a Nivara RAG corpus. " +
                "Use the provided SpaceOps tools to answer questions about corpus geometry: in-scope membership, outlier chunks, nearest doc section routing, and population shift between groups. " +
                "Always call a relevant tool before making a claim. " +
                "Report results clearly and repeat caveats when relevant: geometric/not a posterior, and p-value is not P(shifted).",
            name: "NivaraSpaceInspector",
            tools: [.. spaceTools]);

        async Task RunQuery(string query)
        {
            var prompt = "Inspect the indexed RAG corpus using the available SpaceOps tools and answer this question: " + query;
            var run = await InProcessExecution.RunAsync(new WorkflowBuilder(agent).WithOutputFrom(agent).Build(), prompt);
            Console.WriteLine("\n--- Space Inspection ---");
            ModeHelpers.PrintAgentResults(run);
            Console.WriteLine();
        }

        if (ctx.SingleShotText != null)
        {
            await RunQuery(ctx.SingleShotText);
            return;
        }

        while (true)
        {
            Console.Write("> ");
            var input = Console.ReadLine()?.Trim();
            if (string.IsNullOrEmpty(input) || input == "quit") break;
            await RunQuery(input);
        }
    }
}
