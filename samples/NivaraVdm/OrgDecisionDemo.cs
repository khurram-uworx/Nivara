using Microsoft.Extensions.AI;
using Nivara.AI;
using System.Globalization;
using System.Text.Json;

static class OrgDecisionDemo
{
    const string Proposal = "launch paid api shared customer data two week deadline";
    const int Epochs = 120;
    const float LearningRate = 0.05f;
    static readonly string[] Options = ["approve", "revise", "reject"];

    public static async Task RunAsync(OutcomeStore store, int dimensions)
    {
        ArgumentNullException.ThrowIfNull(store);
        if (dimensions <= 0)
            throw new ArgumentOutOfRangeException(nameof(dimensions));

        Console.WriteLine("\n=== Organization (four learned agent heads, one reconciling head) ===");
        Console.WriteLine("Each agent trains on its own outcomes. Embeddings stay frozen. Hash is deterministic, not semantic.");
        Console.WriteLine($"proposal=\"{Proposal}\"");

        string finance = await DecideAgentAsync(store, dimensions, "finance", 11, "reject", "budget overrun");
        string engineering = await DecideAgentAsync(store, dimensions, "engineering", 12, "revise", "architecture scope");
        string security = await DecideAgentAsync(store, dimensions, "security", 13, "reject", "exposure policy");
        string commercial = await DecideAgentAsync(store, dimensions, "commercial", 14, "approve", "revenue upside");

        string composed = $"finance={finance} engineering={engineering} security={security} commercial={commercial}";
        await DecideOrgAsync(store, dimensions, composed);
    }

    static async Task<string> DecideAgentAsync(
        OutcomeStore store,
        int dimensions,
        string agent,
        int weightSeed,
        string preferred,
        string focus)
    {
        var examples = new List<LabeledExample>();
        for (int i = 0; i < 4; i++)
            examples.Add(new LabeledExample(await store.EmbedAsync($"{Proposal} {focus} {preferred}"), preferred));
        examples.Add(new LabeledExample(await store.EmbedAsync("holiday party approve"), "approve"));
        examples.Add(new LabeledExample(await store.EmbedAsync("picnic revise"), "revise"));
        examples.Add(new LabeledExample(await store.EmbedAsync("warehouse reject"), "reject"));

        return await DecideAsync(store, dimensions, agent, weightSeed, examples, Proposal, "Which action should this agent take?");
    }

    static async Task DecideOrgAsync(OutcomeStore store, int dimensions, string composed)
    {
        var examples = new List<LabeledExample>();
        await AddOrgAsync(store, examples, "finance=reject engineering=revise security=reject commercial=approve", "reject", 4);
        await AddOrgAsync(store, examples, "finance=approve engineering=approve security=approve commercial=approve", "approve", 2);
        await AddOrgAsync(store, examples, "finance=revise engineering=revise security=revise commercial=revise", "revise", 2);
        await DecideAsync(store, dimensions, "org", 15, examples, composed, "Which organizational action reconciles the agent recommendations?");
    }

    static async Task AddOrgAsync(OutcomeStore store, List<LabeledExample> examples, string text, string option, int copies)
    {
        var embedding = await store.EmbedAsync(text);
        for (int i = 0; i < copies; i++)
            examples.Add(new LabeledExample(embedding, option));
    }

    static async Task<string> DecideAsync(
        OutcomeStore store,
        int dimensions,
        string agent,
        int weightSeed,
        IReadOnlyList<LabeledExample> examples,
        string state,
        string instructions)
    {
        using var head = new VdmLinearChoiceHead(dimensions, Options, weightSeed: weightSeed, learningRate: LearningRate);
        var summary = head.Train(examples, Epochs);
        using var client = new VdmDecisionClient(store, head)
        {
            HeadId = agent,
            NearestK = 3,
            MinSupport = 1,
            Goal = "maximize"
        };
        var response = await client.GetDecisionAsync(new DecisionRequest(
        [
            new ChoiceDecisionQuestion("action", Options.Select(option => new DecisionCandidate(option, option)).ToList(), instructions)
        ])
        {
            State = JsonSerializer.SerializeToElement(state)
        });

        if (response.Answers[0] is not ChoiceDecisionAnswer choice)
            throw new InvalidOperationException($"Agent '{agent}' did not return a choice decision.");

        Console.WriteLine($"org-decision {agent}: {ChoiceHeadDemo.FormatAnswer(choice)} loss={summary.FinalLoss.ToString("F6", CultureInfo.InvariantCulture)}");
        return choice.SelectedCandidateId;
    }
}
