using Nivara.Samples;
using Nivara.Samples.Chat.Modes;
using NivaraChat.Modes;
using NivaraChat.Qwen;
using NivaraChat.SmolLM;
using NivaraChat.Transformer;

const string DefaultOllamaUrl = "http://localhost:11434";
const string DefaultModel = "llama3.2";
const string ModelsDir = "samples/data/nivarachat";

var modelsDir = Path.Combine(ModeHelpers.GetRepoRoot(), ModelsDir);

if (args.Length > 0)
{
    var mode = args[0];
    if (mode.Equals("--help", StringComparison.OrdinalIgnoreCase) || mode.Equals("-h", StringComparison.OrdinalIgnoreCase))
    {
        PrintUsage();
        return;
    }

    if (mode.Equals("matrix", StringComparison.OrdinalIgnoreCase))
    {
        Console.Write(NivaraChat.SupportMatrix.RenderMarkdown());
        return;
    }

    NivaraChat.NivaraChatCli.ValidateOrExit(args);

    // Delegated sub-CLIs own their argument parsing/validation.
    switch (mode)
    {
        case "--tinyshakespeare":
            TransformerMode.Run(args.Skip(1).ToArray());
            return;
        case "--smollm":
            await SmollmMode.Run(args.Skip(1).ToArray());
            return;
        case "--qwen":
            await QwenMode.Run(args.Skip(1).ToArray());
            return;
        case "--chat":
            await ChatMode.Run(args.Skip(1).ToArray());
            return;
    }

    var ollamaUrl = DefaultOllamaUrl;
    var modelName = DefaultModel;
    string? workflowText = null;
    bool useOllama = false;
    float confidenceThreshold = 0.8f;
    string? docsDir = null;
    int topK = 3;
    bool useSilk = false;
    string? apiKey = null;
    string? aclGroup = null;
    bool roundTrip = false;
    string store = "frame";
    string? index = null;
    bool rebuild = false;
    bool noCache = false;
    int batchSize = 32;
    int chunkSize = 500;
    bool explore = false;
    string? reportPath = null;
    string? weights = null;
    string? weightsFile = null;
    string? fold = null;
    bool offline = false;
    int runs = 3;
    double temperature = 0.2;
    bool gradeAll = false;
    bool verbose = false;
    string? queries = null;
    string? labels = null;
    int epochs = 200;
    float learningRate = 0.05f;
    float weightDecay = 0.01f;
    int patience = 20;
    string? gate = null;
    string? loss = null;
    int candidates = 0;
    int seed = 42;
    int trainQueries = 0;
    int? evalK = null;
    string? baselinePath = null;
    int maxQueries = 0;
    int maxExamples = 0;
    string? headWeights = null;
    int headEpochs = 0;
    float headLearningRate = 0f;
    int updateBatch = 0;
    bool resume = false;
    bool noPersist = false;
    string? regenerate = null;
    bool force = false;
    // --ollama is a flag with an optional URL value (next token only when not another flag).
    for (int i = 1; i < args.Length; i++)
    {
        if (args[i].Equals("--ollama", StringComparison.OrdinalIgnoreCase))
        {
            useOllama = true;
            if (i + 1 < args.Length && !args[i + 1].StartsWith('-'))
                ollamaUrl = args[i + 1];
        }
    }

    modelName = SampleArgs.Get(args, "--model") ?? modelName;
    apiKey = SampleArgs.Get(args, "--api-key") ?? apiKey;
    workflowText = SampleArgs.Get(args, "--text") ?? workflowText;
    confidenceThreshold = SampleArgs.GetFloat(args, "--threshold", confidenceThreshold);
    docsDir = SampleArgs.Get(args, "--docs-dir") ?? docsDir;
    topK = SampleArgs.GetInt(args, "--top-k", topK);
    useSilk = SampleArgs.HasFlag(args, "--silk");
    aclGroup = SampleArgs.Get(args, "--acl-group") ?? aclGroup;
    roundTrip = SampleArgs.HasFlag(args, "--roundtrip");
    store = SampleArgs.Get(args, "--store") ?? store;
    index = SampleArgs.Get(args, "--index") ?? index;
    rebuild = SampleArgs.HasFlag(args, "--rebuild");
    noCache = SampleArgs.HasFlag(args, "--no-cache");
    batchSize = SampleArgs.GetInt(args, "--batch-size", batchSize);
    chunkSize = SampleArgs.GetInt(args, "--chunk-size", chunkSize);
    explore = SampleArgs.HasFlag(args, "--explore");
    reportPath = SampleArgs.Get(args, "--report") ?? reportPath;
    weightsFile = SampleArgs.Get(args, "--weights-file") ?? weightsFile;
    weights = SampleArgs.Get(args, "--weights") ?? weights;
    fold = SampleArgs.Get(args, "--fold") ?? fold;
    offline = SampleArgs.HasFlag(args, "--offline");
    runs = SampleArgs.GetInt(args, "--runs", runs);
    temperature = SampleArgs.GetDouble(args, "--temperature", temperature);
    gradeAll = SampleArgs.HasFlag(args, "--grade-all");
    verbose = SampleArgs.HasFlag(args, "--verbose");
    queries = SampleArgs.Get(args, "--queries") ?? queries;
    labels = SampleArgs.Get(args, "--labels") ?? labels;
    epochs = SampleArgs.GetInt(args, "--epochs", epochs);
    learningRate = SampleArgs.GetFloat(args, "--lr", learningRate);
    weightDecay = SampleArgs.GetFloat(args, "--weight-decay", weightDecay);
    patience = SampleArgs.GetInt(args, "--patience", patience);
    gate = SampleArgs.Get(args, "--gate") ?? gate;
    loss = SampleArgs.Get(args, "--loss") ?? loss;
    candidates = SampleArgs.GetInt(args, "--candidates", candidates);
    seed = SampleArgs.GetInt(args, "--seed", seed);
    trainQueries = SampleArgs.GetInt(args, "--train-queries", trainQueries);
    evalK = SampleArgs.GetInt(args, "--k", evalK ?? -1) is int k && k >= 0 ? k : evalK;
    baselinePath = SampleArgs.Get(args, "--baseline") ?? baselinePath;
    regenerate = SampleArgs.Get(args, "--regenerate") ?? regenerate;
    force = SampleArgs.HasFlag(args, "--force");
    maxQueries = SampleArgs.GetInt(args, "--max-queries", maxQueries);
    maxExamples = SampleArgs.GetInt(args, "--max-examples", maxExamples);
    headWeights = SampleArgs.Get(args, "--head-weights") ?? headWeights;
    headEpochs = SampleArgs.GetInt(args, "--head-epochs", headEpochs);
    headLearningRate = SampleArgs.GetFloat(args, "--head-lr", headLearningRate);
    updateBatch = SampleArgs.GetInt(args, "--update-batch", updateBatch);
    resume = SampleArgs.HasFlag(args, "--resume");
    noPersist = SampleArgs.HasFlag(args, "--no-persist");

    var ctx = new ModeContext(modelsDir, ollamaUrl, modelName, useOllama, workflowText, confidenceThreshold, docsDir, topK, useSilk, aclGroup, roundTrip, store, index, rebuild, noCache, batchSize, chunkSize, explore, reportPath, weights, offline, runs, temperature, gradeAll, verbose, queries)
    {
        WeightsFile = weightsFile,
        Fold = fold,
        Labels = labels,
        Epochs = epochs,
        LearningRate = learningRate,
        WeightDecay = weightDecay,
        Patience = patience,
        Gate = gate,
        Loss = loss,
        Candidates = candidates,
        Seed = seed,
        TrainQueries = trainQueries,
        EvalK = evalK,
        BaselinePath = baselinePath,
        Regenerate = regenerate,
        Force = force,
        MaxQueries = maxQueries,
        MaxExamples = maxExamples,
        HeadWeights = headWeights,
        HeadEpochs = headEpochs,
        HeadLearningRate = headLearningRate,
        UpdateBatch = updateBatch,
        Resume = resume,
        NoPersist = noPersist,
        ApiKeyEnvVar = apiKey
    };
    switch (mode)
    {
        case "--train":
            TrainingMode.RunTrain(ctx, fromCli: true);
            break;
        case "--workflow":
            await WorkflowMode.Run(ctx);
            break;
        case "--interactive":
            await AgentsMode.Run(ctx with { SingleShotText = null });
            break;
        case "--agents":
            await AgentsMode.Run(ctx);
            break;
        case "--handoff":
            await HandoffMode.Run(ctx);
            break;
        case "--tools":
            await ToolsMode.Run(ctx);
            break;
        case "--critic":
            await CriticMode.Run(ctx);
            break;
        case "--embed":
            EmbeddingMode.Run(ctx);
            break;
        case "--rag":
            await RagMode.Run(ctx);
            break;
        case "--rag-adaptive":
            await RagAdaptiveMode.Run(ctx);
            break;
        case "--rag-adaptive-eval":
            await RagAdaptiveEvalMode.Run(ctx);
            break;
        case "--rag-agent":
            await RagAgentMode.Run(ctx);
            break;
        case "--rag-multiview":
            await RagMultiViewMode.Run(ctx);
            break;
        case "--rag-eval":
            await RagEvalMode.Run(ctx);
            break;
        case "--rag-learn":
            await RagLearnMode.Run(ctx);
            break;
        case "--rag-space":
            await RagSpaceMode.Run(ctx);
            break;
        case "--intent-train":
            TrainingMode.RunIntentTrain(ctx, fromCli: true);
            break;
        case "--intent":
            await IntentMode.Run(ctx);
            break;
        case "--online-learning":
            await OnlineLearningMode.Run(ctx);
            break;
        default:
            PrintUsage();
            break;
    }
}
else
{
    await RunInteractiveMenu(modelsDir);
}

async Task RunInteractiveMenu(string modelsDir)
{
    while (true)
    {
        var choice = ShowMainMenu();

        switch (choice)
        {
            case "1":
                TrainingMode.RunTrain(new ModeContext(modelsDir, DefaultOllamaUrl, DefaultModel, false, null, 0.8f, null, 3), fromCli: false);
                Console.WriteLine();
                break;
            case "2":
                var (useOllama2, url2, model2) = AskOllama();
                await WorkflowMode.Run(new ModeContext(modelsDir, url2, model2, useOllama2, null, 0.8f, null, 3));
                Console.WriteLine();
                break;
            case "3":
                var (useOllama3, url3, model3) = AskOllama();
                await AgentsMode.Run(new ModeContext(modelsDir, url3, model3, useOllama3, null, 0.8f, null, 3));
                Console.WriteLine();
                break;
            case "4":
                TransformerMode.RunInteractive();
                Console.WriteLine();
                break;
            case "5":
                await SmollmMode.RunInteractive();
                Console.WriteLine();
                break;
            case "6":
                await QwenMode.Run(new[] { "chat" });
                Console.WriteLine();
                break;
            case "7":
                await QwenMode.Run(new[] { "worklog" });
                Console.WriteLine();
                break;
            case "q":
                return;
        }
    }
}

string ShowMainMenu()
{
    Console.WriteLine("=== NivaraChat ===\n");
    Console.WriteLine("Select a mode:");
    Console.WriteLine("  1. Training    - Train sentiment, entity, and validator models");
    Console.WriteLine("  2. Workflow    - Run the Agent Framework workflow pipeline");
    Console.WriteLine("  3. Agents      - Run the agents pipeline with live chat");
    Console.WriteLine("  4. TinyShakespeare - Train/serve a batched transformer as IChatClient");
    Console.WriteLine("  5. SmolLM        - Serve the pretrained SmolLM-135M-Instruct causal LM as IChatClient");
    Console.WriteLine("  6. Qwen          - Serve Qwen2.5-0.5B-Instruct as IChatClient (--adapter optional)");
    Console.WriteLine("  7. Worklog LoRA  - Committed worklog adapter: base vs adapted LogTime tool calls");
    Console.WriteLine("  q. Quit\n");
    Console.Write("> ");
    return Console.ReadLine()?.Trim().ToLower() ?? "";
}

(bool useOllama, string url, string model) AskOllama()
{
    Console.Write("\nUse Ollama for LLM enrichment? (y/n, default: n): ");
    var answer = Console.ReadLine()?.Trim().ToLower();
    if (answer == "y" || answer == "yes")
    {
        Console.WriteLine($"  Using Ollama at {DefaultOllamaUrl} with model {DefaultModel}\n");
        return (true, DefaultOllamaUrl, DefaultModel);
    }
    Console.WriteLine();
    return (false, DefaultOllamaUrl, DefaultModel);
}

void PrintUsage()
{
    Console.WriteLine("Usage: NivaraChat <mode> [options]\n");
    Console.WriteLine("Commands:");
    Console.WriteLine("  matrix               Print the canonical mode/knob support matrix (CI/contract reference)");
    Console.WriteLine("\nModes:");
    Console.WriteLine("  --train              Train sentiment, entity, and validator models");
    Console.WriteLine("  --workflow           Run the Agent Framework workflow (Ollama optional)");
    Console.WriteLine("  --interactive        Interactive mode: agents pipeline with live input");
    Console.WriteLine("  --agents             Same as --interactive, with --text for single-shot");
    Console.WriteLine("  --handoff            Confidence-based handoff: Nivara decides if LLM is needed");
    Console.WriteLine("  --tools              LLM orchestrator calls Nivara models as AIFunction tools");
    Console.WriteLine("  --critic             Writer-critic loop: LLM writes, Nivara scores, retry if poor");
    Console.WriteLine("  --embed              Embedding search: index documents, retrieve context via IEmbeddingGenerator");
    Console.WriteLine("  --rag                RAG pipeline: chunk docs, retrieve context, LLM generate answer (Ollama optional)");
    Console.WriteLine("  --rag-adaptive       Retrieval-first RAG with a Laya decision layer that accepts or rejects the retrieved chunk");
    Console.WriteLine("  --rag-adaptive-eval  End-to-end adaptive loop (#983): retrieve, decide, learn, persist, report");
    Console.WriteLine("  --rag-agent          RAG pipeline with TextSearchProvider auto-context injection (Ollama optional)");
    Console.WriteLine("  --rag-multiview      Multi-view retrieval (#914): four views per chunk, late fusion, disagreement report");
    Console.WriteLine("  --rag-learn          Differentiable retrieval (#915): learn the fusion weights and a query gate, compare on held-out queries");
    Console.WriteLine("  --rag-space          Retrieval space inspector: LLM orchestrates corpus-bound SpaceOps tools (membership/outliers/nearest/shift)");
    Console.WriteLine("  --intent-train       Train the 5-class intent classifier");
    Console.WriteLine("  --intent             Intent routing: classify input, route to specialist executor");
    Console.WriteLine("  --online-learning    Online learning: classify with LLM fallback, collect feedback, retrain");
    Console.WriteLine("  --tinyshakespeare    TinyShakespeare: train/serve a batched transformer as IChatClient (see --tinyshakespeare --help)");
    Console.WriteLine("  --smollm             SmolLM: serve the pretrained SmolLM-135M-Instruct causal LM as IChatClient (see --smollm --help)");
    Console.WriteLine("  --qwen               Qwen: native function calling with Qwen2.5-0.5B-Instruct (see --qwen --help; --adapter for LoRA demo; worklog sub-mode)");
    Console.WriteLine("  --chat               Local GGUF/HF chat (Phase 1, Silk-only): load a supported model and chat (see --chat --help)");
    Console.WriteLine("\nOptions:");
    Console.WriteLine("  --ollama <url>       Ollama endpoint (default: http://localhost:11434)");
    Console.WriteLine("  --model <name>       Model name (default: llama3.2)");
    Console.WriteLine("  --api-key <env>      Environment variable name for API Key");
    Console.WriteLine("  --text \"<message>\"   Single-shot: run pipeline on one message and exit");
    Console.WriteLine("  --threshold <float>  Confidence threshold for --handoff / --online-learning (default: 0.8)");
    Console.WriteLine("  --docs-dir <path>    Documents directory for --rag/--rag-agent (default: docs/ + README.md)");
    Console.WriteLine("  --top-k <int>        Number of chunks to retrieve for --rag/--rag-agent (default: 3)");
    Console.WriteLine("  --silk               Use Silk OpenCL backend (MiniLM embeddings; SmolLM/Qwen chat/plain/tools; domain text models + Laya decision head (F32) train/infer on Silk when --silk, inference via exported weights)");
    Console.WriteLine("  --acl-group <name>   ACL filter for --rag/--rag-agent/--rag-multiview (e.g. adr, docs, plan)");
    Console.WriteLine("  --roundtrip          Show embedding round-trip details for --rag/--rag-agent/--rag-multiview");
    Console.WriteLine("  --store <frame|inmemory>  Retrieval backend (default: frame)");
    Console.WriteLine("  --index <path>            Cache index parquet path (default: hashed under samples/data/nivara/rag_cache)");
    Console.WriteLine("  --rebuild                 Force rebuild of the cached index");
    Console.WriteLine("  --no-cache                Disable index caching");
    Console.WriteLine("  --batch-size <int>        Embedding batch size for --rag/--rag-agent ingestion (default: 32)");
    Console.WriteLine("  --chunk-size <int>        Max chunk size (chars) for RAG chunking (default: 500)");
    Console.WriteLine("  --explore                 --rag-multiview: bucket all visible chunks by view disagreement");
    Console.WriteLine("  --report <path>           --rag-multiview: write a markdown report (relative paths land under samples/data/nivarachat)");
    Console.WriteLine("  --weights <spec>          --rag-multiview: e.g. content=0.5,title=0.2,section=0.2,code=0.1");
    Console.WriteLine("  --labels <judge|fixture|auto>  --rag-learn: label source (default: judge, else fixture; auto is a leakage diagnostic)");
    Console.WriteLine("  --epochs <int>            --rag-learn: training epochs (default: 200)");
    Console.WriteLine("  --lr <float>              --rag-learn: Adam learning rate (default: 0.05)");
    Console.WriteLine("  --weight-decay <float>    --rag-learn: Adam weight decay (default: 0.01)");
    Console.WriteLine("  --patience <int>          --rag-learn: early-stopping patience on validation nDCG (default: 20)");
    Console.WriteLine("  --gate <stats|embed|none> --rag-learn: query gate features (default: stats); none skips the gated model");
    Console.WriteLine("  --loss <listwise|pairwise> --rag-learn: ranking loss (default: listwise)");
    Console.WriteLine("  --candidates <int>        --rag-learn: rows each view contributes to the pool (default: 10)");
    Console.WriteLine("  --seed <int>              --rag-learn: query-split and shuffle seed (default: 42)");
    Console.WriteLine("  --train-queries <int>     --rag-learn: cap the training split (default: all)");
    Console.WriteLine("  --k <int>                 --rag-learn: metric cut-off (default: 10)");
    Console.WriteLine("  --max-queries <int>       --rag-adaptive-eval: cap train/test queries (default: 40)");
    Console.WriteLine("  --max-examples <int>      --rag-adaptive-eval: cap training examples (default: 128)");
    Console.WriteLine("  --head-weights <path>     --rag-adaptive-eval: persisted head path");
    Console.WriteLine("  --head-epochs <int>       --rag-adaptive-eval: head training epochs per update (default: 1)");
    Console.WriteLine("  --head-lr <float>         --rag-adaptive-eval: head learning rate (default: 0.0005)");
    Console.WriteLine("  --update-batch <int>      --rag-adaptive-eval: feedback batch size (default: 32)");
    Console.WriteLine("  --resume                  --rag-adaptive-eval: load persisted head on startup");
    Console.WriteLine("  --no-persist              --rag-adaptive-eval: train in memory, do not write laya_head.json");
    Console.WriteLine("  --tinyshakespeare options: --n-embd --n-layer --block-size --n-head --epochs --batch-size --lr");
    Console.WriteLine("                        --vocab-size --temperature --top-p --max-new-tokens --samples --seed --data");
    Console.WriteLine("                        --prompt --save --load --no-di-demo --help");
    Console.WriteLine("  --smollm options:    --model-dir --text --max-new-tokens --adapter --help");
}
