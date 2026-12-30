using Microsoft.Extensions.AI;
using Nivara.AI;
using Microsoft.Extensions.DependencyInjection;
using Nivara;
using Nivara.AutoDiff;
using Nivara.AutoDiff.Nn;
using Nivara.AutoDiff.Nn.Functional;
using Nivara.AutoDiff.Optimizer;
using Nivara.AutoDiff.Serialization;
using Nivara.AutoDiff.Utilities;
using Nivara.Samples;
using Nivara.Samples.Chat.Helpers;
using Nivara.Samples.Chat.Shared;
using Nivara.Samples.Chat.Transformer;
using Nivara.Silk;
using System.Diagnostics;

namespace NivaraChat.Transformer;

/// <summary>
/// The <c>--tinyshakespeare</c> mode: trains a word-level batched causal
/// transformer on TinyShakespeare using Nivara AutoDiff, then serves it as an
/// <see cref="IChatClient"/> (Microsoft.Extensions.AI) wired through DI.
/// </summary>
public static class TransformerMode
{
    public static void Run(string[] args)
    {
        var options = ParseArgs(args);
        if (options.ShowHelp)
        {
            PrintHelp();
            return;
        }

        Execute(options);
    }

    /// <summary>
    /// Interactive-menu entry point: asks for the key options, defaulting every
    /// answer so an unfamiliar user can just press Enter.
    /// </summary>
    public static void RunInteractive()
    {
        Console.WriteLine("\n=== TinyShakespeare — batched transformer as IChatClient ===\n");

        Console.Write("Load a saved model? (path, blank = train a new one): ");
        var loadInput = Console.ReadLine()?.Trim();
        string? loadPath = string.IsNullOrEmpty(loadInput) ? null : loadInput;

        Console.Write("Vocab size? (blank = 8000; 1200 = ~3x faster smoke run): ");
        var vocabInput = Console.ReadLine()?.Trim();
        int vocabSize = string.IsNullOrEmpty(vocabInput) ? 8000 : int.Parse(vocabInput);

        Console.Write("Prompt? (blank = \"ROMEO:\"): ");
        var prompt = Console.ReadLine()?.Trim();
        if (string.IsNullOrEmpty(prompt)) prompt = "ROMEO:";

        Console.WriteLine();
        Execute(new TransformerOptions
        {
            LoadPath = loadPath,
            MaxVocabSize = vocabSize,
            Prompt = prompt,
        });
    }

    static TransformerOptions ParseArgs(string[] args)
    {
        ValidateArgs(args);

        var options = new TransformerOptions();
        options.NEmbd = SampleArgs.GetInt(args, "--n-embd", options.NEmbd);
        options.NLayer = SampleArgs.GetInt(args, "--n-layer", options.NLayer);
        options.BlockSize = SampleArgs.GetInt(args, "--block-size", options.BlockSize);
        options.NHead = SampleArgs.GetInt(args, "--n-head", options.NHead);
        options.Epochs = SampleArgs.GetInt(args, "--epochs", options.Epochs);
        options.BatchSize = SampleArgs.GetInt(args, "--batch-size", options.BatchSize);
        options.MaxBatch = SampleArgs.GetInt(args, "--max-batch", options.MaxBatch);
        options.MaxSeq = SampleArgs.GetInt(args, "--max-seq", options.MaxSeq);
        options.LearningRate = SampleArgs.GetDouble(args, "--lr", options.LearningRate);
        options.Beta1 = SampleArgs.GetDouble(args, "--beta1", options.Beta1);
        options.Beta2 = SampleArgs.GetDouble(args, "--beta2", options.Beta2);
        options.MaxVocabSize = SampleArgs.GetInt(args, "--vocab-size", options.MaxVocabSize);
        options.RngSeed = SampleArgs.GetInt(args, "--seed", options.RngSeed);
        options.Temperature = SampleArgs.GetFloat(args, "--temperature", options.Temperature);
        options.TopP = SampleArgs.GetFloat(args, "--top-p", options.TopP);
        options.MaxNewTokens = SampleArgs.GetInt(args, "--max-new-tokens", options.MaxNewTokens);
        options.SampleCount = SampleArgs.GetInt(args, "--samples", options.SampleCount);
        options.DataPath = SampleArgs.Get(args, "--data") ?? options.DataPath;
        options.Prompt = SampleArgs.Get(args, "--prompt") ?? options.Prompt;
        options.Text = SampleArgs.Get(args, "--text") ?? options.Text;
        options.SavePath = SampleArgs.Get(args, "--save") ?? options.SavePath;
        options.LoadPath = SampleArgs.Get(args, "--load") ?? options.LoadPath;
        if (SampleArgs.HasFlag(args, "--no-di-demo")) options.ShowDiDemo = false;
        if (SampleArgs.HasFlag(args, "--kv-cache")) options.UseKvCache = true;
        if (SampleArgs.HasFlag(args, "--no-kv-cache")) options.UseKvCache = false;
        if (SampleArgs.HasFlag(args, "--silk")) options.UseSilk = true;
        if (SampleArgs.HasFlag(args, "--help") || SampleArgs.HasFlag(args, "-h")) options.ShowHelp = true;
        return options;
    }

    static void ValidateArgs(string[] args)
    {
        var valueFlags = new HashSet<string>(StringComparer.OrdinalIgnoreCase)
        {
            "--n-embd", "--n-layer", "--block-size", "--n-head", "--epochs", "--batch-size", "--max-batch", "--max-seq",
            "--lr", "--beta1", "--beta2", "--vocab-size", "--seed", "--temperature", "--top-p", "--max-new-tokens",
            "--samples", "--data", "--prompt", "--text", "--save", "--load"
        };
        var boolFlags = new HashSet<string>(StringComparer.OrdinalIgnoreCase)
        {
            "--no-di-demo", "--kv-cache", "--no-kv-cache", "--silk", "--help", "-h"
        };

        for (int i = 0; i < args.Length; i++)
        {
            var token = args[i];
            if (!token.StartsWith("-", StringComparison.Ordinal))
            {
                Console.Error.WriteLine($"Error: unexpected argument '{token}' for --tinyshakespeare.");
                Environment.Exit(1);
            }

            if (boolFlags.Contains(token))
                continue;

            if (valueFlags.Contains(token))
            {
                if (i + 1 >= args.Length || args[i + 1].StartsWith("-", StringComparison.Ordinal))
                {
                    Console.Error.WriteLine($"Error: missing value for {token}.");
                    Environment.Exit(1);
                }

                i++;
                continue;
            }

            Console.Error.WriteLine($"Error: unknown option '{token}' for --tinyshakespeare.");
            Environment.Exit(1);
        }
    }

    static void Execute(TransformerOptions options)
    {
        TextTokenizer? tokenizer = TryLoadTokenizer(options.LoadPath);
        List<string>? docs = null;

        if (tokenizer == null)
        {
            Console.Write("Loading TinyShakespeare corpus... ");
            string corpusPath = TinyShakespeare.Load(options.DataPath);
            Console.WriteLine(corpusPath);
            docs = TinyShakespeare.ReadDocuments(corpusPath);
            Console.WriteLine($"documents: {docs.Count}");

            tokenizer = TextTokenizer.FromDocuments(docs, options.MaxVocabSize);
            Console.WriteLine($"tokenizer: vocab {tokenizer.VocabSize} (pad {tokenizer.PadToken}, unk {tokenizer.UnkToken}, bos {tokenizer.BosToken}, eos {tokenizer.EosToken})");
        }

        using var model = new BatchedTransformer<float>(
            tokenizer.VocabSize, options.NEmbd, options.NLayer, options.NHead, options.BlockSize);

        if (!string.IsNullOrWhiteSpace(options.LoadPath))
        {
            ModelSerializer.Load(model, options.LoadPath);
            Console.WriteLine($"Loaded model: {options.LoadPath}");
        }
        else
        {
            int totalParams = 0;
            foreach (var p in model.GetParameters().Values)
                totalParams += p.Length;
            Console.WriteLine($"model: {options.NLayer}L x {options.NEmbd}D, {options.NHead} heads, block={options.BlockSize}");
            Console.WriteLine($"params: {totalParams}");

            if (options.UseSilk)
                TrainSilk(model, tokenizer, docs!, options);
            else
                Train(model, tokenizer, docs!, options);
        }

        if (!string.IsNullOrWhiteSpace(options.SavePath))
        {
            ModelSerializer.Save(model, options.SavePath);
            Console.WriteLine($"Saved model: {options.SavePath}");
            string tokenizerPath = Path.ChangeExtension(options.SavePath, ".tokenizer.json");
            tokenizer.Save(tokenizerPath);
            Console.WriteLine($"Saved tokenizer: {tokenizerPath}");
        }

        BackendMatrixPrinter.Print(new BackendMatrix(
            new ComponentBackend("embeddings", "not used", "n/a"),
            new ComponentBackend("llm", options.UseSilk ? "Silk (OpenCL)" : "CPU", "F32"),
            [],
            new ComponentBackend("laya-encoder", "not used", "n/a"),
            new ComponentBackend("laya-head-training", "not used", "n/a")));
        if (options.UseSilk)
        {
            RunSilkChat(model, tokenizer, options);
        }
        else
        {
            RunSamples(model, tokenizer, options.Prompt ?? "ROMEO:", options);

            if (options.ShowDiDemo)
            {
                RunDiDemo(model, tokenizer, options.Prompt ?? "ROMEO:", options);
            }
        }
    }

    static TextTokenizer? TryLoadTokenizer(string? loadPath)
    {
        if (string.IsNullOrWhiteSpace(loadPath))
            return null;

        string tokenizerPath = Path.ChangeExtension(loadPath, ".tokenizer.json");
        if (!File.Exists(tokenizerPath))
            return null;

        var loaded = TextTokenizer.Load(tokenizerPath);
        Console.WriteLine($"Loaded tokenizer: {tokenizerPath} (vocab {loaded.VocabSize})");
        return loaded;
    }

    static void Train(BatchedTransformer<float> model, TextTokenizer tokenizer, List<string> docs, TransformerOptions options)
    {
        Console.WriteLine("tokenizing...");
        var allTokens = new List<int>();
        foreach (var doc in docs)
        {
            var tokens = tokenizer.Encode(doc, addBosEos: false);
            allTokens.AddRange(tokens);
            allTokens.Add(tokenizer.EosToken);
        }
        int nTokens = allTokens.Count;
        Console.WriteLine($"tokens: {nTokens}");

        int nBatches = Math.Max(1, (nTokens - 1) / (options.BatchSize * options.BlockSize));
        Console.WriteLine($"batches/epoch: {nBatches}");

        var lossFn = new CrossEntropyLoss<float>();
        var optimizer = new Adam<float>((float)options.LearningRate, options.Beta1, options.Beta2);
        optimizer.AddParameterGroup(model.GetParameters().Values);

        var rng = new Random(options.RngSeed);
        var sw = Stopwatch.StartNew();

        for (int epoch = 1; epoch <= options.Epochs; epoch++)
        {
            double epochLoss = 0;
            int batchCount = 0;
            var epochSw = Stopwatch.StartNew();

            for (int batchIdx = 0; batchIdx < nBatches; batchIdx++)
            {
                using var gradScope = GradientUtils.Grad();

                var inputFloats = new float[options.BatchSize * options.BlockSize];
                var targetFloats = new float[options.BatchSize * options.BlockSize];

                for (int b = 0; b < options.BatchSize; b++)
                {
                    int start = rng.Next(nTokens - options.BlockSize - 1);
                    for (int t = 0; t < options.BlockSize; t++)
                    {
                        inputFloats[b * options.BlockSize + t] = allTokens[start + t];
                        targetFloats[b * options.BlockSize + t] = allTokens[start + t + 1];
                    }
                }

                var inputCol = NivaraColumn.Create(inputFloats);
                var inputTensor = new ReverseGradTensor<float>(inputCol, requiresGrad: false);
                inputTensor.Reshape(options.BatchSize, options.BlockSize);

                var logits = model.Forward(inputTensor);

                var targets = new int[options.BatchSize * options.BlockSize];
                for (int i = 0; i < targets.Length; i++)
                    targets[i] = (int)targetFloats[i];

                var loss = lossFn.Forward(logits, targets);

                float lossVal = float.CreateChecked(loss[0]);
                if (float.IsNaN(lossVal) || float.IsInfinity(lossVal))
                {
                    Console.WriteLine($"  NaN at epoch {epoch} batch {batchIdx}! loss={lossVal}");
                    break;
                }

                loss.Backward();
                optimizer.Step();
                optimizer.ZeroGrad();

                epochLoss += lossVal;
                batchCount++;
            }

            epochSw.Stop();

            double avgLoss = batchCount > 0 ? epochLoss / batchCount : 0;
            double tokPerSec = (double)batchCount * options.BatchSize * options.BlockSize / epochSw.Elapsed.TotalSeconds;
            Console.WriteLine($"epoch {epoch}/{options.Epochs} | loss {avgLoss:F4} | {epochSw.Elapsed.TotalSeconds:F1}s | {tokPerSec:F0} tok/s");
        }

        sw.Stop();
        Console.WriteLine($"\ntime: {sw.Elapsed.TotalSeconds:F2}s");
    }

    static void TrainSilk(BatchedTransformer<float> model, TextTokenizer tokenizer, List<string> docs, TransformerOptions options)
    {
        Console.WriteLine("tokenizing...");
        var allTokens = new List<int>();
        foreach (var doc in docs)
        {
            var tokens = tokenizer.Encode(doc, addBosEos: false);
            allTokens.AddRange(tokens);
            allTokens.Add(tokenizer.EosToken);
        }
        int nTokens = allTokens.Count;
        Console.WriteLine($"tokens: {nTokens}");

        var config = new TinyShakespeareConfig
        {
            HiddenSize = options.NEmbd,
            NumHiddenLayers = options.NLayer,
            NumAttentionHeads = options.NHead,
            VocabSize = tokenizer.VocabSize,
            MaxSeqLen = options.BlockSize,
        };

        using var runtime = new SilkRuntime();
        var weights = model.ToSilkWeights();
        int maxBatch = options.MaxBatch > 0 ? options.MaxBatch : options.BatchSize;
        int maxSeq = options.MaxSeq > 0 ? options.MaxSeq : options.BlockSize;
        using var trainer = new SilkTinyShakespeareTrainer(runtime, config, weights, maxBatch: maxBatch, maxSeqLen: maxSeq);
        Console.WriteLine($"  Device: {trainer.DeviceDescription}");

        int nBatches = Math.Max(1, (nTokens - 1) / (options.BatchSize * options.BlockSize));
        Console.WriteLine($"batches/epoch: {nBatches}");

        var sw = Stopwatch.StartNew();
        for (int epoch = 1; epoch <= options.Epochs; epoch++)
        {
            var epochSw = Stopwatch.StartNew();
            float avgLoss = trainer.Train(
                allTokens.ToArray(),
                1,
                options.BatchSize,
                options.BlockSize,
                (float)options.LearningRate,
                (float)options.Beta1,
                (float)options.Beta2,
                options.RngSeed + epoch);
            epochSw.Stop();
            Console.WriteLine($"epoch {epoch}/{options.Epochs} | loss {avgLoss:F4} | {epochSw.Elapsed.TotalSeconds:F1}s");
        }
        sw.Stop();

        var exported = trainer.ExportCheckpoint();
        model.LoadFromSilkWeights(exported);
        Console.WriteLine($"\ntime: {sw.Elapsed.TotalSeconds:F2}s");
    }

    static void RunSilk(BatchedTransformer<float> model, TextTokenizer tokenizer, TransformerOptions options)
    {
        var config = new TinyShakespeareConfig
        {
            HiddenSize = options.NEmbd,
            NumHiddenLayers = options.NLayer,
            NumAttentionHeads = options.NHead,
            VocabSize = tokenizer.VocabSize,
            MaxSeqLen = options.BlockSize,
        };

        var weights = model.ToSilkWeights();
        using var session = SilkTinyShakespeareSession.Open(config, weights);
        Console.WriteLine($"  Device:    {session.DeviceDescription}");

        string prompt = options.Prompt ?? "ROMEO:";

        var promptTokens = tokenizer.Encode(prompt, addBosEos: true);
        var ids = new List<int>(promptTokens);

        var rng = new Random(1234);
        bool greedy = options.Temperature <= 0f;
        float temperature = greedy ? 0f : options.Temperature;
        float topP = options.TopP;

        var sw = Stopwatch.StartNew();
        var sb = new System.Text.StringBuilder();
        int generated = 0;

        lock (rng)
        {
            if (options.UseKvCache)
                session.ResetCache();

            float[]? logits = options.UseKvCache
                ? session.ForwardPrefill(ids.Take(Math.Min(ids.Count, model.MaxSeqLen)).ToArray())
                : null;
            int position = Math.Min(ids.Count, model.MaxSeqLen);

            if (options.UseKvCache && ids.Count > model.MaxSeqLen)
            {
                // keep tail window
                int keep = model.MaxSeqLen;
                var window = ids.GetRange(ids.Count - keep, keep);
                session.ResetCache();
                logits = session.ForwardPrefill(window.ToArray());
                ids = new List<int>(window);
                position = window.Count;
            }

            while (generated < options.MaxNewTokens)
            {
                int next;
                if (options.UseKvCache && logits is not null)
                {
                    int vocab = tokenizer.VocabSize;
                    next = TokenSampling.Sample(logits.AsSpan(), vocab, greedy ? 0f : temperature, greedy ? 1f : topP, rng);
                }
                else
                {
                    int seqLen = Math.Min(ids.Count, model.MaxSeqLen);
                    var window = ids.GetRange(ids.Count - seqLen, seqLen);
                    var full = session.ForwardPrefill(window.ToArray());
                    int vocab = tokenizer.VocabSize;
                    int offset = full.Length - vocab;
                    var span = offset >= 0 && full.Length >= offset + vocab
                        ? full.AsSpan(offset, vocab)
                        : full.AsSpan(0, Math.Min(vocab, full.Length));
                    next = TokenSampling.Sample(span, vocab, greedy ? 0f : temperature, greedy ? 1f : topP, rng);
                }

                if (next == tokenizer.EosToken)
                    break;

                ids.Add(next);
                sb.Append(tokenizer.Decode([next]));
                generated++;

                if (options.UseKvCache)
                {
                    if (position >= model.MaxSeqLen)
                    {
                        int keep = model.MaxSeqLen - 1;
                        var w = ids.GetRange(ids.Count - 1 - keep, keep);
                        session.ResetCache();
                        session.ForwardPrefill(w.ToArray());
                        position = keep;
                    }
                    logits = session.ForwardCached(next, position++);
                }
            }
        }

        sw.Stop();
        Console.WriteLine($"\n{sb}");
        Console.WriteLine($"\n[generated {generated} tokens in {sw.ElapsedMilliseconds} ms]");
    }

    static void RunSilkChat(BatchedTransformer<float> model, TextTokenizer tokenizer, TransformerOptions options)
    {
        var config = new TinyShakespeareConfig
        {
            HiddenSize = options.NEmbd,
            NumHiddenLayers = options.NLayer,
            NumAttentionHeads = options.NHead,
            VocabSize = tokenizer.VocabSize,
            MaxSeqLen = options.BlockSize,
        };

        var weights = model.ToSilkWeights();
        using var session = SilkTinyShakespeareSession.Open(config, weights);
        Console.WriteLine($"  Device:    {session.DeviceDescription}");

        using var client = new SilkBatchedChatClient(
            session,
            tokenizer,
            model.MaxSeqLen,
            maxNewTokens: options.MaxNewTokens,
            temperature: options.Temperature,
            topP: options.TopP,
            seed: options.RngSeed,
            useKvCache: options.UseKvCache);

        if (!string.IsNullOrEmpty(options.Text))
        {
            RunSingleTurn(client, options.Text!);
            return;
        }

        string prompt = options.Prompt ?? "ROMEO:";

        Console.WriteLine($"\n--- samples (prompt: {prompt}) ---");
        for (int i = 0; i < options.SampleCount; i++)
        {
            var response = client.GetResponseAsync([new ChatMessage(ChatRole.User, prompt)])
                .GetAwaiter().GetResult();
            Console.WriteLine($"\nsample {i}: {response.Text?.Trim()}");
        }

        if (options.ShowDiDemo)
        {
            RunDiDemoSilk(session, tokenizer, model.MaxSeqLen, prompt, options);
        }
    }

    static void RunSingleTurn(IChatClient client, string text)
    {
        Console.WriteLine($"\nYou: {text}");
        Console.Write("TinyShakespeare: ");
        var sw = Stopwatch.StartNew();
        int tokens = 0;
        var enumerator = client.GetStreamingResponseAsync([new ChatMessage(ChatRole.User, text)]).GetAsyncEnumerator();
        try
        {
            while (enumerator.MoveNextAsync().GetAwaiter().GetResult())
            {
                var update = enumerator.Current;
                if (update.Text is not null)
                {
                    Console.Write(update.Text);
                    tokens++;
                }
            }
        }
        finally
        {
            enumerator.DisposeAsync().GetAwaiter().GetResult();
        }
        sw.Stop();
        Console.WriteLine($"\n\n[streamed {tokens} tokens in {sw.ElapsedMilliseconds} ms]\n");
    }

    static void RunDiDemoSilk(SilkTinyShakespeareSession session, TextTokenizer tokenizer, int maxSeqLen, string prompt, TransformerOptions options)
    {
        Console.WriteLine("\n--- DI demo (IChatClient via Microsoft.Extensions.AI) ---");
        var services = new ServiceCollection();
        services.AddChatClient(sp => new SilkBatchedChatClient(
            session,
            tokenizer,
            maxSeqLen,
            options.MaxNewTokens,
            options.Temperature,
            options.TopP,
            options.RngSeed,
            options.UseKvCache));

        using var provider = services.BuildServiceProvider();
        using var client = provider.GetRequiredService<IChatClient>();

        var response = client.GetResponseAsync([new ChatMessage(ChatRole.User, prompt)])
            .GetAwaiter().GetResult();
        Console.WriteLine($"reply: {response.Text?.Trim()}");
    }

    static void RunSamples(BatchedTransformer<float> model, TextTokenizer tokenizer,
        string prompt, TransformerOptions options)
    {
        Console.WriteLine($"\n--- samples (prompt: {prompt}) ---");
        using var client = new BatchedChatClient(model, tokenizer, options.Temperature, options.MaxNewTokens, options.TopP, options.UseKvCache);

        for (int i = 0; i < options.SampleCount; i++)
        {
            var response = client.GetResponseAsync([new ChatMessage(ChatRole.User, prompt)])
                .GetAwaiter().GetResult();
            Console.WriteLine($"\nsample {i}: {response.Text?.Trim()}");
        }
    }

    static void RunDiDemo(BatchedTransformer<float> model, TextTokenizer tokenizer,
        string prompt, TransformerOptions options)
    {
        Console.WriteLine("\n--- DI demo (IChatClient via Microsoft.Extensions.AI) ---");
        var services = new ServiceCollection();
        services.AddSingleton(model);
        services.AddSingleton(tokenizer);
        services.AddChatClient(sp => new BatchedChatClient(
            sp.GetRequiredService<BatchedTransformer<float>>(),
            sp.GetRequiredService<TextTokenizer>(),
            options.Temperature,
            options.MaxNewTokens,
            options.TopP,
            options.UseKvCache));

        using var provider = services.BuildServiceProvider();
        using var client = provider.GetRequiredService<IChatClient>();

        var response = client.GetResponseAsync([new ChatMessage(ChatRole.User, prompt)])
            .GetAwaiter().GetResult();
        Console.WriteLine($"reply: {response.Text?.Trim()}");
    }

    static void PrintHelp()
    {
        Console.WriteLine("""
NivaraChat --tinyshakespeare — Word-level batched Transformer chat mode

Trains a causal transformer with batched multi-head attention on TinyShakespeare,
then exposes it as an IChatClient (Microsoft.Extensions.AI) wired through DI.

Options:
  --n-embd <int>          Embedding dimension (default: 96)
  --n-layer <int>         Number of transformer layers (default: 2)
  --block-size <int>      Context window / max sequence length (default: 64)
  --n-head <int>          Number of attention heads (default: 4)
  --epochs <int>          Training epochs (default: 20)
  --batch-size <int>      Batch size (default: 32)
  --max-batch <int>       Cap for device activation buffers: max batch (default: --batch-size)
  --max-seq <int>         Cap for device activation buffers: max seq len (default: --block-size)
  --lr <float>            Learning rate (default: 3e-3)
  --beta1 <float>         Adam beta1 (default: 0.9)
  --beta2 <float>         Adam beta2 (default: 0.95)
  --vocab-size <int>      Max word-vocab size (default: 8000)
  --temperature <float>   Sampling temperature (default: 0.8)
  --top-p <float>         Nucleus (top-p) cutoff for sampling (default: 1.0)
  --max-new-tokens <int>  Max tokens per generated reply (default: 96)
  --samples <int>         Number of generated samples (default: 5)
  --seed <int>            RNG seed (default: 42)
  --data <path>           Corpus path (default: samples/data/tinyshakespeare.txt, downloaded on first use)
  --prompt <text>         Chat with the model using this user prompt
  --save <path>           Save trained model to JSON
  --load <path>           Load model from JSON (pass the same --n-embd/--n-layer/
                          --block-size/--n-head/--vocab-size used at save time;
                          the matching <path>.tokenizer.json is loaded too)
  --no-di-demo            Skip the DI + IChatClient demo at the end
  --kv-cache              Use the KV cache for faster generation (default)
  --no-kv-cache           Re-run the full forward per token (no cache)
  --silk                  Use the Silk/OpenCL backend: trains on device (f32 only) and generates (default: off)
  --help, -h              Show this help
""");
    }

    sealed class TransformerOptions
    {
        public int NEmbd = 96;
        public int NLayer = 2;
        public int BlockSize = 64;
        public int NHead = 4;
        public int Epochs = 20;
        public int BatchSize = 32;
        public int MaxBatch = 0;
        public int MaxSeq = 0;
        public double LearningRate = 3e-3;
        public double Beta1 = 0.9;
        public double Beta2 = 0.95;
        public int RngSeed = 42;
        public int MaxVocabSize = 8000;
        public int MaxNewTokens = 96;
        public float Temperature = 0.8f;
        public float TopP = 1.0f;
        public int SampleCount = 5;
        public string? SavePath = null;
        public string? LoadPath = null;
        public string? DataPath = null;
        public string? Prompt = null;
        public string? Text = null;
        public bool ShowDiDemo = true;
        public bool UseKvCache = true;
        public bool UseSilk = false;
        public bool ShowHelp = false;
    }
}
