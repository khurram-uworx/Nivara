using Nivara.AI;
using Nivara.Samples.Inference;
using System.Diagnostics;
using TypeSafeAI;

namespace NivaraInference;

public sealed record SystemOnePhaseTimings(
    long StateTextMs,
    long StateTokenizeMs,
    long QuestionMappingMs,
    long PromptBuildMs,
    long ForwardMs,
    long EncodeMs,
    long HeadMs,
    long DecodeMs,
    long AnswerMappingMs,
    long AllocationsMs,
    long TotalMs);

public sealed class NivaraTypeSafeClient : ITypeSafeClient, IDisposable
{
    readonly string modelDir;
    readonly object gate = new();
    readonly Laya.AgentConfig agent;
    readonly ModernBertConfig encoderConfig;
    readonly Gpt2BpeTokenizer tokenizer;
    readonly LayaCalibration calibration;
    readonly ILayaGpuSession session;
    readonly Stopwatch loadSw = Stopwatch.StartNew();
    bool disposed;

    public SystemOnePhaseTimings? LastPhaseTimings { get; private set; }

    public NivaraTypeSafeClient(string modelDir, string precision = "native")
    {
        this.modelDir = modelDir;
        string path = Path.Combine(modelDir, "model.safetensors");
        if (!File.Exists(path))
            throw new FileNotFoundException($"Model file not found: {path}", path);

        agent = Laya.LoadAgentConfig(modelDir);
        encoderConfig = Laya.LoadEncoderConfig(modelDir);
        tokenizer = Laya.LoadTokenizer(modelDir);
        calibration = new LayaCalibration(agent.Temperature, agent.TemperatureByOptions);

        precision = (precision ?? "native").Trim().ToLowerInvariant();
        switch (precision)
        {
            case "f32":
                {
                    var tensors = SafeTensorsLoader.Read(path);
                    session = Nivara.AI.GpuSeamFactories.Laya(encoderConfig, tensors, agent.HeadLayers);
                    PrecisionLabel = "F32";
                    break;
                }
            case "native":
            case "fp16":
                {
                    var tensors = SafeTensorsLoader.Read<Half>(path);
                    session = Nivara.AI.GpuSeamFactories.LayaFp16(encoderConfig, tensors, agent.HeadLayers);
                    PrecisionLabel = precision == "native" ? "native (F16 storage, F32 compute)" : "Half";
                    break;
                }
            case "bf16":
                {
                    var tensors = SafeTensorsLoader.Read<System.Numerics.BFloat16>(path);
                    session = Nivara.AI.GpuSeamFactories.LayaBf16(encoderConfig, tensors, agent.HeadLayers);
                    PrecisionLabel = "BFloat16";
                    break;
                }
            default:
                throw new ArgumentException($"--precision expects f32, bf16, fp16 or native; got '{precision}'.", nameof(precision));
        }
        loadSw.Stop();
    }

    public string DeviceName => session.DeviceName;

    /// <summary>Gets the device description.</summary>
    public string DeviceDescription => session.DeviceDescription;
    public long LoadMilliseconds => loadSw.ElapsedMilliseconds;
    public string PrecisionLabel { get; }

    public IModelsResource Models { get; } = new ModelsResource();

    public Task<SystemOneResponse> SystemOneAsync(
        SystemOneRequest request, RequestOptions? options = null, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        var totalSw = Stopwatch.StartNew();

        var sw = Stopwatch.StartNew();
        var stateText = NivaraTypeSafeLayaMapping.ContentToText(request.State);
        var stateTextMs = sw.ElapsedMilliseconds;
        sw.Restart();
        var stateIds = tokenizer.Encode(stateText.Replace("[MASK]", " ", StringComparison.Ordinal));
        var stateTokenizeMs = sw.ElapsedMilliseconds;

        sw.Restart();
        var layaQuestions = new Dictionary<string, LayaQuestion>(request.Questions.Count, StringComparer.Ordinal);
        foreach (var (id, question) in request.Questions)
            layaQuestions[id] = NivaraTypeSafeLayaMapping.ToLayaQuestion(id, question!);
        var questionMappingMs = sw.ElapsedMilliseconds;

        sw.Restart();
        var sequences = new Dictionary<string, LayaSequence>(request.Questions.Count, StringComparer.Ordinal);
        foreach (var (id, _) in request.Questions)
            sequences[id] = LayaPromptBuilder.BuildSequence(
                tokenizer, stateText, layaQuestions[id], agent.MaxLen, agent.HeadMaxLen, stateIds: stateIds);
        var promptBuildMs = sw.ElapsedMilliseconds;

        var answers = new Dictionary<string, Answer>(request.Questions.Count, StringComparer.Ordinal);
        int inputTokens = 0;
        long forwardMs = 0;
        long encodeMs = 0;
        long headMs = 0;
        long decodeMs = 0;
        long answerMappingMs = 0;

        lock (gate)
        {
            foreach (var (id, question) in request.Questions)
            {
                cancellationToken.ThrowIfCancellationRequested();
                var layaQuestion = layaQuestions[id];
                var sequence = sequences[id];

                var fwdSw = Stopwatch.StartNew();
                var output = session.Forward(sequence.Ids, sequence.Length, layaQuestion.Type, sequence.Markers);
                forwardMs += fwdSw.ElapsedMilliseconds;
                encodeMs += session.LastEncodeMilliseconds;
                headMs += session.LastHeadMilliseconds;

                var decSw = Stopwatch.StartNew();
                var decision = calibration.Decode(layaQuestion, output.Logits, output.ActionProbability);
                decodeMs += decSw.ElapsedMilliseconds;

                var mapSw = Stopwatch.StartNew();
                answers[id] = NivaraTypeSafeLayaMapping.ToAnswer(question!, decision);
                answerMappingMs += mapSw.ElapsedMilliseconds;

                inputTokens += sequence.Length;
            }
        }

        var allocSw = Stopwatch.StartNew();
        var nouls = answers.Where(kv => kv.Value is NoulAnswer)
            .ToDictionary(kv => kv.Key, kv => (NoulAnswer)kv.Value);
        var choices = answers.Where(kv => kv.Value is ChoiceAnswer)
            .ToDictionary(kv => kv.Key, kv => (ChoiceAnswer)kv.Value);
        var scores = answers.Where(kv => kv.Value is ScoreAnswer)
            .ToDictionary(kv => kv.Key, kv => (ScoreAnswer)kv.Value);

        var response = new SystemOneResponse
        {
            Model = "convaiinnovations/laya",
            Answers = answers,
            Usage = new Usage { InputTokens = inputTokens, OutputTokens = 0 },
        };
        var allocationsMs = allocSw.ElapsedMilliseconds;
        totalSw.Stop();

        LastPhaseTimings = new SystemOnePhaseTimings(
            stateTextMs,
            stateTokenizeMs,
            questionMappingMs,
            promptBuildMs,
            forwardMs,
            encodeMs,
            headMs,
            decodeMs,
            answerMappingMs,
            allocationsMs,
            totalSw.ElapsedMilliseconds);

        return Task.FromResult(response);
    }

    public void Dispose()
    {
        if (disposed) return;
        disposed = true;
        session.Dispose();
    }

    sealed class ModelsResource : IModelsResource
    {
        public Task<ModelsResponse> ListAsync(RequestOptions? options = null, CancellationToken cancellationToken = default)
            => throw new NotSupportedException("Model listing is not supported by the in-process engine.");
    }
}
