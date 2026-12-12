using Microsoft.Extensions.AI;
using Nivara.AI;
using Nivara.Samples.Inference;
using System.Diagnostics;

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

/// <summary>
/// In-process MEAI <see cref="IDecisionClient"/> backed by Nivara's Laya model.
/// Replaces the previous TypeSafeAI <c>ITypeSafeClient</c> wrapper.
/// </summary>
public sealed class NivaraLayaDecisionClient : IDecisionClient
{
    static readonly DecisionClientMetadata Metadata = new(
        providerName: "nivara",
        defaultModelId: "convaiinnovations/laya",
        supportedKinds: [DecisionKind.Binary, DecisionKind.Choice, DecisionKind.Score]);

    readonly object gate = new();
    readonly Laya.AgentConfig agent;
    readonly Gpt2BpeTokenizer tokenizer;
    readonly LayaCalibration calibration;
    readonly ILayaGpuSession session;
    readonly Stopwatch loadSw = Stopwatch.StartNew();
    bool disposed;

    public SystemOnePhaseTimings? LastPhaseTimings { get; private set; }

    public NivaraLayaDecisionClient(string modelDir, string precision = "native")
    {
        string path = Path.Combine(modelDir, "model.safetensors");
        if (!File.Exists(path))
            throw new FileNotFoundException($"Model file not found: {path}", path);

        agent = Laya.LoadAgentConfig(modelDir);
        var encoderConfig = Laya.LoadEncoderConfig(modelDir);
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
    public string DeviceDescription => session.DeviceDescription;
    public long LoadMilliseconds => loadSw.ElapsedMilliseconds;
    public string PrecisionLabel { get; }

    public Task<DecisionResponse> GetDecisionAsync(
        DecisionRequest request,
        DecisionOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(request);
        ObjectDisposedException.ThrowIf(disposed, this);
        cancellationToken.ThrowIfCancellationRequested();

        if (request.State is null && request.Contents.Count == 0)
            throw new ArgumentException("The decision request must provide state, contents, or both.", nameof(request));

        var totalSw = Stopwatch.StartNew();

        var sw = Stopwatch.StartNew();
        var stateText = NivaraLayaDecisionMapping.StateToText(request);
        var stateTextMs = sw.ElapsedMilliseconds;

        sw.Restart();
        var stateIds = tokenizer.Encode(stateText.Replace("[MASK]", " ", StringComparison.Ordinal));
        var stateTokenizeMs = sw.ElapsedMilliseconds;

        sw.Restart();
        var layaQuestions = new LayaQuestion[request.Questions.Count];
        for (int i = 0; i < request.Questions.Count; i++)
            layaQuestions[i] = NivaraLayaDecisionMapping.ToLayaQuestion(request.Questions[i]);
        var questionMappingMs = sw.ElapsedMilliseconds;

        sw.Restart();
        var sequences = new LayaSequence[request.Questions.Count];
        for (int i = 0; i < request.Questions.Count; i++)
            sequences[i] = LayaPromptBuilder.BuildSequence(
                tokenizer, stateText, layaQuestions[i], agent.MaxLen, agent.HeadMaxLen, stateIds: stateIds);
        var promptBuildMs = sw.ElapsedMilliseconds;

        var answers = new List<DecisionAnswer>(request.Questions.Count);
        int inputTokens = 0;
        long forwardMs = 0;
        long encodeMs = 0;
        long headMs = 0;
        long decodeMs = 0;
        long answerMappingMs = 0;

        lock (gate)
        {
            for (int i = 0; i < request.Questions.Count; i++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                var question = request.Questions[i];
                var layaQuestion = layaQuestions[i];
                var sequence = sequences[i];

                var fwdSw = Stopwatch.StartNew();
                var output = session.Forward(sequence.Ids, sequence.Length, layaQuestion.Type, sequence.Markers);
                forwardMs += fwdSw.ElapsedMilliseconds;
                encodeMs += session.LastEncodeMilliseconds;
                headMs += session.LastHeadMilliseconds;

                var decSw = Stopwatch.StartNew();
                var decision = calibration.Decode(layaQuestion, output.Logits, output.ActionProbability);
                decodeMs += decSw.ElapsedMilliseconds;

                var mapSw = Stopwatch.StartNew();
                answers.Add(NivaraLayaDecisionMapping.ToAnswer(question, decision));
                answerMappingMs += mapSw.ElapsedMilliseconds;

                inputTokens += sequence.Length;
            }
        }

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
            0,
            totalSw.ElapsedMilliseconds);

        var response = new DecisionResponse(answers)
        {
            ModelId = options?.ModelId ?? Metadata.DefaultModelId,
            Usage = new UsageDetails
            {
                InputTokenCount = inputTokens,
                OutputTokenCount = 0,
                TotalTokenCount = inputTokens,
            },
        };

        return Task.FromResult(response);
    }

    public object? GetService(Type serviceType, object? serviceKey = null)
    {
        ArgumentNullException.ThrowIfNull(serviceType);

        return
            serviceKey is not null ? null :
            serviceType == typeof(DecisionClientMetadata) ? Metadata :
            serviceType == typeof(NivaraLayaDecisionClient) ? this :
            serviceType.IsInstanceOfType(this) ? this :
            null;
    }

    public void Dispose()
    {
        if (disposed)
            return;
        disposed = true;
        session.Dispose();
    }
}
