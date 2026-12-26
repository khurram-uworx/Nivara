# NivaraVdm: demonstrate temperature calibration and threshold abstention

Issue #1911. The sample trains one `VdmLinearChoiceHead` on all nine seeds and never calls `CalibrateTemperature`, so `--no-serve --embedder hash` prints `calibrated=False` and never abstains. Wire a held-out fit and an abstention threshold through the head that prints the main decision and serves `/v1/systemone`.

## GitHub issues log

- No deferred issues yet. Create one at discovery time (`gh issue create --repo khurram-uworx/Nivara`) and record it here. Do not hold follow-ups in memory.

## Decision already made

Human choice on the seed: add a public weight-seed constructor. Do not change the shipped constructor signature. Add `VdmLinearChoiceHead(int dimensions, IReadOnlyList<string> options, int weightSeed, float learningRate = 0.01f, bool includeNone = false, double temperature = 1.0, double? abstentionThreshold = null)`. Remove the internal three-argument constructor so the signatures do not collide. A positional `int` third argument is the seed, not the learning rate. Existing named `learningRate:` calls stay on the shipped constructor. Bias stays zero. The same seed is reproducible on the same runtime. Null seed remains `Random.Shared` on the shipped constructor.

Apply `SelectAbstentionThreshold` only when the selected threshold is strictly above 0. A selected `0.0` would replace the floor and never abstain. Inspect with `apply: false`, then apply only a positive threshold.

## Decision already made — wiring

Human choice: wire it through. The printed decision and `VdmDecisionClient` use the held-out-calibrated head. That changes the demo decision line and endpoint behavior. Do not reopen a print-only demo.

Do not put threshold `1.0` on that served head. A finite softmax confidence is always strictly below `1.0`, so every endpoint answer would refuse. `AbstentionThreshold` has no setter. The served head is constructed with a floor of `0.5` and `weightSeed: 1`. `SelectAbstentionThreshold(heldOut, minCoverage: 1.0 / heldOut.Count, apply: false)` may replace that floor only when the selected threshold is strictly above 0. Min-accuracy is not applied: it prefers the lowest threshold and often returns `0.0`, which never abstains.

With-none resolution is a labeled extra print, not the served head. Adding `none` to the served head would change probability mass on every request. The served head stays threshold-only: `Choice` remains the argmax and `Abstained` signals the refusal. `VdmDecisionClient.ClassifyHeadAbstention` already maps that to `AbstentionReasonThreshold`.

## Problem

- `TrainHeadAsync` builds `new VdmLinearChoiceHead(dimensions, options, learningRate: 0.05f)` and trains on every seed. `PrintHeadDecision` then prints `calibrated=False`.
- The same head is `serveHead` for `POST /v1/systemone`.
- `CalibrateTemperature` needs at least two examples and two distinct labels. `SelectAbstentionThreshold` is the only post-construction mutator of the threshold.
- `--benchmark` trains its own inline head on all nine seeds and returns before the demo. `--space-ops` and `--space-ops-tools` return before training. Those paths stay unchanged.
- `Python/vdm_compare.py` stays unchanged. It will still train on all nine seeds.

## Proposed changes

### 1. Demo head in `samples/NivaraVdm/Program.cs`

After the space-ops early returns, split the existing seeds by key. No new inputs.

- Train: `acct-1`, `acct-2`, `bill-1`, `bill-2`, `ship-1`, `ship-2`.
- Held out: `acct-3`, `bill-3`, `ship-3`. Three examples, three labels. That satisfies `CalibrateTemperature`.

```csharp
var head = new VdmLinearChoiceHead(dimensions, options, weightSeed: 1, learningRate: 0.05f, abstentionThreshold: 0.5);
// train on the six, epochs 300, same as today
var calibration = head.CalibrateTemperature(heldOut, apply: true);
var selection = head.SelectAbstentionThreshold(heldOut, minCoverage: 1.0 / heldOut.Count, apply: false);
if (selection.Found && selection.Threshold is > 0)
    selection = head.SelectAbstentionThreshold(heldOut, minCoverage: 1.0 / heldOut.Count, apply: true);
var decision = head.Predict(queryEmbedding);
```

Print, in this order:

- Fitted `Temperature`, example count, `NegativeLogLikelihood`, `BaselineNegativeLogLikelihood`, `Applied`, and `head.IsCalibrated`.
- Threshold selection: `Found`, whether it was applied, selected threshold, coverage, answered accuracy, and the head's active `AbstentionThreshold` after the call. A missing or zero selection leaves the `0.5` floor.
- The billing query decision: `Choice`, `Confidence`, `Abstained`, `Calibrated`, `NoneProbability`, and `AbstentionThreshold`.
- Each held-out seed on that same head, with the same fields, so a below-threshold row is visible when one exists.

`TrainHeadAsync` gains the threshold argument. The benchmark does not call it. Do not calibrate inside the benchmark.

`PrintHeadDecision` adds the threshold to the existing decision line. That line's choice and confidence will also change because the head is no longer trained on all nine seeds and is temperature-scaled. That is the accepted behavior change.

The served client stays `new VdmDecisionClient(serveStore, serveHead)` with the same nearest-k, min-support, and goal. No wire-mapper edit. `VdmSystemOneWire.Map` already emits `calibrated`, `abstained`, and `threshold`.

### 2. With-none print, not served

After the served-head section, train a second head on the same six examples with `includeNone: true` and `abstentionThreshold: 1.0`. Predict the billing query and print it under a label that says this head is not served. Threshold `1.0` is allowed only here, because it is the reliable way to show `Choice` resolving to `none` (`Predict_ThresholdOne_WithNoneOption_ResolvesChoiceToNoneAndKeepsTopConfidence`). Do not calibrate this head. The fitted temperature in the output is the served head's fit.

Dispose both heads on the `--no-serve` path. The serve path keeps the served head alive, as today, and disposes the with-none head before `app.Run`.

### 3. Hash-run floor

The hash `--no-serve` run is the evidence for the refusal. It must print at least one `Abstained=true` from the served head (query or a held-out row). If every served-head row is answered, raise the constructor floor only until one printed served-head row refuses and at least one printed served-head row is still answered. Do not use `1.0` on the served head. If the confidences do not separate, stop and ask. Do not invent a second served-head policy.

### 4. README

Update `samples/NivaraVdm/README.md` only. No `docs/*.md` reader file other than this plan.

- The demo and the endpoint use the six-example head after the three-example temperature fit.
- `Calibrated` means that fit was applied, not an ECE certification. The limitations section already says this; point it at the demo.
- The endpoint can refuse when top confidence is below the applied threshold. The refusal keeps the argmax label. It does not rewrite the choice to `none`.
- The with-none print is not the served head.
- `--benchmark` is still embed-nine, train-nine, predict-one, uncalibrated. It is no longer the same workload as the demo.
- `Python/vdm_compare.py` is unchanged.

No new CLI flag. No fenced `csharp` block. No citation of the form `File.cs:Symbol`.

## Out of scope

- `VdmLinearChoiceHead` API changes, including a threshold setter.
- `SelectAbstentionThreshold` min-accuracy on the served head.
- Changing `VdmSystemOneWire` or `VdmDecisionClient`.
- Benchmark, space-ops, and Python reference behavior.
- New sample CLI flags and parser tests.
- `docs/DECISION-MODELS.md`.

## Tests

No new test. `tests/` does not reference `samples/NivaraVdm`, and no CLI flag is added. Existing `Nivara.Tests.Vdm` tests must stay green. They construct their own heads; they do not run `Program.cs`.

## Verification

- `dotnet build samples/NivaraVdm/NivaraVdm.csproj -c Release`
- `dotnet run --project samples/NivaraVdm -c Release -- --no-serve --embedder hash` and read fitted `T`, both NLLs, `Calibrated`, `Abstained`, and the choice or refusal. Adjust the floor only as in section 3.
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Vdm"` after asking, unless the human has already cleared that filter for this branch.
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- Do not start the full suite without asking.

## Docs pins

No `docs/*.md` reader file is added or removed (`docs/TODO.md` is excluded from the scan). No `File.cs:Symbol` citation. No gated fence. `DocsCoveragePins` should not move. Re-check at G2 before deleting this file.

## Blast radius

- `samples/NivaraVdm/Program.cs`: demo train/predict/serve head only. Benchmark and space-ops return earlier.
- `samples/NivaraVdm/README.md`: demo, endpoint, benchmark, and limitation prose.
- Downstream of the served head: `VdmDecisionClient.GetDecisionAsync` will see `IsCalibrated == true` and a non-null threshold. A below-threshold predict becomes a wire refusal with `abstentionReason=threshold`. No client code change.
- Additive public constructor on `Nivara.Extensions`. Shipped constructor stays. `PublicAPI.Unshipped.txt` and `CHANGELOG.md` record it. No package-validation suppression. The sample is not a package surface.
- Tests that cover the library contract, not this host: `VdmLinearChoiceHeadTests` (`CalibrateTemperature_*`, `SelectAbstentionThreshold_*`, `Predict_ThresholdOne_*`) and `VdmDecisionClientTests` (`GetDecisionAsync_HeadCalibrated_PropagatesCalibratedMetadata`, `GetDecisionAsync_HeadThresholdWithoutNone_ReportsThresholdReason`).

## Planned commits

1. `docs: plan #1911 calibration demo in TODO.md`
2. `docs: record G1 grounding for the VDM calibration demo` if grounding adds notes and does not change the plan.
3. `Add a public weight-seed constructor to VdmLinearChoiceHead` — constructor, PublicAPI.Unshipped, CHANGELOG, test.
4. `Demonstrate held-out temperature calibration on the NivaraVdm served head` — `Program.cs`, including a floor adjustment if the hash run requires one.
5. `docs: describe the calibrated NivaraVdm demo and its limits` — README.
6. `docs: remove TODO.md — plan executed` after both G2 reviews clear.

## Grounding (G1)

Cleared. The human chose a public weight-seed constructor. No further decision.

- Microsoft Learn, .NET 11: `IEmbeddingGenerator<string, Embedding<float>>.GenerateAsync` returns `GeneratedEmbeddings<Embedding<float>>`. The vector is `embedding.Vector` (`ReadOnlyMemory<float>`). The sample already goes through `OutcomeStore.EmbedAsync`. This change does not call `GenerateAsync` differently and does not add an embedding middleware. No plan change.
- No Tensor, Half, or BFloat16 member is involved. No compile probe.
- Code-memory: `CalibrateTemperature` calls `ForwardLogits`, `IndexOfOption`, and `VdmTemperatureFit.Solve`. It has no production caller. `SelectAbstentionThreshold` has no downstream caller. The public constructor is `VdmLinearChoiceHead(int, IReadOnlyList<string>, float learningRate, bool includeNone, double temperature, double? abstentionThreshold)`. `VdmDecisionClient` already accepts that head. Tests that pin the library contract are the ones listed under Blast radius. `samples/NivaraVdm/Program.cs` is top-level statements and is not in the symbol index.
- `KaimingUniformInitializer<T>.Instance` draws from `Random.Shared` (`src/Nivara/AutoDiff/Nn/Initializers/KaimingUniformInitializer.cs::Instance`). The public head constructor passes no initializer, so `Linear<float>` uses that instance. The seeded constructor is `internal` and does not accept `includeNone` or `abstentionThreshold`. `InternalsVisibleTo` on `Nivara.Extensions` is tests, performance tests, the SIMD probe, and `NivaraInference` — not `NivaraVdm`.
- Issue #1911 says keep `--no-serve --embedder hash` deterministic. The hash embedder is deterministic. The head is not, and the current sample already is not, because it uses the same constructor. A floor chosen from one hash run is not stable on the next run. Threshold `1.0` on the unserved with-none head still abstains on every run, because a finite softmax confidence is always below `1.0`.

## Reminder

As each task executes, if deferred work or a concern appears outside this plan, create a GitHub issue immediately and record its number in the log above. Do not wait until the plan finishes.
