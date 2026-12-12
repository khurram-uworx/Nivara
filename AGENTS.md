# Guidance for AI-assisted coding

**GitHub repo:** `https://github.com/khurram-uworx/Nivara` — use `--repo khurram-uworx/Nivara` for `gh` commands.

## Facts & Research

- Nivara AutoDiff product direction: inference is the default/common path; reverse-mode training is opt-in via `using (GradientUtils.Grad())`. Do not implement NoGrad as the primary API. Built-in training loops should enter Grad() internally, while manual training examples/docs should wrap forward/loss/backward/optimizer code in Grad().
- Nivara AutoDiff ADR-001 (non-nullable domain) is fully implemented. Type constraint relaxed from `INumber<T>` to `IFloatingPointIeee754<T>`, which passes Half/F16 and BFloat16 through runtime validation alongside float/double. All AutoDiff ops are span-ified (no NivaraColumn.Data access; Span<T> + TensorPrimitives).
- Key BCL .NET 11 tensor patterns: TensorPrimitives now generic (200+ overloads for any INumber/IRootFunctions T), ReadOnlyTensorSpan<T> with TryGetSpan, implicit conversion from T[] to ReadOnlyTensorSpan<T>, Tensor<T> stable (no longer experimental). Spans are the currency.
- Nivara v1.4.0 shipped: public streaming API (`QueryFrame.AsStream`, `ScanAsQueryFrame` factories), `Over()`/`WindowSpec` window functions, fused expression engine (`FusedExpressionEvaluator` with SIMD backend + flat IR fallback), genuinely async `CollectAsync`, conditional expressions (`?:` in LINQ DSL), new aggregations (Quantile, Median, StdDev, Variance). Query planning/execution helper types exposed then were later internalized (ADR-011, #1529).
- Nivara v1.5.0 shipped: Silk/OpenCL backend and BERT-family model layer promoted to `Nivara.Extensions`; embeddings frame convention + Microsoft.Extensions.AI glue; real opt-in zero-copy Arrow export; mask-based nullable column storage; reachable streaming memory budget (`AsStream(NivaraExecutionContext)`); Qwen fused decode/batched prefill and Silk distillation; seedable AutoDiff initializers and constructor overrides; documentation integrity gates (citation, snippet, ADR index).

## Shell environment (Windows with GNU coreutils)

This environment has GNU coreutils at `C:\Program Files\coreutils\bin\` on PATH. Most Linux commands work directly (`grep`, `find`, `touch`, `sort`, `head`, `tail`, `wc`, `cat`, `ls`, `rm`, `mv`, `cp`). PowerShell aliases map `rm`/`mv`/`cp`/`cat`/`ls` to their PowerShell cmdlet equivalents, which behave similarly for basic file operations. Use normal command syntax — avoid verbose PowerShell idioms like `Remove-Item -LiteralPath`.

**PowerShell version (issue #1511):** MSIX-based PowerShell 7.7.0+ can exhibit `pwsh` spawn/instance limitations in this Windows environment, causing intermittent shell/tooling failures. Prefer an MSI-based PowerShell 7.6.x install (7.6.6 verified here). Check with `pwsh --version`; if you are on 7.7.0+ MSIX and see spawn failures, roll back to an MSI-based 7.6.x release.

**Do not redirect output to `/dev/null`.** There is no `/dev/null` on Windows; `> /dev/null` (and `2>/dev/null`) either creates a literal file named `nul`/`dev` or fails. To discard output, use `Out-Null` (PowerShell) or omit the redirection entirely; GNU coreutils commands usually print nothing unless asked. Prefer the tool's own quiet flags (e.g. `--quiet`) over shell redirection.

**GitHub CLI body gotcha:** Always write issue/PR bodies to a temp file and use `--body-file` instead of inline `--body`. PowerShell interprets backslash sequences in double-quoted strings (e.g., `\t` → tab, `\n` → newline), and special characters (backticks, quotes, backslashes) silently break or truncate `gh` inline bodies. This applies to `gh issue create`, `gh issue comment`, `gh pr create`, and `gh pr edit`. Pattern:
```
write the body to a temp file → gh issue comment N --repo ... --body-file /path/to/file.md
```
Do NOT rely on inline `--body "..."` for anything beyond trivial one-liners.

**Solution file:** This repo uses `.slnx` (XML-based solution format), not `.sln`. Build with `dotnet build Nivara.slnx`.

## Where to look (implementation map)

- **Storage:** `src/Nivara/Storage/ColumnStorage.cs` (single unified storage: sole-owner `T[]` + optional `bool[]` null mask; zero-copy Slice; lazy `AsTensor()`), `ColumnStorageFactory.cs` (`IsVectorizable<T>()`, `Create<T>()`)
- **Chunk layer:** `src/Nivara/Storage/Chunk.cs` (readonly struct over one sliced `ColumnStorage<T>`), `ChunkedColumn.cs` (`IColumnStorage<T>` with ≥2 chunks; lazy contiguous materialisation; structure survives `Slice`/concat and the opt-in Arrow path)
- **Column kernels:** `src/Nivara/NivaraColumn.cs` (arithmetic, comparison, mask propagation, `TensorPrimitives` for float/double)
- **Tensor helpers:** `src/Nivara/Tensors/TensorInteropExtensions.cs`, `TensorsHelper.cs` (MatMul, SoftMax, Sigmoid, Tanh, Transpose)
- **Kernel selection:** `src/Nivara/KernelSelector.cs` (`DetermineKernelType()`)
- **Execution engine:** `src/Nivara/Execution/` — `ExecutionEngine.cs`, `ExecutionStrategyBase.cs`, `LazyExecutionStrategy.cs`, `EagerExecutionStrategy.cs`, `StreamingExecutionStrategy.cs`, `ParallelExecutionStrategy.cs`, `ParallelExecutionHelper.cs`
- **Interfaces:** `src/Nivara/Interfaces.cs`, `src/Nivara/Query/IQueryInterfaces.cs`, `src/Nivara/Query/OperationType.cs`
- **Window functions:** `src/Nivara/Operations/WindowSpec.cs`, `src/Nivara/Tensors/PartitionedWindowEngine.cs`
- **Fused expressions:** `src/Nivara/Expressions/FusedExpressionEvaluator.cs`
- **Frame interop:** `src/Nivara/NivaraFrame.cs` (`ToTensors`, `TryGetRowMajorSpan`, `CopyToRowMajor`, `AsQueryFrame()`), `src/Nivara/Query/QueryFrame.cs` (`AsStream`, `CollectAsync`, lazy factories)
- **AutoDiff:** See [docs/AUTODIFF.md](docs/AUTODIFF.md) for all operations, modules, optimizers, forward-mode AD, and DataFrame integration. Core: `src/Nivara/AutoDiff/` (ReverseGradTensor, GradNode, ReverseGradOperations, ForwardGradOperations, Optimizer/, Nn/, Training/, Serialization/)
- **Silk (OpenCL GPU backend):** `src/Nivara.Extensions/Silk/` (`namespace Nivara.Silk`) — `SilkKernels` (internal), `SilkRuntime`, `SilkLauncher` (internal typed dispatch), `WeightLayout` (`Transposed`/`QkvPacked`/`Req`), the three runners and the two sessions. The ILGPU half of `samples/Nivara.Samples/Gpu/` was removed with issue #814; ILGPU remains only as historical reference in `tests/Nivara.GpuProbe` and `tests/Nivara.GpuProbe/ILGPU.md`. See [docs/SILK.md](docs/SILK.md).
- **Model layer / SafeTensors (BERT family, ModernBERT, Laya):** `src/Nivara/IO/SafeTensorsReader.cs` + `src/Nivara/IO/SafeTensorsWriter.cs` (core format I/O, `Nivara.IO`) and `src/Nivara/AI/SafeTensorsLoader.cs` (thin read helper, `Nivara.AI`); `src/Nivara.Extensions/AI/` (`namespace Nivara.AI`) — `BertModel`, `ModernBertModel`, `LayaHeadModel`, `LayaHeadScoring`, `LayaPromptBuilder`, `LayaCalibration`, `Gpt2BpeTokenizer`, `StateDictLoader`, and the GPU seam (`GpuSeam.cs`: `IBertEncoderRunner`, the session interfaces, the open delegates).
- **Embeddings:** `src/Nivara.Extensions/AI/NivaraEmbeddingExtensions.cs` — the `float[]` column ↔ flat `E0..E{n-1}` frame convention, Microsoft.Extensions.AI conversion in both directions, and the caller-supplied null policies. See [docs/EMBEDDINGS.md](docs/EMBEDDINGS.md).
- **Factory:** `src/Nivara/Storage/ColumnStorageFactory.cs`, `src/Nivara/Tensors/NivaraTensorExtensions.cs`
- **Frame-scoped metrics:** `src/Nivara/Metrics/` (`namespace Nivara.Metrics`) — `NivaraMetrics.ConfusionMatrixFrame`, `PerClassMetricsFrame`, `RegressionSummaryFrame` over an `IColumn` predicted/actual pair. Column-pair null exclusion, null (not zero) for undefined per-class metrics, `ArgumentException` on zero valid pairs, classification counting recorded as `KernelType.Scalar`. See [docs/METRICS.md](docs/METRICS.md).

## Key rules for AI Agents

1. **Storage selection:** Call `ColumnStorageFactory.IsVectorizable<T>()` to know whether `T` supports vectorized kernels. All columns use the single `ColumnStorage<T>`; kernel dispatch is decided by `KernelSelector`, never by the storage class.
2. **Zero-copy preference:** Use `NivaraColumn<T>.TryGetSpan` (zero-copy read-only view when no nulls) or `AsTensorView()` (lazy zero-copy `Tensor<T>` for unmanaged types; check `HasNulls` first). When creating a `TensorSpan`/`Tensor<T>` from an existing span, ensure there are no nulls; otherwise throw or fallback to copy.
3. **Kernel use:** Use `TensorPrimitives` for `float` and `double` arithmetic/comparisons. Prefer generic `TensorPrimitives` overloads when available. Provide robust scalar fallbacks using `Span<T>` loops or `INumber<T>` where available.
4. **Null-mask semantics:** resultNullMask = leftNullMask OR rightNullMask (or leftNullMask for scalar op). Where result is boolean (comparisons), null positions should be represented in the result null mask and the boolean output at those positions should be false (SQL-like semantics). Always keep the mask.
5. **Minimize allocations:** Avoid calling `Tensor.FlattenTo` repeatedly in hot loops. For temporary buffers larger than 1024 elements, rent arrays from `ArrayPool<T>.Shared` (core) or `BufferPool` (Extensions) and return promptly. `AsTensorView()` caches the lazy `Tensor<T>` view inside `ColumnStorage<T>`; reuse it.
6. **Kernel selection heuristics:** Implement or reuse `DetermineKernelType()` that considers `IsVectorizable` (type level), `Vector.IsHardwareAccelerated`, and `Length >= vectorSize * 4` (heuristic threshold). If kernel selection resolves to scalar, avoid preparing tensor copies.
7. **Safe type dispatch:** When converting spans/arrays to typed `ColumnStorage<T>`, convert to arrays first and then use `ColumnStorageFactory.Create<T>(...)` or `CreateFromOwnedArray<T>`. Avoid `MemoryMarshal.Cast` unless `T` is unmanaged. Keep explicit type-switch branches for each supported primitive.
8. **Consolidating duplicate logic:** When the same helper logic is duplicated across multiple files, promote one authoritative implementation as an extension method on the most natural receiver type, then remove all copies and update call sites. Place the extension in the same assembly to avoid cross-project visibility concerns.
9. **Testing & diagnostics:** Add unit tests covering null-mask propagation across arithmetic and comparisons. Validate tensor conversions keep correct shape (`tensor.Lengths` is `nint[]`) and use casts `(int)tensor.Lengths[0]` in tests. Record `Nivara.Diagnostics.OperationDiagnostics` for kernel selection and include in performance tests. Use `ColumnDiagnostics`, `DiagnosticsTracker`, and `QueryDiagnostics` when changing kernel selection, query execution, or optimization behavior.

## Common gotchas (lint-like checks)

- `ReadOnlyMemory<T>?` has `HasValue == true` for empty memory; always check `.Length > 0` to decide if mask exists.
- Slicing null masks: always check `.Length > 0` before slicing.
- `Tensor.Create(..., [length])` should use `new nint[] { length }` for dimensions.
- `Tensor.Lengths` is `nint[]`, not `int[]`.
- `Tensor<T>` has **no** `Span`, `Memory`, `AsSpan()` or `AsMemory()`. To read one row of a rank-2 tensor use `GetSpan(startIndexes, length)` — and supply **one index per dimension**: `GetSpan([i, 0], dims)`. `GetSpan([i], dims)` compiles and then throws `ArgumentOutOfRangeException`, which the snippet gate cannot catch because it compiles but never runs. Its `length` parameter is `int` while `Lengths` is `nint[]`, and it is overloaded on both `ReadOnlySpan<nint>` and `ReadOnlySpan<NIndex>`, so a collection expression (`[i, 0]`) is what resolves the ambiguity. **Before writing a `Tensor<T>` call from a doc or an issue, run the probe** — `dotnet run -c Release --project tests/Nivara.SimdProbe -- tensor-api` — which prints the real surface, asserts the members above are absent, and runs each candidate form against a flat row-major reference. Issues #524–#532 are eight more "the doc names an API that does not exist", and the recurring finding is that the filed prescription is itself wrong; check rather than trust the issue body.
- Avoid reflection/emits that attempt to pass `Span<T>` to `MethodInfo.Invoke` — convert to arrays first.
- Nullable generics & static constraints (CS0080): avoid `where T : struct` on static methods in generic classes. Validate at runtime and throw clear exceptions.
- MemoryMarshal.Cast requires unmanaged constraints; use explicit type switch with `(T)(object)` casting for safe conversion.
- Tensor interop: zero-copy is limited — `NivaraColumn` doesn't expose underlying data as `Span`; interop requires element-by-element copying.
- Series indexer ambiguity: boxed `int` routes to label indexer. Use explicit casts or `GetByLabel()` to disambiguate.
- Method overload resolution: disambiguate 1D vs 2D tensor methods with explicit parameters.
- Expression Equals/GetHashCode: always override when adding custom equality operators to expression types.
- `Memory<T>` disposal: implement `IDisposable` consistently for frames, columns, and data sources.
- `NivaraColumn.TryGetSpan` returns `ReadOnlySpan<T>` (immutable), diverging from BCL's `Tensor<T>.TryGetSpan` which returns `Span<T>` (mutable). This is deliberate — Nivara columns are immutable. Use `CopyTo(Span<T>, T)` for the explicit-fill path.
- `DataFrameOperation` no longer has strategy-switch dispatch or `Strategy` property — it was simplified to a single `Execute()` abstract method. Strategy dispatch is the `ExecutionEngine`'s responsibility via `IExecutionStrategy`.

## Engineering Guidelines

See [GUIDELINES.md](GUIDELINES.md) for transferable engineering principles (null semantics, lazy execution, zero-copy, testing strategy) and, in its "Verification, Evidence & Claim Discipline" section, the rules that keep a passing result from meaning less than it appears to (gate coverage, one failure reason per catch, exactness over tolerance, commit scope, superseded-measurement propagation, and asserting the exit status of the process you care about).

**Intentional public API breaks (move/remove/rename/signature change):** changing a shipped public API is a breaking change against the package's `PackageValidationBaselineVersion`. Expect `PackageValidation`/APICompat failures (e.g. CP0001/CP0002). When deliberate: (1) confirm the replacement/owner (and update `PublicAPI.*.txt` for every affected package), (2) before pushing, run pack validation for **both** packages (`dotnet pack src/Nivara/Nivara.csproj -c Release --no-build -o artifacts/packages -p:PackageVersion=0.0.0-ci` and the same for `src/Nivara.Extensions/Nivara.Extensions.csproj`); if it fails, update the affected package's `CompatibilitySuppressions.xml` (regenerate with `-p:ApiCompatGenerateSuppressionFile=true` after a local pack attempt, or edit carefully) with suppressions tied to the specific symbols, (3) do **not** silently remove suppressions later — document the break/relocation in PR/release notes. Bump `PackageValidationBaselineVersion` and clean stale baseline suppressions only as post-release housekeeping after the version is published on NuGet (see `RELEASING.md` Step 10b). Prefer the break in a dedicated, reviewable change.

## Code Style

- `.editorconfig` at repo root is authoritative; follow it over any convention below.
- **Private fields:** `camelCase` without `_` prefix (`logger`, not `_logger`).
- **Member ordering:** inner classes → constructors → properties → methods; static before instance; private → protected → internal → public.
- **Primary constructors:** preferred for service/DI classes over classic constructor with field assignment.
- **Visibility default:** start with C#'s implicit default — `class Foo`, `record Foo`, `struct Foo`, `enum Foo`, etc. Do **not** write `internal` for default-internal types. Make a type `public` only when a real consumer needs it; the compiler/build is the oracle (a sample or external consumer failing to compile is the signal to make it public). Do not broaden visibility "just in case"; prefer existing `InternalsVisibleTo` for tests/friends.
- **Public means supported surface:** `public` types/members are intentional API. Keep the public surface small; when CS1591/public docs are enabled, public APIs require XML docs. Avoid exposing implementation helpers.
- **Sealed by default:** use `sealed class` for non-abstract classes unless inheritance is explicitly designed.
- **Collection expressions:** `[]` for empty/static collections; `new List<T>()` or `new Dictionary<K,V>()` for mutable ones.
- **Nullable reference types:** enabled; do not introduce avoidable warnings.
- **Omit braces** from single-line `if`/`else` bodies when the body fits one line and is on the same line as the condition.
- **No comments** in generated code unless explaining a non-obvious design decision.
- **No Hungarian notation** — no prefixes encoding scope or mutability.
- **Formatting workflow:** run `dotnet format Nivara.slnx whitespace` before committing; CI enforces `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`. The gate is intentionally whitespace-only because the analyzer pass reports `CS8618` false positives in test fixtures (`FrameProjectionTests.cs`, `ColumnExpressionTests.cs`, `MLNetIntegrationTests.cs`, `MLNetConversionTests.cs`, `QueryNodeTests.cs`) whose fields are assigned in `[SetUp]` and suppressed by NUnit.Analyzers (`NUnit3002`) during a normal build but not by `dotnet format`. Do not run the full `dotnet format`/`dotnet format analyzers` locally expecting a clean tree.
- **Line endings:** `.gitattributes` defaults to `* text=auto eol=lf`; `*.cmd` and `*.bat` override to `eol=crlf` because `cmd.exe` does not reliably parse LF-only batch files. Do not remove or override that rule; see `.gitattributes` as the source of truth.

## Testing Conventions

- **Framework:** NUnit 4.x — `[Test]`, `Assert.That(...)`, `Assert.ThrowsAsync`, no `[TestCase]`
- **Naming:** `Method_Scenario_ExpectedBehavior` PascalCase
- **Pattern:** Arrange-Act-Assert (AAA); no explicit comments needed
- **Organization:** one test class per source class, `*Tests.cs` suffix; split by behavior when a class is large
- **Mocking:** prefer real implementations where feasible; use `Substitute.For<T>()` only when external dependencies require it
- **Test categories and when runs happen:** see `tests/README.md` (ReleaseReadiness/Gpu/Performance, CI/CD/Release Readiness, and perf harness artefacts).
- **Run targeted tests autonomously; prompt before the full suite.** A targeted run — one fixture or class, or `dotnet test --filter "FullyQualifiedName~MyTests"` — may be run without asking. Do **not** start the whole `dotnet test` suite on your own: even with `--filter "Category!=Performance&Category!=ReleaseReadiness&Category!=Gpu"` it takes minutes, and "check for regressions" is not a reason to launch it unprompted. Ask first, and when you do run it always carry the `Category!=Performance&Category!=ReleaseReadiness&Category!=Gpu` filter so timing/performance and release-readiness tests stay out. Any long-running verification command follows the same rule.
- **Persist long test output to a file.** For any test run expected to take more than ~2 minutes (e.g. `SmolLM|Qwen|LlamaLoRA`, GPU suites, full filtered runs), capture output to a file and, where useful, a TRX: `dotnet test ... -v n --logger "trx;LogFileName=<name>.trx" --results-directory TestResults > <log>.txt 2>&1`. Inspect failures from the saved log/TRX before rerunning; do not rerun the whole suite just to see failure details.
- **Pre-PR verification (do not wait for CI).** Before pushing or opening a PR, run locally: `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` and the documentation snippet gate (`EveryGatedBlock_CompilesWithoutErrors`), plus the targeted tests for the changed area. CI's `Verify formatting` step is the same command; catching it locally avoids a round trip. When anything under `docs/` changes, the "changed area" is the whole Docs namespace: the six pinned counts now live in one fixture (`DocsCoverageTests`), but the snippet gate and fault-resolution tests still span the namespace: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` (snapshot 2026-10-20: 66 tests, ~25 s; re-measure with the same command and treat the latest CI/test-duration artifact or local trx as authoritative).
- **Change → test coupling: update the other file in the same commit.** These couplings put the failure in a test file the change never touches, which is how a green local run still fails CI:
  - Add or remove a `docs/*.md` file → `DocsCoveragePins.ExpectedDocumentCount` (documents in scope). The widened scan no longer pins a raw file count (issue #704); only top-level `docs/*.md` count toward the document pin. The iterative-work plan file is excluded from the scan (see `DocSnippetExtractor.ScanExcludedDocuments`) — it is not reader-facing documentation, so adding/removing it does not move the pin.
  - Add or remove a `File.cs:NN` citation → `DocsCoveragePins.ExpectedCitationCount` and `ExpectedCitedDocumentCount`, plus `DocsCoveragePins.ExpectedCodeCitationCount`.
  - Add an ADR under `docs/adr/` → its one-line entry in the `Architectural Decisions (ADRs)` section of this file. `AdrIndexTests` checks both directions (unlisted file, dangling entry, duplicate, missing summary) and requires the label to match the file's ordinal.
  - Add a fenced ```csharp block → the snippet gate must compile it; read ADR-005 for the `<!-- gate -->` keys before writing one.
  - Add or change a model, mode or option in `samples/NivaraInference` → `InferenceCliArgumentTests`, whose coverage comment claims the CLI surface; a newly supported mode needs a reject case that names its own guard (a rejection that fires *before* the mode allow-list does not pin the mode).
  - `release/` is excluded from the widened doc-reference/citation scan (`DocReferenceExtractor.ExcludedPathPrefixes`) as process/artefact tooling; intentional coverage reduction means broken refs/citations inside `release/` are not caught by that gate (#1508).
  Each pin carries its own arithmetic in a doc comment: extend that arithmetic rather than bump the number, and treat a *drop* as reduced coverage that needs a reason, not a neutral edit.

- **Benchmarks are human-run, never polled by the agent.** When a plan or task needs benchmark/Qwen figures, **do not run benchmark commands yourself** — they take minutes to tens of minutes and will burn the session. Instead: (1) read the canonical command block in `docs/QWEN.md` § “Benchmark commands for agents (human-run, too slow for agents)” and ask the human to run it verbatim; (2) state clearly that the commands write to `data\qwen-bench\` (after deleting that folder first), so the next read is unambiguous; (3) wait for explicit human confirmation that the commands have completed; (4) only then read the deterministic output files (`cpu_plain.txt`, `cpu_tools.txt`, `silk_plain.txt`) and consume the figures. Never poll, sleep-wait, or re-run benchmarks to check progress. Exception: when the human explicitly grants approval for the agent to run the benchmarks, the agent may run them launched outside the foreground tool harness (backgrounded or shell-redirected) and capture the artefacts under `release/<version>/`; do not skip a runnable benchmark and record "deferred" when approval has been given. **Always run benchmarks sequentially (never in parallel):** run one command/leg at a time and start the next only after the previous completes. Parallel benchmark invocations contend for CPU/GPU/memory and produce misleading numbers, wasting the run.
- **`release/vCurrent/` is mutable benchmark staging, not release evidence.** During active work, capture or update benchmark artefacts in `release/vCurrent/` (overwrite allowed). Promote to `release/vX.Y.Z/` before release; versioned release folders are immutable canonical evidence. Use `cmd /c release\run-benchmarks.cmd Current` to target staging. `RELEASING.md` and `release/README.md` are authoritative.
- **Reach for an existing probe project before writing a throwaway harness.** The `tests/` directory holds three projects: `Nivara.Tests` (NUnit 4.x unit tests), `Nivara.PerformanceTests` (standalone stopwatch harness, `dotnet run -c Release`), and `Nivara.SimdProbe` (self-contained probe, `dotnet run -c Release -- correctness|benchmark|scalar|transpose`). Each non-NUnit project has its own `README.md`. Before diagnosing anything performance- or kernel-shaped in a temp directory, **check whether a mode already exists** — `Nivara.SimdProbe` exists precisely to answer "is this hand-written kernel worth keeping in `src/Nivara`, and does the BCL beat it?", which is the question behind most kernel investigations, and `Nivara.PerformanceTests` is the home for repeatable benchmark harnesses and gate policy. Add a mode there (follow the `Correctness`/`Benchmark` pattern, document it in that project's `README.md`) instead of building a scratch project. A throwaway temp harness is only acceptable once you have confirmed no existing mode covers the question. If you do use temp for initial diagnosis, say so explicitly and plan to promote or delete it — do not leave a scratch project behind.
- The gate/skip conventions above are not optional: CI's `--filter "Category!=Performance"` is what keeps timing assertions out of shared runners, so a new timing test that omits `[Category("Performance")]` **will** run in CI. A test taking more than 2 seconds is `Performance` — the rule and the re-measure command are under Performance & Optimization Thresholds.
- Avoid `[TestCase]` with null arrays; use regular `[Test]` with inline arrays.
- Reflection cannot pass `Span<T>` via `MethodInfo.Invoke` — convert to array first.
- Test for key phrases in error messages rather than exact message strings.
- Property-like tests: implement with parameterized NUnit test suites rather than full FsCheck (see [GUIDELINES.md](GUIDELINES.md) for rationale).
- A gate must state its own coverage in every summary, and reduced coverage is a failure, not a neutral event. Keep unhostable-skip and compile-failure on separate paths, and count each verdict in a separate counter so a structural failure is never reported as a numeric one.
- When a new implementation must reproduce a reference bit-for-bit, assert that instead of a tolerance band. A tolerance turns a structural defect into a judgement call; exactness does not.
- One commit, one reason. Do not alter a test's inputs, thresholds or counts inside a commit about something else — it silently invalidates the baselines the next person compares against.
- **Do not sign commits or PRs.** No `Co-Authored-By`, `Signed-off-by`, `Reviewed-by`, or AI-attribution trailers, and no `git commit -S`. The human has not asked for attribution and a trailer naming a model is a false claim about who wrote the code. Describe the change and its reason in the message body; nothing else. If you find a trailer you added earlier, say so rather than quietly leaving it.
- When a measurement is superseded, move every site that carries any part of it in one change, then check the arithmetic: parts of a partition should sum to the whole.
- Capture the exit status of the process you care about, not of a filter in a pipeline — a filtered command reports the filter's status. Never report a check you have not seen fail.
- Native integer types (`nint`): use `nint` for test assertions when comparing tensor dimensions.
- Resource-management tests that depend on weak-reference cleanup may force multiple GC cycles; avoid GC forcing in normal code paths.
- Code examples: see [docs/AGENT-CODE-EXAMPLES.md](docs/AGENT-CODE-EXAMPLES.md).

## I/O & Interop Guidance

- Keep third-party dependencies in `Nivara.Extensions`; core stays dependency-free.
- Map CLR ↔ Arrow ↔ Parquet with explicit dictionaries and fallback suggestions.
- Handle nullable value types by extracting underlying types via `Nullable.GetUnderlyingType()`.
- **Arrow:** Build arrays using builders and individual `Append`/`AppendNull` calls. Convert `DateTime` to UTC and use `DateTimeOffset` for Timestamp arrays. Handle chunked arrays by iterating `chunkedArray.ArrayCount`. Create valid empty schemas/record batches for empty tables.
- **Parquet:** Validate schema first, then reconstruct columns — use `CreateFromNullable` for value types, build arrays preserving nulls for reference types. `Parquet.Net DataColumn` expects non-nullable arrays matching `DataField<T>` generic type; pass `default(T)` for nulls and set field as nullable. Preserve string nulls as null, not empty string.
- **CSV/JSON:** Lazy sources: `IsLazy = true`, infer schema from samples (e.g., 100 rows). Eager sources wrap lazy ones and materialize immediately. Conservative type detection: int → double → string; fallback to string in ambiguous cases. Lazy sources should validate structure/schema early, collect scan errors while traversing data, and throw during `Collect()` with source and operation context.
- **Dependencies (Extensions only):** CsvHelper, Apache.Arrow, Parquet.Net, Microsoft.ML, Microsoft.Extensions.AI.Abstractions, Streamix, System.Numerics.Tensors — .NET 11, exact-pinned via Central Package Management in `Directory.Packages.props`. Bumping a dependency version is a reviewed commit. Read `Directory.Packages.props` for the current versions; project files declare `PackageReference` items without `Version`.

## Performance & Optimization Thresholds

- **Always measure performance in Release — never Debug.** `dotnet test` and `dotnet run` default to Debug, where `Nivara.dll` is compiled **unoptimized** while `System.Numerics.Tensors` ships **ReadyToRun** and stays optimized regardless. A Debug run therefore compares an unoptimized handwritten kernel against optimized framework code and reports a false regression — the #482 transpose gate failed 3/5 runs on a clean tree purely because of this. Use `dotnet test -c Release` and `dotnet run -c Release --project tests/...`. CI already does this correctly (`dotnet test --no-build --configuration Release`).
- **Timing assertions need an optimized-build guard.** Any NUnit test that asserts on wall-clock must call `TimingGuards.RequireOptimizedBuildForTiming()` (see `tests/Nivara.Tests/TimingGuards.cs`) so a Debug run reports "not measured" instead of a fake pass/fail, and must carry `[Category("Performance")]` so CI's `--filter "Category!=Performance"` excludes it. The same category is required of any test that measures wall-clock or allocations, and of any test that takes more than **2 seconds** on a shared runner, whether or not it asserts on time. The filter is opt-in: a slow test that forgets the category does not fail, it makes every push pay for it. Snapshot 2026-10-06 (Release, 3873 filtered tests): median under 1 ms, p99 ~0.1 s — 2 s is far above that noise floor; treat this as a dated snapshot, not a live invariant. Re-measure with `dotnet test -c Release --filter "Category!=Performance" --logger "trx;LogFileName=d.trx" --results-directory TestResults` and read `duration` on each `UnitTestResult`. The trx is uploaded as the `test-durations` artefact on every CI run (authoritative for the current tree). `SlowTestCategorisationTests` fails when a test measures wall-clock or allocations without the category; it cannot see a slow test that measures nothing, which is why the 2-second rule is stated here and not only in that gate.
- **The documentation snippet gate stays in the filtered suite.** `EveryGatedBlock_CompilesWithoutErrors` took 13.6 s on the 2026-10-06 Release run, over the 2-second line, and it is not `Performance`. It compiles every gated fenced csharp block. Categorising it would make a green CI run say nothing about whether the docs still compile. It is the written exception to the 2-second rule (#545).
- **Compare distributions, not single estimates.** Warm up both routes, interleave A/B rounds, alternate which side is measured first so load drift cannot systematically penalise the first-measured route, then assert on the median ratio with a bound set well above the observed noise floor. Best-of-N taken separately per route and compared once is what made #482 flaky even in Release. The reusable implementation is `TransposeKernelProbe` (`transpose` mode) in `tests/Nivara.SimdProbe`.
- **Buffer pooling threshold**: rent arrays >1024 elements from `BufferPool` (in Extensions).
- **Default memory budget**: 1 GB (`1024 * 1024 * 1024`, `NivaraExecutionContext.cs::NivaraExecutionContext()`) for the core query pipeline, pinned by `ExecutionContextTests.Constructor_DefaultValues_SetsExpectedDefaults`. Do not confuse it with the 256 MB default owned by the IO-layer `StreamingBufferManager` (`Nivara.Extensions`), which is intentionally not wired into query execution.
- **Streaming chunk size**: `AsStream` defaults to 10,000 rows (its own parameter default). The budget-derived fallback `clamp(budget/10 ÷ 100 bytes/row, 1000, 100000)` applies when `NivaraExecutionContext.ChunkSize` is null — reachable on the public API via `AsStream(NivaraExecutionContext)` (ADR-006) or `ExecutionEngine.Execute(plan, context)` with `Strategy = Streaming`. Row-group aligned for Parquet. Full contract in `docs/STREAMING.md`.
- **Vectorization overhead threshold**: prefer only when `Length >= vectorSize * 4` (heuristic).
- **Fused expression engine**: primary path compiles `ColumnExpression` AST to cached delegates (SIMD auto-vectorized). `FusedKernel` fallback for non-compilable expressions. No boxed fallback — non-fusible expressions throw.
- **FlattenTo**: cache flattened tensor data if multiple accesses needed; use single `FlattenTo` for one-time access.
- **StreamingBufferManager**: use bounded buffer manager (in Extensions) for large datasets with memory budgets and GC triggers.
- **Vectorization checks**: verify `Vector.IsHardwareAccelerated` and type vectorizability before using SIMD kernels.
- **Unmanaged constraint**: `ColumnStorage<T>.AsTensor()` / `NivaraColumn<T>.AsTensorView()` require unmanaged `T` (`int`, `float`, `double`, `long`, `bool`, etc.).
- **Resource management**: implement object-disposed guards and dispose frames, columns, and data sources consistently.
- **Diagnostics**: preserve diagnostic context when wrapping kernel, query, optimization, and I/O failures.

## Known Issues & Follow-ups

- **Parquet round-trip**: nullable value type null preservation may degrade — investigate (high priority).
- **Zero-copy Arrow arrays**: export-only, through `ArrowConversionOptions.UseZeroCopy` — flat primitive columns (including null-bearing ones, whose validity bitmap is rebuilt) share their data buffer; import and Parquet still copy. See `ARROW-ROADMAP` Phase D.
- **Tensor interop**: investigate more efficient conversion patterns for large datasets (element-wise `Series`/`Frame` ↔ `Tensor<T>` interop still copies); `AsTensorView()` covers the flat, null-free column case.
- **NivaraSeries TopKDescending**: added in Phase 3 on `NivaraSeries<T>` (not `NivaraFrame`), returns labeled results with null-propagating scores; threshold-based optimization not yet implemented.
- **ConvTranspose2d**: no grouped convolution support; grouped transpose would require new kernel paths.
- **ConvTranspose2d**: direct scatter produces zero-padded interior positions (stride > 1); test verified numerically correct but may look unexpected.
- **BatchNorm2d**: uses generic per-element kernel (not the fused `BatchNormKernel<T>` span path); functionally correct but slightly slower than optimal.
- **PerRowLayerNorm**: delegates to `LayerNormKernel` with per-row slicing instead of a fused multi-row kernel; functionally correct but not optimal for large row counts.
- **GPU GEMM throughput**: see [tests/Nivara.GpuProbe/ILGPU.md](tests/Nivara.GpuProbe/ILGPU.md) §10.1 for the current iGPU-vs-CPU picture (shape-dependent; Laya at 512 tokens/1.4 B ties PyTorch CPU). The leading open GPU item is `BatchedAttention` (~57% of the Laya forward, #447). Historical per-kernel GEMM-tiling notes are in `tests/Nivara.PerformanceTests/README.md`.
- **Vision gap**: convolution kernels are naive nested loops with no SIMD and no parallelism; tracked as issue #457.
- **CPU-side performance**: the ~5.6× Nivara-CPU-vs-PyTorch deficit is not a GEMM problem at Laya's shapes; tracked as #458.

## Quick Reference

- **Vectorizable types (confirmed)**: `int`, `float`, `double`, `long`, `short`, `byte`, `uint`, `ulong`, `ushort`, `sbyte`, `bool` (requires unmanaged constraint)
- **Target framework**: .NET 11. SDK pinned via `global.json` (`rollForward: latestPatch`); CI reads `global-json-file`. NuGet package versions are centrally managed in `Directory.Packages.props` (CPM); project files declare `PackageReference` without `Version`. Treat version bumps as reviewed commits.
- **Common deps (Extensions only)**: CsvHelper, Apache.Arrow, Parquet.Net, Microsoft.ML, Microsoft.Extensions.AI.Abstractions, Streamix, System.Numerics.Tensors and other integration packages are exact-pinned in `Directory.Packages.props`; read that file for current versions.
- **Useful helpers**: `ColumnDiagnostics`, `DiagnosticsTracker`, `ColumnStorageFactory.IsVectorizable<T>()`, `NivaraColumn.CreateFromNullable<T>(T?[])`, `Tensor.Create(array)` + `FlattenTo(buffer)`, `KernelSelector.DetermineKernelType()`, `SGD<T>`, `Adam<T>`, `AdamW<T>`, `Linear<T>`, `Sequential<T>`, `Module<T>.StateDict()`, `Module<T>.LoadStateDict()`, `TrainingLoop<T>`, `DataParallelTrainer<T>`, `ModelSerializer`, `Loss<T>`/`Reduction`, `Activation.Gelu`, `ReverseGradOperations.Gelu`
- **AutoDiff type constraint**: `IFloatingPointIeee754<T>` (float, double, Half, BFloat16) — ADR-001 non-nullable domain
- **Storage**: single `ColumnStorage<T>` for all types (sole-owner `T[]` + optional `bool[]` null mask; zero-copy Slice; lazy `AsTensorView()`); vectorization decided by `KernelSelector`
- **Null handling**: explicit boolean masks, no NaN-based semantics
- **Query execution**: lazy by default, multiple strategies (eager, streaming, parallel)

## Architectural Decisions (ADRs)

See `docs/adr/` for recorded decisions:

- **ADR-001** (`docs/adr/001-autodiff-nonnullable-domain.md`): AutoDiff is a non-nullable domain. Null boundary enforced at domain entry points (`NivaraColumn<T>` → `ReverseGradTensor<T>` conversion). All AutoDiff ops assume non-null data. Storage layer remains nullable.
- **ADR-002** (`docs/adr/002-autodiff-span-boundary.md`): AutoDiff uses span-based boundaries. All ops are span-ified with `TensorPrimitives`.
- **ADR-003** (`docs/adr/003-batch-fused-ops-not-rank-n-primitives.md`): Batch fused ops preferred over rank-N primitives.
- **ADR-004** (`docs/adr/004-fused-expression-engine-kernel-ir-span-backends.md`): Fused expression engine uses kernel IR with span backends.
- **ADR-005** (`docs/adr/005-snippet-gate-authoring-contract.md`): Read before editing a fenced ```csharp block in a gated doc, or adding one. Each fence compiles alone; `<!-- gate -->` keys are `mode`/`preamble`/`locals`/`exclude`/`reason`; `preamble:` resolves to exactly one namespace, one namespace per name.
- **ADR-006** (`docs/adr/006-streaming-memory-budget-exposure.md`): The streaming memory budget is exposed through a context-taking `AsStream(NivaraExecutionContext)` overload (the strategy stays internal); the bare `AsStream()` keeps its 10,000-row default, and the caller's context is cloned before execution.
- **ADR-007** (`docs/adr/007-byte-wise-null-mask-fast-path.md`): The byte-wise `ReadOnlySpan<bool>` null mask is the canonical validity representation in core; bit-packed validity, and the polarity inversion it needs, exist only at the Arrow boundary. A span-first `ArrowValidityMask` helper exists and is unit-tested, but the boundary conversion is still element-wise until `ArrowInterop` calls it.
- **ADR-008** (`docs/adr/008-symbol-anchored-citations.md`): Documentation citations anchor to source symbols (e.g. `src/Nivara/Storage/ColumnStorage.cs::AsSpan()`) instead of line numbers. The gate resolves symbols with Roslyn (cached per file); signatures are appended only to disambiguate overloads. Line-number form retired after migration.
- **ADR-009** (`docs/adr/009-metrics-mergeable-accumulator.md`): Metrics gain public mergeable accumulators (`ConfusionMatrixAccumulator<TLabel>`, `RegressionAccumulator`) for streaming, partitioned and cross-epoch use; reduction is by ascending chunk index, regression accepts a stated one-pass precision bound, and diagnostics record once per finalisation rather than per chunk.
- **ADR-010** (`docs/adr/010-chunk-count-growth-policy-on-concat.md`): Concat coalesces adjacent chunks whose combined length is at or below 10,000 rows (`ColumnFilterHelper.ConcatCoalesceMaxChunkRows`); Arrow import/export is exempt because it uses `FromChunkStorages` and must preserve per-column chunk counts.
- **ADR-011** (`docs/adr/011-public-api-gate-and-planning-surface.md`): PublicApiAnalyzers plus package validation gate the public surface; the query-planning model (`IQueryOperation`/`IQuerySource`/`QueryPlan`/`ToQueryPlan`) is internal, `ColumnExpression` remains a public expression value type with no public/protected `ResultType` setter, and `AggregationFunction` remains a supported extension seam.
- **ADR-012** (`docs/adr/012-native-training-mixed-precision-contract.md`): Defines the Tier A mixed-precision native-training contract (native BF16/F16 storage at rest, F32 compute, F32 master/optimizer state for trainable native weights, post-step sync), defers Tier B narrow-compute training, and sets API/checkpoint/proving-ground acceptance gates for #1558-#1565.

## Agent Framework Workflow Patterns

See the "Agent Framework integration patterns" section of `samples/NivaraChat/README.md` for Nivara-specific integration notes from the NivaraChat sample.
