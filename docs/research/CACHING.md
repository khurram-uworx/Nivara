# Microsoft.Extensions.Caching and a Nivara request cache

Captured 2026-12-27 from Microsoft Learn and the VDM call sites in this workspace. This is a research note, not a runtime change.

> Status: research. A later change should add a small request-scoped helper in `Nivara.Extensions` and show how to use it. Wiring that helper into `VdmDecisionClient` is a separate follow-up ([#1926](https://github.com/khurram-uworx/Nivara/issues/1926)). Do not treat this note as permission to put a process-wide cache inside `OutcomeStore`.

## For the implementing agent

Read this note, then confirm the Caching Extensions surface with the **microsoft-learn MCP**. Do not reverse-engineer `Microsoft.Extensions.Caching.Memory`, `Microsoft.Extensions.Caching.Abstractions`, or `Microsoft.Extensions.Caching.Hybrid` from the package, from Reference Source, or from a throwaway probe.

Use the tools in this order:

- `microsoft_docs_search` for the API or behavior in doubt.
- `microsoft_docs_fetch` on the page the search returns, before writing a call.
- `microsoft_code_sample_search` with `language: csharp` when a call shape is needed.

The signatures and lifetime rules below were taken from those pages on 2026-12-27. Re-fetch before coding if a signature, option, or key-length rule is about to be called. A sample in this note is not a substitute for the current page.

Do not add a mode to `tests/Nivara.SimdProbe`, `tests/Nivara.PerformanceTests`, or `tests/Nivara.GpuProbe`. Those harnesses answer kernel, GPU, and benchmark questions. This one does not. Do not leave a scratch project behind. The contract to prove is the helper's own: a successful embed is stored, a cancelled or failed embed is not, and disposing the cache ends the scope. That belongs in an NUnit test, not a new probe.

## What Learn documents

[Caching in .NET](https://learn.microsoft.com/dotnet/core/extensions/caching) describes three DI services, not a per-call memo:

| Package | Role | Fits a single decision request? |
|---|---|---|
| `Microsoft.Extensions.Caching.Memory` | In-process `IMemoryCache` / `MemoryCache`. Expiration, eviction, optional size limit. | Only if the caller creates an instance and disposes it with the request. The app's shared `IMemoryCache` does not. |
| `Microsoft.Extensions.Caching.Hybrid` | `HybridCache`. L1 plus optional L2, stampede coordination, tags, serialization. Registered with `AddHybridCache()`. | No. It is a long-lived service. The stock implementation also limits keys. |
| `Microsoft.Extensions.Caching.Distributed` | Out-of-process cache for more than one server. | No. Embeddings for one in-process decision do not need a network round trip. |

There are two `MemoryCache` types. This note means `Microsoft.Extensions.Caching.Memory.MemoryCache`, not `System.Runtime.Caching.MemoryCache`.

Nivara.Extensions does not reference any of those packages today. `Directory.Packages.props` pins `Microsoft.Extensions.AI` 11.1.0, `Microsoft.Extensions.AI.Abstractions` 11.1.0, `Microsoft.Extensions.DependencyInjection` 11.0.1, `Microsoft.Extensions.Hosting` 11.0.1, and `Microsoft.Extensions.VectorData.Abstractions` 11.1.0. The Learn API pages viewed for this note report `Microsoft.Extensions.Caching.Memory` and `Microsoft.Extensions.Caching.Abstractions` at v11.0.0. Confirm the published 11.0 patch before adding a `PackageVersion`. Prefer the same patch as `Microsoft.Extensions.DependencyInjection` if that version restores. `Nivara.Extensions` restores with a lock file (`src/Nivara.Extensions/packages.lock.json`).

## API facts that matter here

Re-fetch these before relying on them:

- [CacheExtensions](https://learn.microsoft.com/dotnet/api/microsoft.extensions.caching.memory.cacheextensions?view=net-11.0) — `Get`, `TryGetValue`, `Set`, `GetOrCreate`, `GetOrCreateAsync`.
- [GetOrCreateAsync](https://learn.microsoft.com/dotnet/api/microsoft.extensions.caching.memory.cacheextensions.getorcreateasync?view=net-11.0) — factory is `Func<ICacheEntry, Task<TItem>>`. No `CancellationToken` parameter.
- [Cache in-memory in ASP.NET Core](https://learn.microsoft.com/aspnet/core/performance/caching/memory?view=aspnetcore-11.0) — a shared `IMemoryCache` is a shared cache; `SizeLimit` has no unit and every entry must set a size when a limit is set; `MemoryCache` is documented as thread-safe.
- [HybridCache library](https://learn.microsoft.com/aspnet/core/performance/caching/hybrid?view=aspnetcore-11.0) — `AddHybridCache()`, stampede rule, key guidance, custom implementations.
- [HybridCache.GetOrCreateAsync](https://learn.microsoft.com/dotnet/api/microsoft.extensions.caching.hybrid.hybridcache.getorcreateasync?view=net-11.0) — the factory can take a `CancellationToken`.

`GetOrCreateAsync` on `IMemoryCache` is the sample people copy, and it is the wrong call for this use. The documented factory cannot receive the caller's token, so it cannot meet "cancellation does not poison the cache" by itself. Do not discover the failure mode by decompiling the extension. Call `TryGetValue`, embed with the caller's token, and `Set` only after that call returns. A thrown or cancelled embed is then absent because nothing was stored.

`HybridCache.GetOrCreateAsync` does take a token. Learn says one `HybridCache` instance runs the factory once per key, other callers on that instance wait, and the factory token is cancelled when every waiter has cancelled. That is a real stampede API. It is still the wrong type to implement or to inject here:

- The concrete service is registered with `AddHybridCache()` and lives for the process. A field on `VdmDecisionClient` would keep embeddings after `GetDecisionAsync` returns.
- Learn says the default implementation restricts keys to 1024 characters, and longer keys skip the cache. Question and option text are not bounded to that.
- Learn says not to use raw caller text as a cache key on a long-lived cache (flooding). A handful of strings inside one disposed request is a different threat model.
- The stock path serializes values for L2. These vectors are already `ReadOnlyMemory<float>`.
- Learn welcomes a custom `HybridCache` (FusionCache is the example) for an app that replaces the DI cache service. Subclassing it so nobody calls it does not make the helper more familiar. Exposing it would couple Nivara's supported surface to Caching.Abstractions and invite `Set` / `Remove` / tag invalidation to change later decision results.

## What Nivara does today

`OutcomeStore` is constructed with one `IEmbeddingGenerator<string, Embedding<float>>` and one `EmbeddingProfile`. `EmbeddingProfile.Tag` is `Model:Revision:Representation:Dimensions`. `EmbedAsync` calls `GenerateAsync` with a one-element batch and returns the first vector. It does not memoize.

`VdmDecisionClient.GetDecisionAsync` turns the request into text, embeds that state text once, then answers each question in order. `DecideDistributionAsync` builds a new `VdmChoiceContext` per question. The context's embed delegate calls `store.EmbedAsync` directly. A cache stored only on the context object is not shared across questions in the same request.

`EmbedTextAsync` rejects null and forwards the text and token. The only production callers are `VdmCosineAbstentionChoiceHead` and `SilkVdmCosineAbstentionChoiceHead`. Each embeds every option (description, or the id when the description is blank), then the question instructions. They do not re-embed the state text; that vector is already `StateEmbedding`. Linear, nearest-outcome, composite, and SpaceOps heads do not call `EmbedTextAsync`. A helper behind the delegate still covers a custom head without changing those types.

`VdmChoiceContext`'s constructor is internal. The decision client is the only production builder. Tests in `tests/Nivara.Tests/Vdm/` construct contexts too.

[#1926](https://github.com/khurram-uworx/Nivara/issues/1926) asks for duplicate text inside one decision request to be reused, for the cache to die with the request, for cancellation not to poison a later call, and for results to stay the same. It also says repeated requests re-embed today. That sentence describes the cost. The proposed lifetime is still the request, not the process. A second `GetDecisionAsync` on the same client must miss.

## Use cases in this repo

**Request-scoped embedding memo (do this first).** One profile, one embed delegate, a short list of repeated strings, disposed when the work ends. The first product consumer is #1926: one cache created in `GetDecisionAsync`, seeded with the state vector already computed, and closed over by every `VdmChoiceContext` for that call. Land the helper and a usage example before that wiring, so the showcase is not hidden inside the decision client.

**Any other caller that already holds an `EmbeddingProfile` and can dispose a scope.** A sample or a test that embeds the same option text twice. The helper should take the embed delegate from the caller. It should not replace `OutcomeStore.EmbedAsync`, because the store outlives the request.

**Not these.** A process cache inside `OutcomeStore` (leaks across calls, and a later profile change would be invisible if the key omitted the tag). The host's shared `IMemoryCache` (Learn warns that a shared cache is shared, including size accounting). `HybridCache` as an L2 for decision text. The NivaraChat RAG file caches (those persist an index; they are not a request memo). Kernel or GPU caches.

## Recommended shape

A small public sealed type in `Nivara.AI`, suggested name `RequestEmbeddingCache`, constructed with an `EmbeddingProfile`. It owns a `MemoryCache`. The caller disposes it. No DI registration. No `IMemoryCache` parameter.

The key is a private equality type, not a concatenated string. Compare `EmbeddingProfile.Tag` and the text with ordinal equality. Joining them with `:` collides: profile `model:rev` plus text `rep:4:hello` and profile `model:rev:rep` plus text `4:hello` become the same string. Inside one request the store cannot change, but the tag in the key is what makes "respect the profile" visible, and it keeps two profiles from sharing a vector if a caller ever reused one cache incorrectly.

Algorithm:

- `TryGetValue` on the key. A hit returns the stored `ReadOnlyMemory<float>`.
- On a miss, call the embed delegate with the caller's `CancellationToken`. Do not hold a lock across that call.
- `Set` only after the delegate returns. Cancellation and failure propagate and leave the key absent.
- Do not cache the `Task`. A cancelled task stored under the key is how a later call observes the failure.
- `MemoryCache` is documented as thread-safe. Two concurrent misses may embed twice and both `Set`. That does not change the vector for a deterministic embedder, and it does not poison the entry.
- No sliding expiration, no absolute expiration, and no `SizeLimit`. Expiration or eviction during the request would change a later lookup into another embed. Learn says a size limit requires every entry to set a size. Disposal is the bound.
- Null text throws. Do not trim. The cosine heads already choose description versus id before they embed.
- `Set` is public so the caller can seed a vector it already paid for (the state embedding). A later `TryGet` of that same text hits.

This is the familiar Caching Extensions pair (`TryGetValue` / `Set`) on an independent `MemoryCache`, which is the pattern Learn shows for a cache that must not be the app's shared instance. The community-facing part is those types and that lifetime, not a homemade `HybridCache`.

Public surface means XML docs and an entry in `src/Nivara.Extensions/PublicAPI.Unshipped.txt`. Adding the package makes `Microsoft.Extensions.Caching.Memory` a transitive dependency of `Nivara.Extensions`. That is intentional and should be named in the PR. It is not a break against the package-validation baseline; it is an addition.

## Usage showcase, then #1926

The helper's first change should include a short example a .NET reader can copy, and a test that counts embedder calls. `docs/DECISION-MODELS.md` is the natural place for the example: it already shows the MEAI/MEVD composition and is ungated. The example should say `VdmDecisionClient` does not use the cache yet. If the example is a fenced `csharp` block, update the snippet-inventory arithmetic. Do not mark the research note, or that example, as a gated snippet.

#1926 then creates one `RequestEmbeddingCache` per `GetDecisionAsync`, seeds the state text, and passes one closure into every context. Heads stay unchanged. A second call on the same client constructs a new cache and embeds again. That session should not redesign the helper.

## What was not measured

No probe was run. Plan mode blocked a throwaway project, and none of the existing probe projects can host a Caching Extensions question. This note does not claim that `GetOrCreateAsync` stores a cancelled entry. It avoids that method because the documented signature has no `CancellationToken`. Do not add a probe to settle an API this design does not call.
