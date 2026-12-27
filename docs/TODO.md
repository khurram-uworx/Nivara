# Request-scoped embedding cache (#2103)

Follow-up foundation for #1926. Land the helper and a usage showcase. Do not wire it into `VdmDecisionClient`.

As each task executes, if deferred work or a concern appears outside this plan, record it here and ask the human before opening a GitHub issue. This session's instruction is to share follow-ups and file them only after an OK.

## GitHub issues log

- [ ] #1926 — wire the helper into `VdmDecisionClient` (already open; out of scope here)
- [ ] #2102 — research note PR still open; this branch does not depend on that file being on `main`

## Problem

`OutcomeStore.EmbedAsync` does not memoize. `VdmDecisionClient.GetDecisionAsync` embeds the state text once, then each question gets a new `VdmChoiceContext` whose delegate calls `store.EmbedAsync` directly. Duplicate option or question text inside one decision is embedded again. A cache on the context is not shared across questions. The store outlives the request, so the cache must not live there.

#1926 needs that reuse, a lifetime that ends when the call returns, cancellation that does not poison a later call, and unchanged decision results. This change only adds the helper a reader can copy. The client stays unchanged, so decision results stay unchanged.

## Proposed changes

1. Pin `Microsoft.Extensions.Caching.Memory` at 11.0.1 in `Directory.Packages.props` (same patch as `Microsoft.Extensions.DependencyInjection` and `Microsoft.Extensions.Hosting`; NuGet published 11.0.1 on 2026-12-08). Reference it only from `src/Nivara.Extensions/Nivara.Extensions.csproj`. Restore updates `src/Nivara.Extensions/packages.lock.json`. Name the lock-file closure in the PR. This is an addition, not a package-validation break.

2. Add a request-scoped cache configured with the Microsoft builder pattern. Learn's `Use*` / `Add*` methods return the builder so calls chain (`UseOrleans`, `AddOptions<T>`, `AddMemoryCache`). This is not DI registration: `AddMemoryCache` would publish a shared `IMemoryCache`, and a shared cache is a shared cache. `UseBlas` is only a local name example, not the model.

```csharp
using var cache = new RequestEmbeddingCacheBuilder(profile)
    .UseMemory()
    .Build();

using var adapted = new RequestEmbeddingCacheBuilder(profile)
    .Use(callerStore)
    .Build();
```

- `IEmbeddingCacheStore` is the adaptation seam (`TryGetValue` / `Set`). Keys are opaque equality values, not concatenated strings. A caller-supplied store is not disposed.
- `UseMemory` is an extension, so another assembly can add its own `Use*` without changing the builder. It owns a `MemoryCache` created with `new MemoryCache(new MemoryCacheOptions())`. No expiration. `SizeLimit` is rejected because Learn says a size limit requires every entry to set a size.
- `new RequestEmbeddingCache(profile)` remains the owned-memory shortcut.
- Lookup is `TryGetValue`. On a miss, call the delegate with the caller's token. `Set` only after that call returns. Do not call `GetOrCreateAsync`. Do not cache the `Task`. Do not lock across the embed.

- Key is an `internal` nested equality type of `EmbeddingProfile.Tag` plus the text, ordinal `Equals` and `GetHashCode`. Not public. `internal` rather than `private` so `Nivara.Tests` can pin equality directly. A shared custom store also proves two profiles whose joined strings collide do not share a vector.
- Null profile, null text, and null embed delegate throw. Do not trim. Store the `ReadOnlyMemory<float>` as given.
- After `Dispose`, the same instance throws `ObjectDisposedException`. A new cache misses. Do not re-embed on a disposed instance.
- XML docs. `PublicAPI.Unshipped.txt` entries for the public surface only.

3. Tests in `tests/Nivara.Tests/Vdm/RequestEmbeddingCacheTests.cs`:

- Same profile and text: one successful embed; the second call does not call the delegate.
- A second cache misses. A new cache after the first is disposed misses. The disposed instance throws.
- A cancelled embed is not stored. A later call with a fresh token embeds and succeeds.
- A thrown embed is not stored. A later call succeeds.
- `Set` seeds a vector. The following get does not call the delegate.
- `" hello"` and `"hello"` differ. `"Hello"` and `"hello"` differ.
- Key collision: `EmbeddingProfile("p", "q", 1, "r")` plus `s:2:t` (tag `p:q:r:1`) and `EmbeddingProfile("p", "q", 2, "r:1:s")` plus `t` (tag `p:q:r:1:s:2`) join to the same `:` string and must not compare equal.

4. Usage showcase in `docs/DECISION-MODELS.md`, ungated, next to the existing VDM block. The example uses `RequestEmbeddingCacheBuilder.UseMemory()`, embeds two identical strings, seeds a known vector, disposes, and says `VdmDecisionClient` does not use the cache yet. Prose names `Use` / `IEmbeddingCacheStore` without a second fence. Do not add the file to `GatedDocuments`. Bump the snippet inventory from 148 ungated / 267 total to 149 / 268 and extend the arithmetic comments. Do not link `docs/research/CACHING.md` and do not add a symbol citation, so the citation and document-reference pins stay put. Re-check `DocsCoveragePins` at review and revise only if a scanned reference was actually added.

## Out of scope

- `VdmDecisionClient`, `VdmChoiceContext`, either cosine head, `OutcomeStore`.
- Process-wide or DI-shared cache. Batching hook. Probe projects. Scratch projects.

## Blast radius

- New type. No existing symbol changes behavior. Downstream callers of `EmbedAsync` and `EmbedTextAsync` are untouched, so decision results cannot change.
- New package reference on `Nivara.Extensions` only. On net11.0 the package has an empty NuGet dependency group, so the lock file records no transitive packages.
- Docs: one new ungated fence. Snippet inventory moves. Coverage pins move only if a `docs/*.md` link or citation is added.
- Tests: new fixture under `Nivara.Tests.Vdm`. Existing VDM tests should stay green because the client is unchanged.

## Verification

- Re-fetch Learn pages for `MemoryCache`, `TryGetValue`, and `Set` before writing those calls. Do not decompile the package.
- `dotnet format Nivara.slnx whitespace` and `--verify-no-changes --no-restore`.
- Targeted Release tests, authorized by the human for this session: `FullyQualifiedName~Nivara.Tests.Vdm` and `FullyQualifiedName~Nivara.Tests.Docs`.
- Not the full suite.

## Planned commits

1. `docs: plan request-scoped embedding cache in TODO.md`
2. `Add Microsoft.Extensions.Caching.Memory 11.0.1 to Extensions`
3. `Add RequestEmbeddingCache for one disposed embedding scope`
4. `Show RequestEmbeddingCache in DECISION-MODELS`
5. Review fixes, if any, as their own commits.
6. `docs: remove TODO.md — plan executed` only after both G2 reviews clear.

## Grounding notes

G1, 2026-12-27, microsoft-learn MCP. No new decision. The human already asked to implement this plan.

- `MemoryCache(IOptions<MemoryCacheOptions>)` is the constructor. `MemoryCacheOptions` implements that options interface. Learn samples use `new MemoryCache(new MemoryCacheOptions())`. Do not set `SizeLimit`. The API page still labels the package v11.0.0; NuGet has 11.0.1.
- `CacheExtensions.TryGetValue<TItem>(IMemoryCache, object, out TItem?)` returns false on a miss.
- `CacheExtensions.Set<TItem>(IMemoryCache, object, TItem)` stores a value with no expiration. Use that overload, not the options, change-token, or time overloads.
- `GetOrCreateAsync` takes `Func<ICacheEntry, Task<TItem>>` and has no `CancellationToken`. Do not call it.
- Code-memory impact of `OutcomeStore.EmbedAsync` is only the store's own nearest-outcome methods. This change does not touch them.
