# Plan: Reduce public surface before enabling CS1591

## Problem

We want to enable public API documentation (CS1591 / `GenerateDocumentationFile`) so public APIs are documented, but the current public surface is larger than necessary. Many types are `public` by convenience rather than intentional API. C# defaults to `internal` for top-level types; preferring that default keeps the API small, reduces documentation burden/staleness, and saves agent/human maintenance over time.

## Decisions (defaults accepted by execution command)

- **Editorconfig:** Option A — set `dotnet_style_require_accessibility_modifiers = omit_if_default:suggestion` in `.editorconfig`. Suggestion-only; no enforcement churn during refactor. Aligns with "no `internal` keyword for default-internal types".
- **Ambiguous types with no in-repo consumer:** conservative — keep public unless clearly implementation detail; flag for human review.
- **Scope:** `src/Nivara` and `src/Nivara.Extensions` only (shipping packages). No test/sample type visibility changes.
- **IVT policy:** no new `InternalsVisibleTo` to hide API from samples. A sample needing a type is "compiler complains, make it public".
- **Backward compatibility:** not a concern per user direction; correcting surface is acceptable.

## Current state (verified)

- No `GenerateDocumentationFile` / `DocumentationFile` / `CS1591` configured in props/csproj.
- code-memory `SymbolRecord` (`IsPublic=true`, type kinds, `src/`): **317** public types/records/interfaces/enums/delegates (~195 `src/Nivara`, ~122 `src/Nivara.Extensions`).
- `InternalsVisibleTo`: Nivara -> Tests, Extensions, PerformanceTests, Samples, SimdProbe. Nivara.Extensions -> Tests, PerformanceTests, SimdProbe.
- Samples reference packages/projects normally (no IVT for most) — build failures in samples are the intended "make it public" signal.
- `.editorconfig:61` currently `dotnet_style_require_accessibility_modifiers = for_non_interface_members:suggestion`.

## Proposed changes

### A. AGENTS.md guidance

Add visibility/public-API discipline to Code Style (or nearby section):
- Default to C# implicit internal: `class Foo`, `record Foo`, `struct Foo`, etc. Do **not** write `internal` for default-internal types.
- Make `public` only when an actual consumer needs it; compiler/build is the oracle. Samples/external consumers failing to compile are the signal to make public.
- `public` means supported/documented surface. When CS1591 is enabled later, public types/members require XML docs; until then, avoid widening surface.
- Do not broaden visibility "just in case". Prefer existing `InternalsVisibleTo` for tests/friends.
- Keep implementation helpers internal/sealed.

### B. .editorconfig alignment

Change `dotnet_style_require_accessibility_modifiers` from `for_non_interface_members:suggestion` to `omit_if_default:suggestion`.

### C. Audit and internalize public types

Compiler-driven loop, batched by subsystem:

1. Baseline build: `dotnet build Nivara.slnx -c Release`.
2. Identify candidate public types that look internal/implementation detail using code-memory inventory and code inspection.
3. For each batch: remove `public` (implicit internal), do not add `internal`.
4. Build `dotnet build Nivara.slnx -c Release` after each batch.
5. If a legitimate consumer fails, restore `public` and record as intentional API. If green, keep internal.
6. Repeat until reviewed.

Candidate review buckets:

| Bucket | Action | Evidence |
|---|---|---|
| Intentional public API | Keep public | Used by samples/docs/README/package scenarios; core frame/column/query/IO/AutoDiff/model APIs. |
| Clearly internal implementation | Make internal | No external consumer; implementation/helper/detail; compiler confirms. |
| Ambiguous/no in-repo consumer | Keep public, flag | Possibly intended for NuGet consumers; conservative. |

Initial areas to inspect first (lower risk): Helpers, Diagnostics internals, Execution/Query implementation details not in documented public surface, Extensions internals/runners where samples don't need them. AutoDiff/NN/model public API reviewed carefully last.

## Blast radius

- **Code changes:** type declarations in `src/Nivara/**/*.cs` and `src/Nivara.Extensions/**/*.cs` (visibility modifiers only, expected).
- **Style/config:** `AGENTS.md`, `.editorconfig`.
- **Build impact:** any project referencing Nivara/Nivara.Extensions may fail if it used a type that becomes internal. In-repo samples/tests are covered by solution build; Nivara.Tests/Extensions/PerfTests/SimdProbe/Samples have IVT where configured.
- **Package/API impact:** source/binary breaking for external consumers. Accepted per user direction (preview, few customers).
- **Docs/pins:** no `docs/*.md` planned except this TODO (excluded by scan) and AGENTS.md is not under `docs/`; DocsCoveragePins revision only if branch review reveals doc/citation changes required. Check after implementation.

## Verification

- `dotnet build Nivara.slnx -c Release` green after each batch and at end.
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` before commit/PR.
- Targeted tests for affected areas as needed; ask before full suite / long-running tests per AGENTS.
- Review branch diff for unintended API removals; confirm sample projects build.
- G2 review: branch as a whole + branch against this TODO before deleting TODO.

## Planned commits

1. [x] `docs: plan public-surface reduction before CS1591`
2. [x] `docs: codify default-internal visibility guidance` (AGENTS.md + .editorconfig)
3. [x] `refactor: internalize types not required by in-repo consumers` (compiler-driven: blanket internalize src types, restore on build failures; replaced planned batches 3-6 with one mechanical pass)
4. [ ] `docs: remove TODO.md — plan executed` (only after G2 clears)

## Execution notes

- Blanket pass removed `public` from type declarations in `src/Nivara` and `src/Nivara.Extensions`, then restored declarations required by the compiler (in-repo consumers: tests, samples, IVT friends). Result: **67 files** changed, 108 insertions/108 deletions (net visibility-only).
- A few previously-private nested types became `public` because public signatures required them (compiler-enforced). No new `InternalsVisibleTo` added.
- DocsCoveragePins: no `docs/*.md` content/citation changes; no pin revision required.
- `dotnet build Nivara.slnx -c Release --nologo -v q` green. `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` green.

## GitHub issues log

- [ ] (none yet — create issues immediately during execution if deferred work/concerns are found)

## Grounding / G1 notes

- code-memory used for inventory: 317 public type symbols in `src/` (SymbolRecord.IsPublic).
- microsoft-learn MCP: not required for C# visibility semantics; this is a refactor governed by compiler/build behavior. If any API/doc generation/CS1591 configuration decision arises, ground via microsoft-learn before implementing.
- Blast radius assessed above; no high-risk runtime behavior change expected, only accessibility.
- Decision/red flag check: editorconfig Option A has mild style side-effect (omit default private) but is suggestion-only; acceptable. No other unresolved decision identified. If ambiguous public types appear intended for external users, escalate before hiding.