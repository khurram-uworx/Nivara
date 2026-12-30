# Issue 2139 — Clarify internal GGUF raw-path mode naming

## GitHub issues log

- [ ] #2139 — clarify internal GGUF raw-path mode naming (q4kWeights/Q4K mode) (this plan)

Reminder: as each task executes, if you find deferred work or a concern outside this plan, create a tracked issue immediately via `gh issue create --repo khurram-uworx/Nivara` and record its number here. Do not rely on memory or wait until the end of the plan.

## Problem

Issue #2139. After #2134 / PR #2137 generalized the Silk GGUF raw-load API (`OpenGguf`) so decoder-supported tensor types are covered end-to-end, internal naming is still historically Q4K-specific:

- `SilkQwenGpuRunner` uses `q4kWeights` / `q4kRawBuffers` to mean "GGUF raw quantized path is active".
- `SilkWeightQuantization.Q4K` is the public enum member selecting that mode (name is historical).
- BF16/F16 runner constructors throw "Native GGUF Q4_K runner construction..." for the same raw-path constraint.
- An internal `FromGgufQ4K` wrapper duplicates `FromGguf`.

This is easy to misread when extending the GGUF path. No behavior change intended.

## Grounding / constraints (G1)

- Grounded via code-memory MCP (SymbolRecord lookups for `SilkWeightQuantization`, `OpenGguf`/`OpenGgufQ4K`, `SilkQwenGpuRunner`, `q4kWeights`) + source reads.
- `SilkWeightQuantization.Q4K` is public and shipped (`src/Nivara.Extensions/PublicAPI.Shipped.txt` entry `Nivara.Silk.SilkWeightQuantization.Q4K = 3 -> Nivara.Silk.SilkWeightQuantization`). Renaming it would be a public API break; issue says prefer internal-only rename / keep public API compatibility. **Decision:** keep enum member name/value; clarify XML doc only.
- `OpenGgufQ4K` public wrapper must remain (issue constraint).
- `q4kWeights` is internal field (28 usages across `SilkQwenGpuRunner.cs`, `SilkQwenGpuRunner.Bf16.cs`, `SilkQwenGpuRunner.F16.cs`) — safe to rename.
- `q4kRawBuffers` is internal, always null / never populated (dead placeholder) — rename for consistency (no behavior change).
- `FromGgufQ4K` is internal static wrapper with no callers (grep-confirmed) — remove (redundant; `FromGguf` exists and is the canonical internal factory).
- Type-specific names must NOT change: `GgmlType.Q4_K`, `GemmQ4K`/`RmsNormGemvQ4K*` kernel names, `block_q4_K` type facts.
- No tests pin BF16/F16 "Native GGUF Q4_K runner construction..." message (grep-confirmed). Tests do pin public enum name/value and QuantizationKnob "q4k" CLI value — unaffected because public enum stays.
- No docs/citations/ADR changes expected; DocsCoveragePins should not need revision.

## Blast radius

- `src/Nivara.Extensions/Silk/SilkWeightQuantization.cs` — XML doc comment only (public member name/value unchanged).
- `src/Nivara.Extensions/Silk/SilkQwenGpuRunner.cs` — rename internal field `q4kWeights` -> `ggufRawWeights`; rename `q4kRawBuffers` -> `ggufRawBuffers`; remove unused `FromGgufQ4K` wrapper; update internal comments/messages that call the raw path "Q4K".
- `src/Nivara.Extensions/Silk/SilkQwenGpuRunner.Bf16.cs` — rename field usages; update misleading exception message.
- `src/Nivara.Extensions/Silk/SilkQwenGpuRunner.F16.cs` — rename field usages; update misleading exception message.
- `src/Nivara.Extensions/Silk/SilkQwenSession.cs` — no code rename needed (uses public enum name / already says "raw GGUF path"); verify comments remain accurate.
- `src/Nivara.Extensions/PublicAPI.Shipped.txt` — unchanged (public surface unchanged).
- Tests: no semantic changes expected. Existing tests referencing `SilkWeightQuantization.Q4K` remain valid.

Risk: low. Internal-only renames + comment/message clarification. No dispatch/diagnostic weakening.

## Proposed changes

1. Rename `q4kWeights` -> `ggufRawWeights` in all 3 runner partials (mechanical).
2. Rename `q4kRawBuffers` -> `ggufRawBuffers` in all 3 runner partials (mechanical).
3. Remove unused internal `FromGgufQ4K` wrapper (no callers); keep `FromGguf`.
4. Update enum XML doc (`SilkWeightQuantization.cs`) to describe GGUF raw quantized path / mixed decoder-supported tensor types; keep `Q4K` name/value.
5. Update BF16/F16 ctor exception messages from "Native GGUF Q4_K runner construction..." to "GGUF raw quantized runner construction..." (clearer, still loud).
6. Update any remaining internal comments in runner that call the mode "Q4K" when they mean raw GGUF path (without touching type-specific Q4_K references).

## Verification

- `dotnet build Nivara.slnx -c Release` (confirm no compile errors after rename).
- Targeted tests (ask before running): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkQwenGgufQ4KPlumbingTests|FullyQualifiedName~SilkQwenGgufSyntheticDiagTests|FullyQualifiedName~QuantizationKnobTests"`
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` before push/PR.
- Confirm DocsCoveragePins does not need revision (no docs/citations/ADR changes).

## Planned commits

1. `docs: plan issue 2139 GGUF raw-path naming cleanup in TODO.md`
2. `refactor: clarify Silk GGUF raw quantized path naming` (internal renames + doc/message cleanup)
3. `docs: remove TODO.md — plan executed` (only after G2 reviews clear)
