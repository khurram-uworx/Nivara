# Plan: Silk chat greedy decode uses device argmax (issue #1768)

## Problem

Issue #1768 (`khurram-uworx/Nivara`, Open, Nice-to-Haves): the NivaraChat Silk-only PEFT showcase (`--qwen ecommerce-extract`, PR #1767) runs Qwen2.5-0.5B-Instruct + an Ionio PEFT LoRA adapter on Silk/OpenCL and produced ~2.3 tok/s for a short greedy extraction (20 tokens, 8676 ms; model ready 41103 ms). Correctness is fine; the perf issue is greedy decode overhead.

For greedy generation (`temperature == 0`, showcase default) the Silk Qwen path still computes/selects tokens via full-logits download:

- `samples/NivaraChat/Qwen/SilkQwenChatClient.cs` builds `CausalLmOps` with `ForwardPrefill`/`ForwardCached` and copies the last vocab slice into a new array (`LastVocab()` -> `ToArray()`).
- `samples/Nivara.Samples/Chat/Shared/CausalLmGenerator.cs` / `CausalLmChatClientBase` consume logits for sampling/selection.
- But `src/Nivara.Extensions/Silk/SilkQwenSession.cs` / `SilkQwenGpuRunner.cs` already expose device argmax APIs (`ForwardPrefillArgmax`, `ForwardCachedArgmax`) and the runner has a reused logits/argmax path for cached argmax (downloads only partial argmax buffers, not vocab logits).

Same shape exists for `samples/NivaraChat/SmolLM/SilkSmolLMChatClient.cs` (session/runner also expose argmax APIs).

Net cost on greedy cached decode (per token): full forward logits materialized/downloaded as `float[]` + per-token last-vocab slice/copy + CPU argmax, despite `temperature <= 0` meaning argmax-only selection (`TokenSampling.Sample` already returns ArgMax at temp<=0).

## Acceptance criteria (from issue)

- [ ] Greedy Silk Qwen decode uses device argmax/token-id path (no full-vocab logits download per token).
- [ ] Non-greedy/sampling behavior unchanged.
- [ ] Existing Silk Qwen/SmolLM tests pass; add/adjust targeted test or micro-benchmark evidence as appropriate.
- [ ] Record before/after tok/s on the NivaraChat ecommerce-extract showcase (same machine/model/adapter).

## Proposed changes

### 1. Extend the shared generation seam with optional argmax delegates (recommended)

**Files:** `samples/Nivara.Samples/Chat/Shared/CausalLmOps.cs`, `samples/Nivara.Samples/Chat/Shared/CausalLmGenerator.cs`

- Extend `CausalLmOps` (internal record struct, positional) with optional trailing delegates (default `null`) for token-id selection:
  - `Func<int[], int>? PrefillArgmax = null`
  - `Func<int, int, int>? CachedArgmax = null`
  - (optional) `Func<int[], int>? LastLogitsArgmax = null` for the non-cached branch
  Keep existing logits delegates required so non-greedy/sampling and existing call sites remain source-compatible (positional args keep working; new params have defaults).
- In `CausalLmGenerator.Generate(...)`, when `temperature <= 0f` and argmax delegates are available, take the greedy token-id path:
  - cached: `ResetCache(); prefill window; first = PrefillArgmax(window)` (or fallback to logits+ArgMax when no delegate); yield/stop checks; loop `next = CachedArgmax(last, position++)` with existing overflow/window/stop/maxNew logic preserved.
  - non-cached: use `LastLogitsArgmax`/`ForwardLastArgmax` equivalent when available; otherwise keep current logits+ArgMax behavior.
- When `temperature > 0f` (or no argmax delegates), keep the existing logits + `TokenSampling.Sample` path unchanged (sampling/top-p unchanged).

Rationale: one generation loop keeps stop/overflow/window/max-seq/cancellation semantics in one place; only the "produce next token id" step differs. This is the smallest change that satisfies "no full-vocab logits download per token" for greedy decode.

### 2. Wire Silk Qwen greedy path

**File:** `samples/NivaraChat/Qwen/SilkQwenChatClient.cs`

- `BuildOps()` supplies argmax delegates backed by existing session APIs:
  - `PrefillArgmax: w => session.ForwardPrefillArgmax(w)`
  - `CachedArgmax: (t, p) => session.ForwardCachedArgmax(t, p)`
- Keep logits delegates for non-greedy mode. For the greedy cached path this removes `LastVocab()` slicing + `ToArray()` allocation and avoids full-vocab logits download (runner returns token id; argmax uses partial buffers).

### 3. Wire Silk SmolLM greedy path (same pattern)

**File:** `samples/NivaraChat/SmolLM/SilkSmolLMChatClient.cs`

- Same wiring: `ForwardPrefillArgmax` / `ForwardCachedArgmax` for greedy.
- Keep logits delegates unchanged for non-greedy.

### 4. Not in scope (confirm)

- `samples/NivaraChat/Transformer/SilkBatchedChatClient.cs` / `SmolLMChatClient.cs` / `samples/Nivara.Samples/Chat/Qwen/QwenChatClient.cs`: no device argmax session API / not the reported Silk Qwen/SmolLM path; leave unchanged (they continue to use logits path; generator fallback covers them).
- No change to `TokenSampling` behavior.
- No new public Nivara API; changes are in sample/shared sample code.

## Verification

- Ask before running `dotnet test` (per AGENTS / skill).
- Targeted tests (autonomous after confirmation / as appropriate): add a unit test for `CausalLmGenerator` greedy branch (fake `CausalLmOps`): verifies argmax delegates used when `temperature==0`, logits delegates not used for selection, stop-token/overflow/cached sequencing preserved; and verifies non-greedy (`temperature>0`) still uses logits sampling path.
- Build: `dotnet build Nivara.slnx -c Release` (or targeted projects) locally before committing.
- Formatting: `dotnet format Nivara.slnx whitespace` / verify before PR as needed.
- Existing Silk Qwen/SmolLM tests: run targeted Silk/Qwen/SmolLM tests if present/gated; confirm environment limits (GPU) explicitly.
- Benchmark evidence (AC #4, HUMAN-RUN ONLY — do not run/poll myself): ask human to run before/after on same machine/model/adapter:
  - `dotnet run -c Release --project samples/NivaraChat -- --qwen ecommerce-extract --silk --model-dir samples/data/qwen2.5-0.5b-instruct --adapter samples/data/hf-adapters/ionio-ecommerce-extraction-lora --text "men's Nike running shoes in red under $100"`
  - capture tok/s + decode timing; optionally enable Silk decode profiling (`ProfilingEnabled`/`ResetDecodeProfile`/`GetDecodeProfile`) for confirmation. Record results in PR comment.

## Planned commits

1. `docs: plan greedy Silk argmax decode for #1768` (this file)
2. `feat: add greedy argmax path to causal LM generator` (CausalLmOps + CausalLmGenerator + targeted test)
3. `perf: use Silk device argmax for greedy Qwen/SmolLM decode` (SilkQwenChatClient + SilkSmolLMChatClient wiring)
4. (if needed) doc/test fixups from review
5. `docs: remove TODO.md — plan executed` (only after G2 reviews clear)

## Blast radius

- `samples/Nivara.Samples/Chat/Shared/CausalLmOps.cs` (record shape; new optional trailing params defaulted) — affects all `CausalLmOps` construction sites (6 source call sites across NivaraChat + Nivara.Samples.Chat; build confirms). No public API.
- `samples/Nivara.Samples/Chat/Shared/CausalLmGenerator.cs` — central generation loop used by all causal-LM chat clients in samples (Qwen, SmolLM CPU/Silk, transformer batched/silk). Behavior change gated to `temperature <= 0f && argmax delegates present`; fallback preserves existing behavior.
- `samples/NivaraChat/Qwen/SilkQwenChatClient.cs` — only Silk Qwen chat client; used by `QwenMode` Silk paths incl. `ecommerce-extract`.
- `samples/NivaraChat/SmolLM/SilkSmolLMChatClient.cs` — only Silk SmolLM chat client.
- No `src/Nivara`/`src/Nivara.Extensions` runtime changes required (argmax APIs already exist). No docs/ADR changes expected; no DocsCoveragePins impact expected.

Risk: generator control-flow change could affect stop/overflow/window semantics if mishandled. Mitigated by keeping one loop structure, gating on temp<=0 + delegate presence, and adding targeted generator unit tests.

## GitHub issues log

- [ ] #1768 — Silk chat: use device argmax path for greedy Qwen/SmolLM decode (this plan)

## Probe/harness lifecycle

- No new perf harness/probe added by agent. AC #4 benchmark is human-run on real hardware/model/adapter; agent will provide exact command and will not run/poll it.
