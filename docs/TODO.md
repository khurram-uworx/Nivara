# Issue 2132 — Mistral HF arch alias follow-up (PR #2142)

## GitHub issues log

- [ ] (none yet — create immediately if deferred/follow-up work is discovered during execution)

## Problem

Real smoke showed `mistralai/Mistral-7B-Instruct-v0.1` HF config (`model_type=mistral`, `MistralForCausalLM`, `sliding_window=4096`, no `use_sliding_window`) is rejected by HF probe due to arch-name mapping (`mistral` not in supported baseline allowlist), not by sliding-window/runtime semantics. GGUF Mistral models use `general.architecture=llama` and are already accepted by the gate. Mistral is Llama-family baseline-compatible (same tensor layout/semantics) and should be accepted as an alias where semantics match.

## Proposed changes

1. **Probe**: accept HF `model_type=mistral` / `MistralForCausalLM` as Llama-family baseline alias (same capability checks as llama). Keep unsupported-arch errors explicit for unknown archs.
2. **Reader/config**: ensure GGUF/HF config readers treat `mistral` as llama-compatible baseline (GgufQwenModelReader already accepts llama/qwen2; GGUF side uses llama arch so mainly HF/normalization path).
3. **Tests**: HF probe accepts real-shaped Mistral config (sliding_window=4096, no use_sliding_window) and carries SlidingWindow; still rejects unknown archs.

## Blast radius

- `src/Nivara.Extensions/AI/GgufModelProbe.cs` (supported architectures / HF arch validation)
- `src/Nivara.Extensions/AI/GgufQwenModelReader.cs` (arch acceptance if needed)
- `src/Nivara.Extensions/AI/LocalSilkChatLoader.cs` (no change expected)
- Tests: `GgufModelProbeTests`, possibly loader tests

## Verification

- Ask before running `dotnet test`.
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- `dotnet build tests/Nivara.Tests/Nivara.Tests.csproj -c Release`
- Targeted tests: `GgufModelProbeTests|LocalSilkChatLoaderTests|GgufQwenModelReaderTests|SilkQwenGgufQ4KPlumbingTests`

## Planned commits

1. `docs: plan mistral HF arch alias follow-up in TODO.md`
2. `feat: accept mistral HF arch alias for llama-family baseline`
3. `docs: remove TODO.md — follow-ups executed`
