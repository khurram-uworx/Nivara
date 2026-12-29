# 2123 GGUF chat Phase 1: capability-gated GGUF/HF model source probe

## GitHub issues log

- [ ] #2123 — this issue (capability-gated GGUF/HF model source probe).
- [ ] #2124 — follow-up (Silk chat bundle) to be updated for Silk-only execution (plan decision).
- [ ] #2125 — follow-up (--chat mode) to be updated for Silk-only execution (plan decision).

## Problem

Issue #2123: NivaraChat needs a generic, capability-based GGUF/HF model-source probe for local Llama-family chat models. Current `GgufQwenModelReader` is narrow (maps only known qwen2/llama tensor names, accepts only `general.architecture` in `{qwen2,llama}`, fails incidentally on unknown tensor/key). It does not produce a normalized capability spec or an explicit feature-based unsupported-capability report. The probe must detect source, normalize GGUF/HF metadata/tensors into an internal spec, and fail loudly with the exact unsupported feature/tensor/type/config field. No silent fallback; no runtime semantic expansion beyond `LlamaForCausalLM`.

## User direction (overrides Phase 1 CPU wording)

- Silk-only first for the new `--chat` path: CPU is too slow. `--chat` will require Silk; without `--silk` / no Silk support it should fail loudly. (CPU chat deferred.)
- This means #2124/#2125/plan CPU wording must be updated to Silk-only. #2123 probe stays runtime-agnostic but gates against the Llama-family baseline that Silk already runs.

## Grounding (G1)

- Code-memory MCP: inspected `GgufReader`, `GgufTensorDecoder`, `GgufQwenModelReader`, `LlamaForCausalLM`, `LlamaLoader` symbols/locations.
- `GgufReader.ReadContainer` (`src/Nivara.Extensions/AI/GgufReader.cs`): generic GGUF v2/v3 metadata + tensor infos + alignment/data start. Reuse as-is.
- `GgufTensorDecoder` (`src/Nivara.Extensions/AI/GgufTensorDecoder.cs`): supported types `F32,F16,BF16,Q8_0,Q5_0,Q4_0,Q4_K,Q6_K`; `GetTensorByteLength`/`ToLogicalShape` validate. Reuse support check.
- `GgufQwenModelReader` (`src/Nivara.Extensions/AI/GgufQwenModelReader.cs`): maps known qwen2/llama tensor names to HF names; builds `GgufLlamaModelConfig`; rejects unknown arch/tensor names. Used by NivaraInference (`Qwen.RunPlainSilkFromGguf` loads GGUF via `GgufQwenModelReader.Load` then `SilkQwenSession.OpenGgufQ4K`). Must remain behavior-compatible.
- `LlamaForCausalLM` (`src/Nivara/AutoDiff/Nn/LlamaForCausalLM.cs`): baseline = token embedding, RMSNorm, RoPE, GQA attention, SwiGLU MLP, optional QKV bias, tied embeddings; no q/k norm, no attention gate, no softcapping, no alternating sliding-window pattern, no MoE/vision/unsupported block semantics.
- `LlamaLoader` (`samples/Nivara.Samples/LlamaForCausalLM.cs`) expects HF-style tensor names and infers qkv bias.
- NivaraChat has no `--chat`; `samples/NivaraChat/Shared/` contains only `LlmClientFactory.cs`. NivaraInference already has GGUF+Silk Qwen path.
- Microsoft-learn MCP: not required for this local probe (no external .NET API behavior in question); grounded in repo code. No assumption-based decision needed; user gave Silk-only direction explicitly.

## Blast radius

- New: `src/Nivara.Extensions/AI/GgufModelProbe.cs` (internal probe + normalized spec + diagnostics). Low risk, additive.
- Possible small refactor: `src/Nivara.Extensions/AI/GgufQwenModelReader.cs` only if needed to reuse mapping/constants without behavior change; keep public/internal surface behavior compatible. Existing callers: NivaraInference (`Program.cs`, `Qwen.cs`) and tests.
- New tests: `tests/Nivara.Tests/AutoDiff/GgufModelProbeTests.cs`.
- Plan/docs: `docs/plan/GGUF-CHAT.md` updated for Silk-only decision + tracker.
- GitHub issues: update #2124/#2125 bodies/text for Silk-only if required.
- No runtime semantics changes to `LlamaForCausalLM`, no loader behavior changes, no Silk kernel changes.

## Proposed changes

1. **Plan/doc update (Silk-only)**
   - Update `docs/plan/GGUF-CHAT.md`: Phase 1 execution Silk-only; Task 2/3 wording from CPU to Silk; tracker notes; decision recorded. Keep probe feature-gate semantics.

2. **Probe/spec/gate (core)**
   - Add `GgufModelProbe` (internal, `Nivara.AI`) with:
     - `Probe(string modelPath)` source detection: existing `.gguf` file => GGUF; existing dir with `config.json` + `model.safetensors` + tokenizer files (`vocab.json`+`merges.txt` OR `tokenizer.json`) => HF; else loud `ArgumentException`/`DirectoryNotFoundException`/`FileNotFoundException` naming what was expected.
     - GGUF path: `GgufReader.ReadContainer`; normalize arch/config; collect tensor infos (name/type/shape), tokenizer metadata presence; build normalized spec; evaluate capabilities.
     - HF path: read `config.json` (+ presence checks) and normalize baseline fields; evaluate capabilities.
     - Normalized spec record: source kind/path, architecture, hidden/heads/kv/intermediate/vocab/context, rms eps, rope theta, tie embeddings, attention bias, bos/eos/pad ids (when known), tokenizer hints, tensor count/names/types summary, supported feature summary.
     - Capability gate: returns spec when supported; throws `NotSupportedException` with actionable diagnostic listing exact unsupported capability/tensor/type/config field. Aggregate multiple unsupported findings where practical (at least report the exact offending items).
   - Supported GGUF baseline features:
     - arch maps to llama/qwen2 family baseline (accepted names: `llama`, `qwen2`) reported as supported baseline family; unknown arch => unsupported architecture with capability message.
     - required metadata keys present (`{arch}.embedding_length`, `block_count`, `attention.head_count`, `attention.head_count_kv`, `feed_forward_length`, `context_length`, `attention.layer_norm_rms_epsilon`, `rope.freq_base`; vocab derivable).
     - all tensor types supported by `GgufTensorDecoder.GetTensorByteLength` / supported set.
     - tensor names all map to LlamaForCausalLM baseline (reuse `GgufQwenModelReader.MapTensorName` allowlist / equivalent). Unknown tensors classified where possible: q/k norm (`attn_q_norm`,`attn_k_norm`), attention gate (`attn_gate`), sliding-window/alternating SWA metadata, logit softcapping metadata (`*.logit_softcapping`/`final_logit_softcapping`), MoE (`expert`, `ffn_gate_inp`, router/expert tensors), vision, other unknown block/global tensor.
     - no unsupported metadata features: sliding_window/attn_logit_softcapping/final_logit_softcapping/expert_count/moe-related keys that indicate unsupported runtime semantics.
   - HF baseline: `model_type`/config maps to llama/qwen2 baseline, required fields present, no unsupported feature flags indicating q/k norm/softcap/sliding-window alternation/moe/vision beyond baseline.

3. **Refactor for reuse (careful)**
   - Expose/reuse existing mapping/type support without changing `GgufQwenModelReader` behavior. Prefer adding small internal helpers or calling existing methods.

## Verification

- Ask before running tests (iterative-work rule). Targeted test run is quick but I will confirm.
- Targeted: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~GgufModelProbe|FullyQualifiedName~GgufQwenModelReaderTests|FullyQualifiedName~GgufReaderTests|FullyQualifiedName~GgufTensorDecoderTests"`
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` before commits.
- Docs: no fenced csharp blocks added; GGUF-CHAT.md is existing doc (no count change). `DocsCoveragePins` unchanged unless doc file/citation counts change.

## Planned commits

1. `docs: plan #2123 GGUF/HF model probe in TODO.md`
2. `docs: align GGUF chat plan with Silk-only Phase 1`
3. `feat: add capability-gated GGUF/HF model source probe` (+ tests)
4. `docs: remove TODO.md — plan executed` (after G2 reviews clear)
