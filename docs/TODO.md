# TODO — #1813 Q4_K block decode and Qwen tensor mapping

## Problem / goal

Issue #1813: decode GGUF Q4_K_M Qwen2.5 tensors into F32 and map GGUF metadata/tensor names to the existing Qwen/Llama load contract (`LlamaConfig` + `LlamaLoader` HF-style tensor keys).

Task 1 locked artifact: `%USERPROFILE%\.ollama\models\blobs\sha256-c5396e06af294bd101b30dce59131a76d2b773e76950acc870eda801d3ab0515` (qwen2.5:0.5b Q4_K_M, 290 tensors). Types present: Q4_K(12), Q5_0(132), Q6_K(12), Q8_0(13), F32(121).

## Planned changes

1. **Plan + grounding (G1)**
   - Code-memory: confirm `GgufReader`/`GgmlType`/`GgufTensorInfo`, `LlamaLoader.Load` HF key contract, `LlamaConfig` fields.
   - Ground block decode against reference: use local Python `gguf`+`numpy` to read locked artifact tensors as golden reference vectors (no guessing layouts). Pin small golden fixtures in tests.
   - Blast radius: new internal decoder/mapper files in `src/Nivara.Extensions/AI/`; extend `GgmlType`; tests. No public API changes.

2. **Extend GgmlType + tensor byte-length/decode primitives**
   - Add GGML type IDs for `Q5_0`, `Q6_K`, `Q4_K` (and any needed by artifact) in `GgufReader.cs` / shared type.
   - Implement byte-length/block layout calculation per type.
   - Implement dequantization to F32 for required types: F32,F16,BF16,Q8_0,Q4_0(existing knowledge),Q5_0,Q6_K,Q4_K. Unsupported type => clear error with tensor name + type.

3. **Qwen GGUF metadata + tensor-name mapping**
   - Map qwen2 GGUF metadata -> `LlamaConfig` (embedding_length, block_count, head_count, head_count_kv, feed_forward_length, context_length, rms_norm_eps, rope.freq_base, vocab/booleans).
   - Map GGUF tensor names -> HF names expected by `LlamaLoader`:
     - token_embd.weight -> model.embed_tokens.weight
     - blk.N.attn_norm.weight -> model.layers.N.input_layernorm.weight
     - blk.N.ffn_norm.weight -> model.layers.N.post_attention_layernorm.weight
     - blk.N.attn_q/k/v/output.weight -> model.layers.N.self_attn.q_proj/k_proj/v_proj/o_proj.weight
     - blk.N.attn_q/k/v.bias -> model.layers.N.self_attn.q_proj/k_proj/v_proj.bias
     - blk.N.ffn_gate/up/down.weight -> model.layers.N.mlp.gate_proj/up_proj/down_proj.weight
     - output_norm.weight -> model.norm.weight
     - output.weight -> lm_head.weight (if present)
   - Fail loudly on unmapped model tensor names.

4. **Tests**
   - Golden reference-vector tests for Q4_K, Q5_0, Q6_K, Q8_0, F32 decode (values sourced from Python gguf dequant of locked artifact / constructed reference; small slices pinned).
   - Mapping test for config + tensor names/shapes.
   - Unsupported type error includes tensor name + type.
   - Existing GGUF LoRA/reader tests remain green.

5. **G2 review + cleanup**
   - Review branch vs TODO and as whole.
   - DocsCoveragePins not expected (no top-level docs). Confirm.
   - Remove TODO after G2 clears.

## Blast radius

- `src/Nivara.Extensions/AI/GgufReader.cs` (extend GgmlType)
- New `src/Nivara.Extensions/AI/GgufTensorDecoder.cs` (or similar)
- New `src/Nivara.Extensions/AI/GgufLlamaMapper.cs` (or similar)
- New tests under `tests/Nivara.Tests/AutoDiff/`
- No public API changes intended.

## Verification

- Targeted tests: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Gguf"`
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` before push.

## Planned commits

1. `docs: plan #1813 Q4_K decode and Qwen tensor mapping`
2. `feat: decode GGUF quantized tensors for Qwen Q4_K_M` (decoder + type support + tests)
3. `feat: map GGUF qwen2 metadata and tensor names to Llama loader` (mapper + tests)
4. `docs: remove TODO.md — plan executed`

## GitHub issues log

- [ ] #1813 — Q4_K block decode and Qwen tensor mapping (this task)
- [ ] #1814 — CPU end-to-end GGUF load/inference path (next; will consume this)
