# Qwen2.5 Q4_K_M (GGUF) on Silk — Plan

## Purpose

Deliver **Q4_K_M GGUF support for Qwen2.5-0.5B-Instruct** as the first GGUF-quantized model path in Nivara, with a Silk/OpenCL decode path that is **measurably better than Ollama** on the locked benchmark (same model, same machine, same prompt protocol).

The correctness path is done. What is left is the wall-clock gap versus Ollama (#2092) and the formal evidence/docs gate (#1818). Do not claim "better than Ollama" from a profile-phase win.

Read **Done** and **Decisions** before changing kernels. **Remaining** is the work. Update **Handoff** before ending a session. Historical session logs were folded into those two sections; do not restore them.

## Locked target

`Q4_K_M` is a GGUF k-quant mix, not Nivara `Int4Block32` (symmetric block-32, one F32 scale per 32, no mins, no super-block). Do not conflate them.

GGML `Q4_K` (`block_q4_K`): super-block of 256 weights = 8 sub-blocks of 32. Per super-block: `d` (fp16) + `dmin` (fp16) + 12 bytes packed 6-bit scales/mins + 128 bytes of 4-bit quants = 144 bytes / 256 weights. This artifact is mixed; v1 supports the types actually present (Decisions, D3).

### Artifact (Ollama-sourced, no copy; locked 2026-12-12)

- **Tag:** `qwen2.5:0.5b` (Ollama 0.40.22)
- **Identity:** Qwen2.5 0.5B Instruct, `general.architecture=qwen2`, `general.name=Qwen2.5 0.5B Instruct`, `general.base_model.0.repo_url=https://huggingface.co/Qwen/Qwen2.5-0.5B`
- **Blob:** `%USERPROFILE%\.ollama\models\blobs\sha256-c5396e06af294bd101b30dce59131a76d2b773e76950acc870eda801d3ab0515`
- **Manifest:** `%USERPROFILE%\.ollama\models\manifests\registry.ollama.ai\library\qwen2.5\0.5b` (mediaType `application/vnd.ollama.image.model`, same digest)
- **Size / SHA256:** 397,807,936 bytes; `C5396E06AF294BD101B30DCE59131A76D2B773E76950ACC870EDA801D3AB0515`
- **Container:** GGUF v3, little-endian, tensor_count=290, kv_count=34, `general.file_type=15` (Q4_K_M), `general.quantization_version=2`

Verify: `Get-FileHash "$env:USERPROFILE\.ollama\models\blobs\sha256-c5396e06af294bd101b30dce59131a76d2b773e76950acc870eda801d3ab0515" -Algorithm SHA256`

| Key | Value |
|---|---|
| architecture | `qwen2` |
| block_count | 24 |
| embedding_length | 896 |
| feed_forward_length | 4864 |
| attention.head_count / head_count_kv | 14 / 2 |
| attention.layer_norm_rms_epsilon | 9.999999974752427e-07 |
| rope.freq_base | 1000000.0 |
| context_length | 32768 |
| vocab (`tokenizer.ggml.tokens`) | 151936 |
| tokenizer.ggml.model / pre | gpt2 / qwen2 |
| bos / eos / pad | 151643 / 151645 / 151643 |
| add_bos_token | false |
| chat_template | present (Qwen2.5 `<|im_start|>` / tools) |

Tensor inventory (290). LM head is tied: no separate `output.weight`; `token_embd.weight` is the LM head.

| GGML type | Count | Role |
|---:|---:|---|
| `Q4_K` | 12 | 12 of 24 `blk.*.ffn_down.weight` `[4864, 896]` |
| `Q5_0` | 132 | `attn_q/k/v/output` + `ffn_gate/up` (dominant type) |
| `Q6_K` | 12 | the other 12 `ffn_down.weight` `[4864, 896]` |
| `Q8_0` | 13 | `token_embd.weight` `[896, 151936]` + 12 `attn_v.weight` `[896, 128]` |
| `F32` | 121 | norms `[896]`, q/k/v biases, `output_norm.weight` |

F16/BF16 are absent. Q5_K is absent; the companion type is **Q5_0**.

### Ollama bar (quick API probe, 2026-12-12 — not the formal gate)

Machine: Intel Core Ultra 7 255H, Intel Graphics, 14.9 GB RAM, Windows NT 10.0.26300.0, .NET 11.0.101, Ollama 0.40.22.

`POST http://localhost:11434/api/generate` with `qwen2.5:0.5b`, prompt "What is the capital of France?", `temperature=0`, `num_predict=32`. Prompt eval count 36.

| Run | total ms | load ms | prompt eval ms | prompt tok/s | eval count | eval ms | eval tok/s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 267.2 | 33.8 | 26.3 | 1368.51 | 8 | 181.0 | 44.19 |
| 2 | 260.5 | 46.7 | 24.0 | 1499.50 | 8 | 168.4 | 47.52 |
| 3 | 206.9 | 17.9 | 23.9 | 1504.83 | 8 | 156.0 | 51.28 |

Median: **47.52 tok/s decode** (168.4 ms / 8 tokens), 24.0 ms prompt eval, 260.5 ms total. Order-of-magnitude bar only. The formal gate is in Remaining (#1818) and must identify whether that eval is CPU or GPU (`ollama ps` during generate).

### Pass criterion

Same machine, locked blob, Release, median of 3, sequential. Nivara Silk Q4_K_M **decode tok/s >= same-session Ollama eval tok/s**. Secondary: no worse memory, coherent output (locked prompt still yields "The capital of France is Paris."). Greedy bit-parity with Ollama is not required. Wall tok/s is the only accept signal. A faster profile phase with a flat wall is a fail.

## Done

Closed issues are not reopen candidates. The notes below are the parts future work still needs.

### Tasks 1–7 — load, correctness, Silk path (closed 2026-12-12/13)

| Task | Issue | What landed | Keep |
|---|---:|---|---|
| Lock artifact, inventory, Ollama bar | #1811 | Blob, 290-tensor mix, quick API baseline | Bar above is not the QWEN.md protocol |
| GGUF base-model reader | #1812 | Shared container reader; LoRA GGUF load/save unchanged | Do not regress `GgufLoraAdapterIO` |
| Block decode + Qwen mapping | #1813 | Q4_K, Q5_0, Q6_K, Q8_0, F32 decode; GGUF names mapped onto the Llama/Qwen loader | Tied LM head confirmed. Unsupported type fails with tensor name and type |
| CPU end-to-end | #1814 | `qwen --gguf <path>` dequants and runs `LlamaForCausalLM`. HF tokenizer dir reused (`samples/data/qwen2.5-0.5b-instruct`) | CPU `profile` is rejected (`Gguf_CpuProfile_Rejected`) |
| Silk weight plumbing | #1815 | Explicit Q4K-mode session. Mode name is `Q4K`; the file is still the mixed inventory | No silent quant fallback. BF16/F32/INT8/INT4Block32 paths kept |
| Decode GEMV | #1816 | Native Q4_K/Q5_0/Q6_K/Q8_0 GEMV family, base + later subgroup | Hot path is not Q4_K-only; Q5_0 and the Q8_0 LM head dominate |
| Prefill GEMM + e2e | #1817 | Native quant prefill GEMM, decomposed epilogues, `--gguf --silk` documented in `docs/QWEN.md` | F32 projection copies are an explicit bounded fallback for unsupported types only, reported by the CLI. `Forward()` throws for quantized-embedding GGUF mode. LoRA on this path throws |

Agreed smoke command (not a benchmark):

`dotnet run -c Release --project samples/NivaraInference -- qwen --gguf "%USERPROFILE%\.ollama\models\blobs\sha256-c5396e06af294bd101b30dce59131a76d2b773e76950acc870eda801d3ab0515" --silk --plain --text "What is the capital of France?"`

### Decode perf follow-ups (closed through 2026-12-26)

Subgroup kernels were force-disabled until #1843: `new SilkRuntime(enableQueueProfiling)` bound the profiling flag to `enableSubgroups`. Forward by name. After that fix, scalar GGUF GEMV was the bottleneck, not host readback.

| Issue | Outcome | Number that still matters |
|---|---|---|
| #1843 | Device argmax, persistent logits buffer, `qwen --gguf --silk profile`, then subgroup K-split GEMVs (LM head, MLP, QKV) with base fallback | Before: ~1366 ms/token. After constructor fix: plain median 444 ms/token. Nested super-block loops were wrong on this iGPU; readers use a flat 32-element index |
| #1877 | Attention split from O; O-proj subgroup | Post-split profile: QKV 38.3 ms/token (44.9%), 159 dispatches/token, plain median 8.84 tok/s |
| #1875 / #1879 | Subgroup Q5_0/Q8_0 QKV+RoPE. Mixed layers fuse QK rope and project V alone (2 dispatches, no extra rotary) | Plain median 17.79 tok/s. QKV 4.51 ms/token. 135 dispatches/token (36 of them QKV). MLP became ~53% |
| #1881 | Gate/up vs down profile split | MLP already 2 dispatches/layer (24+24). Gate+up ~2:1 over down. No safe single-dispatch MLP fusion |
| #1884 | Q5_0 lane-constant hoist | Ratio 1.921 vs 1.923 baseline. All phases moved together: clock variance, not a selective win. PR #1885 |
| #1886 | Cooperative header decode assuming sgSize 32 | Diverged ~0.36. Reverted. Locked-shape parity case kept (`aCols=896`, `interCols=256`) |
| #1889 | Subgroup broadcast/shuffle probe | PASS on locked Intel Graphics, driver 32.0.101.8991. `subgroupSize=16`, intel shuffle works, `cl_khr_subgroups` absent. PR #1891 |
| #1892 / #2088 | sgSize-generic header share on Q5_0 gate/up; same K stride (no broadcast) on the other Q5_0/Q8_0 subgroup GEMV/rope/GEMV-add kernels | Gate+up/Down 1.955 → 1.204. Wall median 16.33 → 16.03 tok/s (flat). Q4_K/Q6_K stride tried and reverted: Down slower in every pair. PR #2090 |

Current wall, after PR #2090, locked blob, Release, sequential: **~16 tok/s (~62 ms/token)**, 135 launches/token. Named GPU phases are about 30 ms; the token is about 60 ms. Ollama's whole eval is 21 ms. Kernel micro-opts no longer move wall tok/s. That is why #2092 exists.

A stale `NivaraInference.dll` has already invalidated a profile run. Confirm the rebuilt binary contains the kernel name before trusting output. `Copy-Item` keeps the source timestamp, so an incremental build can skip a restored file.

## Decisions

Confirmed in Task 1 unless a later row supersedes it. These are constraints, not a changelog.

### Scope and API

- **D1.** Native in-kernel dequant on Silk is the perf path. Dequant-to-F32/BF16 at load is a correctness fallback only, never the claim.
- **D2.** v1 is an explicit GGUF path (`--gguf <file>`) plus the existing HF tokenizer/config directory. GGUF tokenizer and chat-template extraction stays a follow-up. The metadata is in the file; it is not wired.
- **D3.** This artifact requires Q4_K, Q5_0, Q6_K, Q8_0, and F32. Anything else fails loudly with tensor name and type. Q5_K is not in the file.
- **D4.** Block decode matches reference vectors. End-to-end greedy parity is against a CPU load of the same GGUF (or the BF16 reference) with a quantization tolerance, not against Ollama tokens.
- **D5.** Selection is explicit. Missing file, unsupported type, unsupported quant mode, or a device-capability miss is an error. No silent fallback.
- The Silk mode is named `Q4K` (`SilkWeightQuantization.Q4K`). That does not mean every tensor is Q4_K.
- Quantized-embedding GGUF mode has no transposed F32 LM head. `Forward()` throws. Use the prefill/cached entry points.
- LoRA on GGUF quant prefill and decode throws. Do not skip it quietly. GGUF LoRA *adapter* load/save (`GgufLoraAdapterIO`) is a different path and must stay green.
- Non-GGUF Qwen paths (BF16, F32, INT8, INT4Block32) stay working.
- `profile` on GGUF is `--silk` only.

### Kernel shape on the locked iGPU

Locked device: Intel Graphics, OpenCL driver 32.0.101.8991, subgroup size **16**, intel subgroups only.

- Pass `SilkRuntime` flags by name. A positional bool disables every subgroup kernel.
- Subgroup kernels stay capability- and alignment-gated, with the base kernel as fallback.
- k-quant readers walk a flat 32-element block index. Nested super-block / sub-block loops were wrong on this GPU.
- Do not assume `sgSize == 32`. A 16-lane compile of `k = (blk << 5) + sgLocal` drops elements 16–31 of every block. Q5_0 and Q8_0 subgroup GEMV, rope, and GEMV-add kernels use `elem = sgLocal; elem < 32; elem += sgSize` and pass `elem` as the block lane (merged in #2090).
- Q4_K and Q6_K (`gemm_gemv_add_q4_k_subgroup`, `gemm_gemv_add_q6_k_subgroup`) stay on `k = (blk << 5) + sgLocal`. They still assume `sgSize == 32`. That is accepted. On 2026-12-26 the sgSize stride made Down slower in every interleaved pair (9.852 → 11.832, 8.982 → 12.361, 5.888 → 8.435 ms/token; +20% / +38% / +43%). The Gate+up drop in that same A/B is not a reason to retry: those runs also had the header share, and Down still lost. Negative result, not an open experiment. Logs: `release/vCurrent/qwen-bench/baseline/` (before) and `release/vCurrent/qwen-bench/gguf_silk_profile_1.txt` through `_3.txt` (with the stride).
- Q5_0 gate/up header share stays on `rms_norm_gemv_swiglu_q5_0_subgroup` only: lane 0 loads `d` and `qh`, then `sub_group_broadcast` if `cl_khr_subgroups` is present, otherwise `intel_sub_group_shuffle`. Kept because Gate+up/Down moved (1.955 → 1.204) while wall did not (16.33 → 16.03 tok/s). Do not copy that broadcast onto other kernels without a new measured A/B. Keep A/B logs: `release/vCurrent/qwen-bench/ab2/`.
- Rope kernels still own columns by workgroup id. A 16-lane compile duplicates a write. Not a drive-by fix. #2092 replaces launches; it does not reopen rope column mapping on its own.
- `sub_group_broadcast` is not available on this driver. The probe `subgroup_broadcast_shuffle_probe` is the check; do not re-litigate the primitive.
- MLP stays 2 dispatches per layer (fused gate/up, then down+residual). A whole-MLP single dispatch needs a global sync or atomics, hurts occupancy, and risks parity.
- Mixed QKV (Q5_0 Q/K, Q8_0 V) is 1 fused QK rope + 1 V GEMV. Uniform Q5_0 layers are 1 fused dispatch. Do not reintroduce a separate rotary on this artifact.
- Q4_K/Q6_K rope kernels are not on this file's QKV slots.

### How a measurement is allowed to count

- Wall tok/s is the accept signal for #2092 and for the Ollama claim. Phase ratio and dispatch counts explain a change; they do not pass it.
- Absolute tok/s moves with iGPU clock. For a micro-opt, interleave A/B and normalise against a phase the change does not touch. Median of 3. Sequential, never parallel.
- Benchmarks are human-run unless the human explicitly approves an agent run. Do not poll. Do not launch two at once.
- Formal protocol outputs that the QWEN.md block deletes live under `data\qwen-bench\` and are untracked. GGUF evidence for this plan is staged under `release/vCurrent/qwen-bench/` with stable names and no ticket prefix (`gguf_silk_profile.txt`, `gguf_silk_bench_1.txt`, …).
- No "better than Ollama" sentence until the median wall number beats a same-session Ollama eval on the locked blob.

### Explicitly not the next step

- Q4_K/Q6_K `elem += sgSize`.
- Copying the Q5_0 header broadcast to other kernels.
- A Q5_0 gate/up predecode/repack (~137 MB raw for this model; do not keep dual raw and repacked copies).
- A new backend, or a CPU Qwen change, as the way through #2092.
- Full GGUF-backend scope (#390) beyond this artifact.

## Remaining

Two open issues. #2092 is the engineering work. #1818 stays open until a wall number beats Ollama, or until this file records an honest miss and the docs say so. Do not close #1818 on a phase-ratio win.

### #2092 — one fused GGUF decode token

**Why micro-opts stopped working.** Each token still enqueues 135 kernels: 24 layers of QKV, two cache copies, attention, O proj, gate+up, down, then LM head and argmax. Named GPU time is about 30 ms. Wall is about 60 ms. Ollama eval is 21 ms, so device time alone is already slower than their token, and the launch tax sits on top. A faster read of `d`/`qh` cannot close that. The #1892 header share is the evidence: Gate+up/Down 1.955 → 1.204, benchmark median 16.33 → 16.03 tok/s.

**Goal.** Beat same-session Ollama eval tok/s on the locked blob with Silk. Wall tok/s is the only accept signal.

**Shape.** One fused decode token. The kernel keeps the residual `x[896]` in local memory, walks all 24 layers, then does the final norm and the tied Q8_0 LM head. Argmax stays a second small kernel. Destination is 2 launches, not 135.

A true end-to-end kernel cannot take every weight as its own argument. Pack the already-uploaded buffers into one offset table at session open. The kernel reads that table. Same bytes, no GGUF repack.

Per layer, inside the kernel, keep the current order: RMSNorm + QKV + RoPE, write K and V into the cache, GQA attention, O proj + residual, RMSNorm + SwiGLU + down + residual. Same quant readers. Q, K, V, and the attention context must not round-trip through global memory, and the host must not enqueue them.

**Build it in slices** so a kernel that will not compile does not block the branch:

1. Confirm what the 47 tok/s is (`ollama ps` during a generate). The target is that eval, whether it is CPU or GPU. Record the result in Handoff.
2. Offset table plus a per-layer fused kernel. One launch per layer, same math, weights for that layer only. About 27 launches instead of 135. This body is what the final kernel loops. Accept only if wall tok/s rises.
3. Loop that body over 24 layers in one enqueue, using the offset table. Accept only if wall tok/s rises again.
4. Only if wall is still above the Ollama number, change math inside that kernel. Not as new dispatches. Attention and the LM head are the remaining device time. Q4_K/Q6_K down stays on the current reader.

If step 2 does not move wall, step 3 still happens. Launch count is the point of step 3. If step 3 compiles and is slower because the Intel compiler spills a kernel that large, keep the per-layer fuse and say so here. That is the only allowed retreat.

**Do not do,** even if a profile phase looks slow: the Q4_K/Q6_K K stride, copying the Q5_0 header broadcast, a predecode repack, a new backend, a CPU Qwen change, a "better than Ollama" sentence before the median wall number says it.

**Acceptance.**

- Locked blob, Release, `qwen --gguf <blob> --silk benchmark`, median of 3, sequential, logs under `release/vCurrent/qwen-bench/`.
- Wall tok/s at or above a same-session Ollama eval on that machine.
- Host launches per token drop (135 today; 2 is the destination). Record the count.
- Parity holds at the existing subgroup tolerances. Locked prompt still produces "The capital of France is Paris."
- Non-GGUF Silk decode (BF16 safeTensors) does not regress.
- This file's Handoff gets tok/s and ms/token. No Ollama claim until the median wall number says it.

**Likely files.** `src/Nivara.Extensions/Silk/SilkKernels.cs`, `SilkLauncher.cs`, `SilkQwenGpuRunner.cs` (`DecodeCachedCore`), `SilkQwenSession.cs`. Tests already on this path: `SilkGgufSubgroupGemvTests` (including `RmsNormGemvSwiGluQ5_0Subgroup_LockedShape_MatchesBaseAndReference`), `SilkQwenGguf*`, `SilkDecodeAttentionParityTests`, `SilkDecodeOprojFusedTests`, `SilkLoraDecodeFusionParityTests`, `SilkKernelsCatalogTests`, `SilkMlpBlock`.

### #1818 — evidence, docs, and the claim

This issue is the claim gate, not another kernel pass. #2092 is the optimization vehicle. #1818 records the comparison and makes the docs match reality.

**Already true, do not re-derive it.**

- `docs/QWEN.md` documents `--gguf` (CPU and `--silk`), the silk-only `profile` rejection, native GEMV/GEMM, and the bounded F32 prefill fallback. It does not carry an Ollama comparison or the ~16 tok/s figure.
- `docs/SILK.md` notes that the GGUF Q4_K_M cached-decode path shares `DecodeCachedCore`. No speed claim.
- `docs/SILK-PARITY.md` has no GGUF Q4_K_M certification row. Do not add one unless that file's own criteria are met. Best-effort is the ceiling until then.

**Still required before any claim.**

- Same machine as the Qwen Silk numbers. Record CPU, GPU, driver, .NET, OpenCL device, Ollama version, in the `docs/QWEN.md` environment-table style.
- Same blob (path + SHA256 above).
- Nivara: plain-prompt protocol, Release, median of 3, sequential. Record prefill ms, decode ms/token, tok/s, total ms, generated token count, launch count, and a memory note. The safetensors block in `docs/QWEN.md` ("Benchmark commands for agents") is **not** this workload; it does not pass `--gguf`. Quote a GGUF block, do not reuse that one by habit.
- Ollama: same prompt and token budget, same session as the Nivara runs. `ollama ps` during generate, so the bar is known to be CPU or GPU. The 2026-12-12 table is a warm API probe, not this row.
- Pass only if Nivara Silk decode tok/s >= that Ollama eval tok/s. Otherwise write the delta and the next bottleneck. Current delta, so nobody has to rediscover it: about 16 tok/s versus 47.5, roughly 62 ms/token versus 21.
- Stage artefacts in `release/vCurrent/qwen-bench/`. Promote to `release/vX.Y.Z/` only at release time. `data\qwen-bench\` is deleted by the QWEN.md block and is not evidence.
- Docs state support and limits precisely: mixed types, tied LM head, no GGUF LoRA on the quant path, no `Forward()` for quantized embeddings, profile is silk-only, no Ollama claim until the gate passes.

**Acceptance.** This file's Tracking and Handoff show measured numbers or a clearly marked human-run pending slot with the exact command. `docs/QWEN.md` states support, limits, and perf status. "Better than Ollama" appears only when the gate data supports it.

### Shared rules for whoever picks this up

- Human-run benchmarks unless the human has approved an agent run for that command. Sequential. One leg finishes before the next starts.
- After an approved run, read `release/vCurrent/qwen-bench/` (or the path the command actually wrote). Do not poll.
- Hot files, merge-conflict risk: `SilkKernels.cs`, `SilkLauncher.cs`, `SilkQwenGpuRunner*.cs`, `SilkQwenSession.cs`, `samples/NivaraInference/Qwen.cs`, `samples/NivaraInference/Program.cs`, `docs/QWEN.md`.
- Do not break BF16/F32/INT8/INT4Block32 Qwen, and do not break GGUF LoRA adapter load/save.

## Tracking

Status: `todo` | `in-progress` | `blocked` | `done` | `dropped`

| Work | Issue | Status | Notes |
|---|---:|---|---|
| Lock artifact / inventory / Ollama bar | #1811 | done | 2026-12-12. Quick API bar only |
| GGUF base-model reader | #1812 | done | LoRA GGUF kept green |
| Block decode + tensor mapping | #1813 | done | Q4_K, Q5_0, Q6_K, Q8_0, F32. Tied LM head |
| CPU `--gguf` load | #1814 | done | HF tokenizer dir. CPU profile rejected |
| Silk Q4K weight plumbing | #1815 | done | Explicit selection. Mixed file, mode name Q4K |
| Silk decode GEMV | #1816 | done | Native family; later subgroup variants in the follow-ups |
| Silk prefill GEMM + e2e | #1817 | done | Closed 2026-12-13. Bounded F32 fallback, reported |
| Decode perf: argmax, profile, subgroup GEMV | #1843 | done | Constructor flag bug. Flat block index |
| Attention/O split + O-proj subgroup | #1877 | done | QKV became the next dominant phase |
| Mixed QKV+RoPE | #1875, #1879 | done | 135 dispatches/token. PR #1880 |
| MLP phase split | #1881 | done | 2 dispatches/layer. No whole-MLP fusion. PR #1883 |
| Gate/up lane-constant hoist | #1884 | done | Neutral. PR #1885 |
| Cooperative decode, sgSize assumed 32 | #1886 | done | Reverted. Locked-shape parity kept |
| Broadcast/shuffle probe | #1889 | done | sgSize 16, intel shuffle only. PR #1891 |
| sgSize-generic Q5_0 header share | #1892 | done | Phase win, wall flat. PR #2090 |
| Other block-32 kernels' K index | #2088 | done | Q5_0/Q8_0 strided. Q4_K/Q6_K left on `sgLocal` |
| Fused decode token, wall tok/s | #2092 | todo | Next engineering work. See Remaining |
| Ollama-beat evidence + docs | #1818 | todo | Claim gate. Open until the wall number or an honest miss |

#390 (GGUF backend, load-format) stays open as the broader backlog. This plan does not close it.

## Handoff

Update this section before ending a session. Do not append another historical log; replace this note. Decisions that must outlive the session go in **Decisions**, not here.

### Current (2026-12-26, after PR #2090)

- Tasks 1–7 and the perf follow-ups through #1892/#2088 are done. Prior handoffs were folded into Done and Decisions.
- Latest wall on the locked blob: benchmark median **16.03 tok/s** (62.4 ms/token), from 16.33 before the Q5_0 header share. Gate+up/Down 1.955 → 1.204. Dispatches unchanged at 135/token. Ollama eval bar remains **47.52 tok/s** (21 ms/token) and has not been re-identified with `ollama ps`.
- No "better than Ollama" claim.
- **Next:** #2092, slice 1 (`ollama ps` during generate) then the per-layer fused kernel. Accept only on wall tok/s. Do not retry the Q4_K/Q6_K K stride. #1818 records the formal comparison once a wall number is worth comparing.
