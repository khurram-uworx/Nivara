# Plan: Flash-style Causal GQA attention forward+backward for SmolLM/Qwen on Silk (#1458)

## Problem

Issue [#1458](https://github.com/khurram-uworx/Nivara/issues/1458) (milestone 1.5.5, deferred from #1453): implement flash-style attention forward and backward passes for SmolLM/Qwen on Silk, avoiding materialization of the full score matrix. Must cover forward and backward. Keep CPU/Silk parity tests; synthetic deterministic cases first.

Current Causal GQA training backward materializes `probs[seqLen * numHeads * seqLen]` in `CausalGqaAttentionBackwardPrep`, and `SilkLlamaLoRATrainer` allocates `attnProbsBuf = cap * NumHeads * cap` (`src/Nivara.Extensions/Silk/SilkLlamaLoRATrainer.cs:952-953`). This is O(N^2 * H) memory and blocks longer sequences/larger batches for training.

## Current state (code-memory + grep verified)

| Area | Symbol | Location | Notes |
|---|---|---:|---|
| Forward kernel | `causal_gqa_attention` | `src/Nivara.Extensions/Silk/SilkKernels.cs:1768` | Online softmax, no S/P matrix materialized; keeps `accv[MAXHEADDIM]`, `mx`, `sum`; no lse output. |
| Backward prep | `causal_gqa_attention_backward_prep` | `src/Nivara.Extensions/Silk/SilkKernels.cs:2463` | **Materializes probs** (`seqLen*numHeads*seqLen`) and delta. 3 logical passes over keys. |
| Backward dQ | `causal_gqa_attention_backward_dq` | `src/Nivara.Extensions/Silk/SilkKernels.cs:2545` | Reads probs+delta; no Q input. |
| Backward dKV | `causal_gqa_attention_backward_dkv` | `src/Nivara.Extensions/Silk/SilkKernels.cs:2603` | Reads probs+delta; has Q,V,dAttn, no K. |
| Launchers | `SilkLauncher.CausalGqaAttention*` | `src/Nivara.Extensions/Silk/SilkLauncher.cs:277,296,315,463` | CausalGqa backward signatures include probs buffer. |
| Training consumer | `SilkLlamaLoRATrainer` | `src/Nivara.Extensions/Silk/SilkLlamaLoRATrainer.cs:56-1104` | Allocates `attnProbsBuf/attnDeltaBuf`; forward at 893; backward at 756-760. |
| Forward callers | `SilkLauncher.CausalGqaAttention` | Qwen/SmolLM/TinyShakespeare runners, TinyShakespeareTrainer, perf gate, tests | Inference callers must not regress. |
| Direct GQA forward test | `SilkAttentionTorchParityTests.CausalGqaAttention_SelfCausal_MatchesPyTorch` | `tests/Nivara.Tests/Gpu/SilkAttentionTorchParityTests.cs:132` | Torch parity. |
| Backward test template | `SilkBackwardKernelTests.AttentionBackward_MatchesCpuReplay_AndIsDeterministicOnDevice` | `tests/Nivara.Tests/Gpu/SilkBackwardKernelTests.cs:418` | Packed-qkv path; CPU reference + device-vs-device bit-equality pattern. |
| Indirect backward coverage | `SilkLlamaLoRATrainerParityTests` | `tests/Nivara.Tests/Gpu/SilkLlamaLoRATrainerParityTests.cs` | Includes SmolLM shape/all targets; exercises CausalGqa backward through trainer. |

No direct CausalGqa backward kernel-level test found.

## Proposed design

### Goal

Remove O(N^2*H) probs materialization from CausalGqa training backward, while keeping forward/backward correct for SmolLM/Qwen causal GQA shapes. Keep inference forward API/behavior stable.

### Design choice (to confirm during G1)

Use **flash-style backward recomputation** with saved softmax statistics, no probs matrix:

- **Forward**: keep existing `CausalGqaAttention` kernel/launcher behavior and signature for inference compatibility. Add a training-friendly forward variant (or extend forward) that also writes `lse[seqLen*numHeads] = m + log(l)` per query row if needed. *However*, current backward prep already computes m/l from Q,K,V; we can avoid changing forward by having backward prep output `lse` and `delta` and having Dq/Dkv recompute P on-the-fly from Q,K,lse. This keeps inference forward untouched.
- **Backward prep**: replace probs output with `lse` output. Compute `m,l,lse,delta` in passes over keys without storing per-key probabilities/scores. Output buffers: `lse[total]`, `delta[total]` where `total=seqLen*numHeads`.
- **Backward dQ**: take `q,k,v,dAttn,lse,delta,dQ,...` (gains Q, loses probs). Recompute `S=q·k*scale`, `P=exp(S-lse_i)`, `ds=P*(dot(dO,V)-delta)`, accumulate `dQ += ds*K`.
- **Backward dKV**: take `q,k,v,dAttn,lse,delta,dK,dV,...` (gains K, loses probs). Recompute P on-the-fly; accumulate dK,dV.

This changes CausalGqa backward launcher/kernel signatures. All current CausalGqa backward callers are in `SilkLlamaLoRATrainer` (verified by grep) and there are no direct CausalGqa backward tests - so ripple is small. I will confirm caller set before editing.

### Alternative considered

Store lse from forward. Requires forward signature/output change or a second forward kernel; inference callers unaffected if we add overload/new kernel. Not necessary if backward prep can compute lse cheaply (it already does the max/sum passes). Prefer self-contained backward unless profiling shows redundant recompute matters.

## Planned changes

1. **Kernel source (`SilkKernels.cs`)**
   - Update `CausalGqaAttentionBackwardPrep` OpenCL kernel: remove `probs` buffer, write `lse` buffer. Compute max and sum (lse) and delta in two passes without storing score/prob matrix.
   - Update `CausalGqaAttentionBackwardDq`: replace `probs` arg with `lse`, add `q` arg; recompute P from Q,K,lse.
   - Update `CausalGqaAttentionBackwardDkv`: replace `probs` arg with `lse`, add `k` arg; recompute P from Q,K,lse.
   - Keep kernel names stable unless signature incompatibility requires new names; update `KernelNames` only if needed.
   - Keep `MAXHEADDIM` constraints and causal mask semantics.

2. **Launcher (`SilkLauncher.cs`)**
   - Update `CausalGqaAttentionBackwardPrep/Dq/Dkv` signatures and argument binding to match kernels.
   - Preserve method naming where practical; update XML/docs if present.

3. **Trainer (`SilkLlamaLoRATrainer.cs`)**
   - Replace `attnProbsBuf` (`cap*NumHeads*cap`) with `attnLseBuf` (`cap*NumHeads`).
   - Update allocation, dispose/release, and backward calls in `BackwardTransformerBlocks`.
   - Keep trainer behavior/LoRA grad accumulation unchanged.

4. **Tests - synthetic deterministic first (`tests/Nivara.Tests/Gpu/`)**
   - Add direct CausalGqa backward kernel-level tests (new test class or extend `SilkBackwardKernelTests`) with CPU reference:
     - device-vs-device bit-equality (same pattern as existing AttentionBackward test)
     - device-vs-host tolerance (exp rounding)
     - shapes: small causal cases, GQA repeat (`numHeads>numKvHeads`), seqLen 1, odd/small headDim, SmolLM-like shape
     - deterministic random inputs, fixed seeds
   - Add/extend CausalGqa forward parity test only if forward changes; otherwise keep existing Torch parity green.
   - Keep `SilkLlamaLoRATrainerParityTests` green (indirect coverage, includes SmolLM shape all targets).

5. **Docs/changelog (if needed)**
   - Check `docs/TODO.md` removal at end; update CHANGELOG if public behavior/API note is warranted (unlikely - internal Silk kernels/launcher/trainer). `DocsCoveragePins` only if docs/citations change.

## Verification

- [ ] `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` (before commit/push)
- [ ] Targeted GPU tests (ask before running): `SilkBackwardKernelTests`, new CausalGqa backward tests, `SilkAttentionTorchParityTests`, `SilkLlamaLoRATrainerParityTests`.
- [ ] Broader Silk/GPU regression as appropriate (ask before full suite / long runs).
- [ ] Confirm no `attnProbsBuf`/N^2 allocation remains in CausalGqa training path.
- [ ] G2 branch review before deleting this plan.

## Blast radius

- **Direct**: `SilkKernels.cs`, `SilkLauncher.cs`, `SilkLlamaLoRATrainer.cs`.
- **Callers**: CausalGqa backward launchers currently only called by `SilkLlamaLoRATrainer` (grep-verified). CausalGqa forward callers include Qwen/SmolLM/TinyShakespeare runners, trainer, perf gate, tests - forward should remain compatible.
- **Tests**: `SilkBackwardKernelTests`, `SilkAttentionTorchParityTests`, `SilkLlamaLoRATrainerParityTests`, Silk kernels gate/perf (if affected).
- **Risk**: training correctness regression; mitigated by CPU-reference synthetic tests + existing trainer parity tests. Signature ripple is compile-time visible.

## Grounding (G1) notes

- Ground flash-attention/backward recomputation formulas against official docs/samples via microsoft-learn MCP where applicable; also use code-memory for symbol relationships.
- Confirm OpenCL/kernel constraints (`MAXHEADDIM`, `exp` precision behavior, local/private memory) against existing kernel patterns.
- If G1 surfaces any decision/red flag/assumption, stop and involve human before implementation.

## GitHub issues log

- [ ] #1458 — Flash-style Causal GQA attention forward+backward for SmolLM/Qwen on Silk (this plan)

## Execution log

- [x] Create branch `khurram/1458`
- [ ] Write plan and commit
- [ ] G1 grounding (microsoft-learn MCP + code-memory) and human clearance
- [ ] Implement kernel/launcher/trainer changes
- [ ] Add synthetic deterministic CausalGqa backward tests
- [ ] Verify targeted tests
- [ ] G2 review (branch whole + against plan)
- [ ] Remove `docs/TODO.md`
- [ ] Push + PR (explicit user confirmation given in request)
- [ ] Test PR/branch and fix issues
- [ ] Update PR description + concluding comment
