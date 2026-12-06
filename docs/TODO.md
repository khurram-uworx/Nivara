# Plan: Issue #1698 remaining items (stacked on #1699)

## Problem

PR #1699 delivered #1698 opportunity #1 (CLS pooled forward). Remaining feasible items for this stacked PR (`khurram/1698b` -> `khurram/1698`):

- #4 dispatch/arg overhead: q/k/v subviews and CLS ids are re-created/uploaded per forward.
- #2 fused bias+residual+LayerNorm: o-proj and fc2 each do `gemm_row4_bias` (write intermediate) then `layer_norm_residual` (read intermediate+residual). Fusing saves 1 kernel + 1 intermediate global round-trip per site (2 sites/layer, 12/forward).
- #5 GEMM kernel selection: reg-tiled GEMMs exist but runner does not select them (evidence-gated; no default switch without measurement).

Not in scope: #3 full BERT-MLP fusion (high complexity/risk), masked-mean pooling kernel (CLS is current consumer), device-side L2 norm, training-path fusion.

## Grounding (G1)

- `SilkBertEncoderRunner.RunEncoder` (`src/Nivara.Extensions/Silk/SilkBertEncoderRunner.cs`): creates/releases q,k,v subviews every forward; uploads CLS ids on demand. Forward/pooled both use same core.
- `layer_norm_residual` is one work-item per row with full-row mean/var reduction (`src/Nivara.Extensions/Silk/SilkKernels.cs`). Row4 GEMM tiles do not own a full row, so fusion cannot use row4 geometry.
- Feasible #2 shape: one workgroup per output row, compute full GEMM row + bias into local row buffer, then residual+LN reduction, then write normalized output. Same weight layout as existing GEMMs (`bCols x aCols` transposed). MiniLM shapes: 384x384 (o-proj) and 1536x384 (fc2).
- Existing precedent: row-per-work-item LN kernels; fused decode MLP block is single-row only (not prefill shape).
- Risk: row-owned GEMM may be slower than tiled row4 GEMM; win comes from removed intermediate global read/write + dispatch. Must be measured in Release on same device. Keep old path fallback only if needed; prefer one path with evidence.

## Proposed changes

1. **#4 cache/reuse invariants**
   - Cache q/k/v subviews by `rows` (or allocate per runner lifetime / reuse handles) and CLS ids per `(batch,seqLen)` to avoid per-forward create/release/upload when shape unchanged.
   - No behavior change.

2. **#2 fused GEMM+bias+residual+LayerNorm kernel (row-owned)**
   - Add `gemm_bias_residual_layernorm` (+ bf16/fp16 weight variants) in `SilkKernels.cs`.
   - Add launcher `GemmBiasResidualLayerNorm` in `SilkLauncher.cs`.
   - Add runner helpers and replace o-proj+LN1 and fc2+LN2 pairs in `RunEncoder` with fused calls.
   - Keep `Forward`/`ForwardClsPooled` semantics unchanged.

3. **Tests**
   - Add parity test: fused path result matches unfused reference (or full forward parity via existing tests plus new focused test).

4. **Benchmark**
   - Rerun `minilm --silk benchmark` and NivaraVdm `--no-serve`, save to `release/vCurrent/` as after snapshot; compare against PR #1699 numbers.

## Blast radius

- `src/Nivara.Extensions/Silk/SilkKernels.cs` (new kernels)
- `src/Nivara.Extensions/Silk/SilkLauncher.cs` (new launcher)
- `src/Nivara.Extensions/Silk/SilkBertEncoderRunner.cs` (RunEncoder wiring + caching)
- `tests/Nivara.Tests/Gpu/SilkBertNarrowParityTests.cs` (parity)
- No PublicAPI change expected.

## Verification

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- `dotnet build` affected projects (Release)
- targeted GPU parity tests (ask before long runs; user gave go-ahead for test/benchmark workflow)
- MiniLM benchmark + NivaraVdm before/after (same machine)

## GitHub issues log

- [ ] #1698 — remaining opportunities tracked (this PR targets #2/#4; #3/#5/#6/mean-pooling/training remain)

## Commits (planned)

1. `docs: plan #1698 stacked fusion work in TODO.md`
2. `perf(silk): reuse cached qkv subviews and cls ids in BERT runner`
3. `perf(silk): add fused gemm bias residual layernorm kernel`
4. `perf(silk): use fused layernorm epilogue in BERT encoder`
5. `test(silk): cover fused BERT encoder parity`
6. benchmark/docs updates as needed + remove TODO.md
