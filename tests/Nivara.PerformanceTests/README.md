# Nivara.PerformanceTests

Console benchmark harness for the **storage consolidation** (single
`ColumnStorage<T>`) that ran as Task 7 of the storage plan (plan archived in
git history). It doubles as the perf gate for the AutoDiff refactor (span-based
`GradKernels`, inference-default `GradientUtils.Grad()`). It is a plain
stopwatch harness — no BDN dependency — so it runs portably anywhere `dotnet`
is available.

## Scenarios

| Scenario | What it measures |
|---|---|
| `ColumnAdd 1M x float` | `NivaraColumn<float>.Add(NivaraColumn<float>)` — the columnar binary-op path |
| `ColumnSigmoid 1M x float` | Raw kernel — `TensorPrimitives.Sigmoid` over a pre-allocated 1M destination (the `NivaraColumn<float>.Sigmoid()` extension was removed in Task 8 of the refactor) |
| `Span chain 1M x 3 ops (raw)` | `TensorPrimitives.Add`/`Multiply`/`Subtract` into three pre-allocated 1M destinations — zero-allocation control for the wrapper-cost isolation (P3) |
| `Column chain 1M x 3 ops (wrapper)` | Same three ops through `NivaraColumn<float>.Add`/`Multiply`/`Subtract`, which allocate a fresh result column per op — isolates the column+storage wrapper cost (P3) |
| `Fused chain 1M x (Salary*1.1)+1000-Tax` | The fused-evaluator compiled target for `Col("Salary") * 1.1 + 1000 - Col("Tax")` at a vectorized length (gates on the `KernelSelector` heuristic) |
| `Linear forward [32x256] -> [32x256]` | `Linear<float>` inference forward (no `Grad()` scope) |
| `Linear forward+backward [32x256]` | `Linear<float>` forward + `Backward` inside `GradientUtils.Grad()` |
| `TransformerBlock forward [32x64, 4 heads]` | `TransformerBlock<float>` inference forward |
| `Attn per-seq forward [B16 L128 D64 H4]` | `ReverseGradOperations.MultiHeadAttention` looped over 16 sequences — per-head `Slice`/`Transpose` graph nodes, causal mask per sequence |
| `Attn batched forward [B16 L128 D64 H4]` | `ReverseGradOperations.BatchedMultiHeadAttention` — heads packed once, fused QK^T/softmax/PV per-head `TensorPrimitives` row kernels (issue #86) |
| `Attn per-seq fwd+bwd [B16 L128 D64 H4]` | Per-seq `MultiHeadAttention` forward + `Backward` inside `GradientUtils.Grad()` |
| `Attn batched fwd+bwd [B16 L128 D64 H4]` | `BatchedMultiHeadAttention` forward + `Backward` inside `GradientUtils.Grad()` |
| `RowScore per-row copy+dot [10k x 128]` | Status-quo row scoring — per row, copy 128 column values into scratch then `TensorPrimitives.Dot` (10k dots) |
| `Frame RowDot [10k x 128]` | Public `NivaraFrame.RowDot` — row-major materialization + `TensorsHelper.RowDot` (#138, #141) |
| `Frame Slice [10k x 128]` | Public `NivaraFrame.Slice(0, 5000)` — the reflection-free `IColumn.Slice` path (#173) |
| `RowDot kernel raw [10k x 128]` | Raw `TensorsHelper.RowDot` over a pre-built row-major buffer + null mask — the kernel floor (#141) |
| `RowCosineSimilarity kernel raw [10k x 128]` | Raw `TensorsHelper.RowCosineSimilarity` over a pre-built row-major buffer — kernel floor with norm (#141) |
| `Streaming cancel mid-stream 200k rows x 10k chunk` | Phase 4 AC2 probe (#266): `StreamingExecutionStrategy.ExecuteAsync` over a chunk-capable source, cancelled after ~3 chunks. Asserts a clean `OperationCanceledException` with prompt unwind (#280 fixed — the consumer-side catch now uses `TryComplete()`, observes the producer, and disposes in-flight/channel-buffered frames, so the OCE is no longer masked by `ChannelClosedException`). B/op captures the frames the cancelled path disposes |

Each scenario reports **ops/s**, **ns/op**, **bytes/op** (`GC.GetAllocatedBytesForCurrentThread`
delta), and **gen0/op** (`GC.CollectionCount(0)` delta).

- --silk-laya-forward — Silk Laya GPU forward profile on ModernBERT-large checkerboards (F32, requires the Laya checkpoint): 1 warmup + 3 timed passes at seq lengths 40/48/119/512; exits 0 on clean structural guards, 1 on a void.

## Running

```pwsh
dotnet run --project tests/Nivara.PerformanceTests -c Release
# or, without a restore:
tests/Nivara.PerformanceTests/bin/Release/net10.0/Nivara.PerformanceTests.exe
```

### On-demand helper modes

Two opt-in flags run standalone checks that are not part of the scenario table or the
no-regression gate — reach for them while working on the relevant area instead of building
a throwaway harness:

- `--dataset-test` — DatasetGenerator determinism/row-count/field-range validator
  (IncidentLab data sets). Full run ~148 s here (Release, 2026-10-11). Its row-group
  leg writes the full five-file dataset through `DatasetGenerator.GenerateFromRecordCount`;
  folding the deleted private helper into that call (5,000 records → 5 parquet row
  groups) was runtime-neutral — 148.12 s → 147.74 s across single runs, inside
  run-to-run noise, since the ~34k extra rows sat against four 10M-row legs. The generator scale unit is now 1,000,000 records. That 148 s figure is the old 10M unit and will not be rerun.
- `--safetensors-mmap [<path>]` — A/B of the safetensors string-path load (#392):
  memory-mapped `SafeTensorsLoader.Read(path)` vs copy-into-`byte[]`
  `SafeTensorsLoader.Read(File.ReadAllBytes(path))`. Reports per-load ms, sampled
  managed-heap high-water (`GC.GetTotalMemory`), and retained-after-GC over 3 alternating
  rounds. Defaults to `samples/data/qwen2.5-0.5b-instruct/model.safetensors` when no path
  is given.
- `--metrics` — throughput and allocation picture for the frame-scoped metrics
  operations (`RegressionSummaryFrame`, `ConfusionMatrixFrame`, `PerClassMetricsFrame`) at
  n = 1e4/1e5/1e6 and k = 10/100/1000, plus a class-count curve that makes the O(k²)
  confusion-matrix frame growth in `docs/METRICS.md` concrete. Human-run only.
- `--vdm-head-profile` — Release timings for `VdmLinearChoiceHead` temperature calibration
  and one training epoch at 1k/10k examples, 3/20/100 options, dims 384/768, plus a single
  9-example × 300-epoch train. Synthetic embeddings. Writes `release/vCurrent/vdm-head-profile.txt`
  when the repo root is found. No pass/fail threshold. Human-run only.
- `--vdm-head-batch` — one-epoch mini-batch comparison (`batchSize` 32, 256, and the full set)
  at 1k/10k examples, 100 options, dims 384/768. Writes `release/vCurrent/vdm-head-batch.txt`.
  Human-run only.
- `--spaceops-mmd` — interleaved A/B of the scalar vs `TensorPrimitives.Dot` quadratic
- `--spaceops-silk` — CPU vs Silk SpaceOps A/B (k-NN + MMD) at n=512/1024, d=128/384/768 (issue #1903); human-run, requires OpenCL
  form in `SpaceOps.PopulationShiftRbfMmd` at n = 512/1024 with 199 permutations, plus a
  small exact-tie probe showing the SIMD summation-order difference. Human-run only.
  Recorded 2026-12-17 (Release, X64, median of 7 interleaved rounds, 199 permutations):
  scalar 70.58 ms vs SIMD 20.40 ms at n = 512 (3.46x), scalar 288.09 ms vs SIMD
  86.65 ms at n = 1024 (3.32x). SIMD was not adopted for #1904 because the identical
  3+3 exact-tie case changes seeded P from 0.1 to 1; the scalar loop is retained for
  reference parity.
- `--chunked-baseline` (aliases `--chunked`, `--chunked-vs-flat`) — establishes the
  one-copy cost baseline for chunked-vs-flat column operations (#1076) and the
  slice-allocation churn baseline (#1093). Prints interleaved A/B distributions
  for flat vs. 2 / 8 / 64 chunks for add, multiply, subtract, divide, equality,
  inequality, and the ordered comparisons (scalar and column variants), null-bearing operands
  (mask copy path), the materialised (cached) second call, slice-then-op (no
  materialisation yet), pure slice-only cells (multi-chunk span vs single-chunk
  result, isolating allocation/structural churn from materialisation), and a
  repeated sliding-window slice batch across a chunk boundary (streaming-window
  churn shape). Human-run only.

  **Decision record (2026-12-26, pre-kernel).** `dotnet run -c Release --project tests/Nivara.PerformanceTests -- --chunked-baseline`. Runtime 11.0.1, X64, 1,000,000 rows, 30 interleaved rounds, noise band ±3%. A kernel was added only when the uncached median ratio (chunked / flat) was greater than 1.15 at 8 or 64 chunks. Cached ratios were not used. Pure-slice cells stay with #1093. These numbers are the decision record, not a live invariant.

  | Cell | 2 chunks | 8 | 64 | Kernel |
  | --- | ---: | ---: | ---: | --- |
  | scalar add | 1.972 | 2.034 | 2.013 | yes |
  | column add | 14.892 | 22.362 | 27.965 | yes |
  | equals scalar | 1.924 | 2.273 | 2.255 | yes |
  | equals column | 14.169 | 15.754 | 18.907 | yes |
  | greater-than scalar | 1.777 | 2.263 | 2.031 | yes |
  | greater-than column | 14.750 | 16.588 | 16.216 | yes |
  | less-than scalar | 1.860 | 2.207 | 2.090 | yes |
  | less-than column | 14.773 | 16.410 | 19.811 | yes |
  | scalar add with nulls | 2.219 | 2.067 | 2.142 | yes, same scalar-add kernel |
  | column add with nulls | 2.965 | 4.109 | 4.303 | yes, same column-add kernel |

  Slice-then-add is the same scalar-add path (8 chunks 2.168, 64 chunks 2.264; with nulls 2.160 and 2.306). No slice pooling.

  **Sibling record (2026-12-26, pre-kernel for these cells only).** Same command, runtime, and rule. The original add/equals/greater-than/less-than cells in this run are post-kernel and are not a replacement for the table above. `SubtractFrom` and `DivideBy` were not separate cells; they use the scalar subtract and divide materialise path, which cleared, so they were gated with those operations. Every cell below cleared 1.15 at 8 and at 64 chunks.

  | Cell | 2 chunks | 8 | 64 | Kernel |
  | --- | ---: | ---: | ---: | --- |
  | multiply scalar | 2.175 | 2.117 | 1.805 | yes |
  | multiply column | 19.050 | 17.539 | 15.889 | yes |
  | subtract scalar | 1.946 | 1.746 | 1.949 | yes |
  | subtract column | 13.587 | 19.428 | 20.114 | yes |
  | divide scalar | 1.347 | 1.731 | 2.082 | yes |
  | divide column | 10.443 | 10.059 | 12.865 | yes |
  | not-equal scalar | 2.106 | 1.796 | 2.764 | yes |
  | not-equal column | 10.951 | 11.453 | 15.239 | yes |
  | gte scalar | 1.684 | 1.853 | 2.322 | yes |
  | gte column | 13.743 | 11.135 | 15.983 | yes |
  | lte scalar | 1.775 | 1.725 | 2.811 | yes |
  | lte column | 11.886 | 11.733 | 15.531 | yes |
- `--string-layout` — issue 2081 measurement probe. 1,000,000 ASCII rows, lengths 16–32,
  cardinalities 100 / 10,000 / all distinct. Compares a `string[]` with a local native-endian
  UTF-16 byte buffer plus `int` offsets. Sort is an argsort: `string.CompareOrdinal` versus
  `ReadOnlySpan<char>.CompareTo(..., StringComparison.Ordinal)`. Groupby hashes are
  filled before the timed region; the timed work is equality (`string.Equals` versus
  `SequenceEqual` on the char span). Five warmups, 30 rounds, the first side alternates,
  noise band ±3%. Ratio = median(`string[]`) / median(variable-binary). Greater than 1 means
  the byte layout is faster. Prints `bar: hit` or `bar: missed`. A hit is not a landing order.
  Not part of `release/run-benchmarks.cmd`. Debug builds exit without a bar.

  `dotnet run -c Release --project tests/Nivara.PerformanceTests -- --string-layout`

  **Decision record (2026-12-26).** `dotnet run -c Release --project tests/Nivara.PerformanceTests -- --string-layout`. Runtime 11.0.1, X64, little-endian, culture en-US, seed 2081, 1,000,000 ASCII rows, lengths 16–32, 30 interleaved rounds, 5 warmups, noise band ±3%. That run's sort cell used culture-sensitive `string.CompareTo`. Ratio = median(`string[]`) / median(variable-binary). The repeated cardinalities reuse one `string` instance per distinct value, so `string.Equals` can return on reference identity; the byte span cannot. These numbers are the decision record, not a live invariant. The layout was not landed. Production string order is now ordinal (`ElementOrder`), and the probe sort cell matches that. A later run will not reproduce this table.

  | Cell | string[] ms | variable-binary ms | ratio | vb wins | Bar |
  | --- | ---: | ---: | ---: | ---: | --- |
  | sort, 100 distinct | 1394.972 | 4289.698 | 0.325 | 0/30 | no |
  | groupby, 100 distinct | 8.485 | 29.578 | 0.287 | 0/30 | no |
  | sort, 10,000 distinct | 2143.009 | 4956.956 | 0.432 | 2/30 | no |
  | groupby, 10,000 distinct | 9.921 | 24.725 | 0.401 | 0/30 | no |
  | sort, all distinct | 2263.434 | 2176.926 | 1.040 | 14/30 | no |
  | groupby, all distinct | 62.937 | 35.263 | 1.785 | 30/30 | yes |

  The mechanical 1.30 bar fired on groupby at all distinct only. Sort is slower at 100 and 10,000 and a wash at all distinct. Groupby is slower at 100 and 10,000. Decision: do not land. One cell does not pay for those regressions or for a second string storage type. The probe prints `bar: hit` or `bar: missed`, never a landing order.
- `--gemm` — tiled-GEMM regression gate (#435): the lasting promotion of the deleted
  `%TEMP%\opencode\gemm-measure\` harness. Loads all ten ILGPU GEMM kernels
  (`samples/Nivara.Samples/Gpu/GemmKernels.cs` — `OneToOne`, `Row4`, the M2 fused
  siblings `Row4Bias`/`Row4Gelu`/`Row4Relu`/`Row4Qkv`, and the four #440 tile geometries
  `Reg2x2K16`/`Reg2x2K32`/`Reg4x2K32`/`Reg1x8K16`) through the public `IlgpuRuntime` and
  runs them over the model GEMM shapes (DistilBERT 768/3072, MiniLM 384/1536, seq-len 128),
  the Laya / ModernBERT-large shapes (d=1024, fused input|gate Wi=5248, ffn=2624, seq-len
  512, plus the 2-layer decision head and the act/scorer tail), and the padded-grid edge
  shapes (non-multiple-of-16 rows/K/cols, plus non-multiple-of-32 cases for the #440 tiles).
  Each (kernel, shape)
  cell is gated `maxAbs(gpu − double-precision truth) ≤ 1e-3` and timed best-of-25
  synchronized launches, reporting GMAC/s; exit code 0 = pass, N = failed cells,
  10 = UNBUILT (no OpenCL GPU). Runs on AC power only — the harness warns on battery
  because the iGPU throttles flat (the correctness leg still runs). Re-run after any
  driver/IGC bump and compare the GMAC/s column (docs/ACCELERATION.md §1). The baseline below was
  recorded on this machine's first run.

  **The four #440 geometries additionally assert byte-identity to Row4**, and are kept as a
  labelled negative baseline: they were measured 2026-09-29 and every one of them is *slower*
  than Row4 on every shape, because on this iGPU shared-memory capacity per group dominates
  shared-memory traffic per MAC. Nothing routes at them; they stay so the result stays
  reproducible, and so nobody re-attempts the same geometry without reading the baseline
  below — but see the supersession note on that table, because Row4's denominator has since
  moved. The byte-identity assertion is not decorative — it is what caught an ILGPU lowering
  bug (#468) that the `maxAbs` tolerance alone would have argued with.

  **Every cell also asserts its f32 bits against a committed fingerprint**
  (`gemm-f32-baseline.json`, FNV-1a 64 over `BitConverter.SingleToInt32Bits`, keyed
  `variant|shape`, recorded pre-migration so the #468 migration could be proved a no-op).
  Tolerance cannot catch a kernel that is *reliably* wrong inside the band, and these kernels
  promise exactness — same f32 values, same ascending-K order — so the gate asserts the bits:

  ```
  Fingerprint PASS - 171 of 171 baseline cells bit-identical
  ```

  A normal run only ever compares. Re-recording the reference takes an explicit
  `--gemm --write-gemm-baseline`, because a gate that can rewrite its own reference is a gate
  whose green means nothing. A missing baseline file is a **failure**, not a pass: with nothing
  to be exact against, the run verified nothing. The file is keyed by device *and* toolchain
  (`OpenCL <version>, driver <CL_DRIVER_VERSION>`, read from the ICD — `CLDevice.DeviceVersion`
  is the OpenCL version, not the driver), so a driver bump reports one `Fingerprint NOT VERIFIED`
  line naming both toolchains instead of 171 numeric failures that read like a kernel
  regression. Coverage is always reported as "N of M baseline cells", never as a bare count of
  what the run happened to measure.

#### GEMM gate baseline (2026-09-19)

`dotnet run --project tests/Nivara.PerformanceTests -c Release -- --gemm` — Intel Core
Ultra 7 255H (Arc iGPU via OpenCL/ILGPU 1.5.3), AC line. 36 cells, all PASS
(`maxAbs ≤ 1e-3`). Per-shape worst maxAbs and the best kernel's GMAC/s:

| shape | maxAbs (worst kernel) | GMAC/s (best kernel) |
|---|---|---|
| distilbert qkv/o [128·768·768] | 4.06e-5 | 180 (Row4Bias) |
| distilbert fc1 [128·768·3072] | 5.27e-5 | 183 (Row4Bias) |
| distilbert fc2 [128·3072·768] | 1.70e-4 | 177 (Row4Bias) |
| distilbert head [128·768·2] | 2.19e-5 | 3 (OneToOne; launch-overhead bound) |
| minilm qkv/o [128·384·384] | 1.86e-5 | 139 (Row4) |
| minilm fc1 [128·384·1536] | 2.42e-5 | 164 (Row4Gelu) |
| minilm fc2 [128·1536·384] | 8.18e-5 | 164 (Row4) |
| minilm head [128·384·2] | 9.81e-6 | 3 (OneToOne; launch-overhead bound) |
| edge padded rows [100·770·70] | 3.47e-5 | 55 (Row4) |
| edge padded K [64·1032·130] | 4.64e-5 | 68 (OneToOne) |

The maxAbs values reproduce the documented f32-vs-DP summation-order floor exactly
(K=768 → 4.0e-5, K=3072 → 1.7e-4), leaving ~25–250× margin to the 1e-3 gate and ~6 orders
to the Row4 `colBase`-class bug signal (~40). GMAC/s is load-sensitive (this run read the
Arc iGPU at ~half the idle-machine scenario benchmark 303–379 GMAC/s, docs/ACCELERATION.md §1) —
the correctness gate is the primary contract; compare GMAC/s moves, not absolutes.

#### GEMM gate baseline (2026-09-27, Laya shapes extended)

70 cells, all PASS. The nine pre-existing shapes reproduce the 2026-09-19 rows above; these
are the ten Laya shapes, which is what the Laya backend decision (#449) turns on. Gate
runtime 94 s on AC. *(A tenth pre-existing shape, `distilbert qkv/o [128x768x768]`, was
accidentally dropped by commit `05fc6bb` on 2026-09-29 and restored later the same day,
so this row count reads nine where it read ten at the time. Its 2026-09-27 figures were
Row4 182 GMAC/s, maxAbs 4.00e-5.)*

| shape | maxAbs (worst kernel) | GMAC/s (best kernel) |
|---|---|---|
| laya qkv [512x1024x3072] | 7.18e-5 | 202 (Row4 / Row4Bias / Row4Qkv, tied) |
| laya attn out [512x1024x1024] | 6.46e-5 | 202 (Row4) |
| laya fc1 (Wi) [512x1024x5248] | 7.18e-5 | 205 (Row4) |
| laya fc2 (Wo) [512x2624x1024] | 1.68e-4 | 197 (Row4 / Row4Bias, tied) |
| laya head ff1 [512x1024x4096] | 7.18e-5 | 204 (Row4Bias) |
| laya head ff2 [512x4096x1024] | 2.40e-4 | 155 (Row4Bias / Row4Relu, tied) |
| laya act 1 [512x1028x256] | 5.79e-5 | 188 (Row4 / Row4Bias, tied) |
| laya scorer 1 [8x1024x1024] | 4.41e-5 | 59 (Row4Bias) |
| laya scorer 2 [8x1024x1] | 1.34e-5 | under 1 (launch-overhead bound) |
| laya qkv@128 [128x1024x3072] | 6.54e-5 | 193 (Row4Bias / Row4Qkv, tied) |

The pre-existing rows also drifted up to 182-189 GMAC/s from 177-183 in the same session,
which is the load-sensitivity the note above warns about rather than a kernel change - the
ten shapes added here cannot affect ten other shapes' timings, since `DpCore` is computed
once per shape and the variants loop is per shape.

`laya scorer 1`/`2` are M=8 and M=8/N=1: too few rows and columns to fill the device, so
they are launch- and bandwidth-bound at 59 and under 1 GMAC/s. They are in the gate because
they are Laya's real decision-tail shapes, and a gate that only measures fat shapes would
miss the tail. `laya head ff2` is the one Laya shape that does not reach 190 (155 GMAC/s):
K=4096 with N=1024 is a worse aspect ratio for the 16x16 tile than the other head shapes.

#### GEMM gate baseline (2026-09-29, #440 tile geometries — a measured negative)

> **Superseded as a comparison on 2026-09-30, not re-recorded — read this before using the ratios.**
> The denominator moved. `Row4` and its fused siblings were migrated off two `SharedMemory.Allocate2D`
> calls onto a single wide `Allocate2D` (#468) and came out **~20% faster** on the same shapes
> (Row4 +19.9% median over 22 shapes, per-cell run-to-run noise median 1.2%). The four `#440`
> geometries were *not* touched and still stage their tiles through the 1D
> `SharedMemory.Allocate<float>` form, so re-recording this table today would compare 1D addressing
> against 2D and book the ~20% form difference as if it were a tile-geometry effect — which is the
> one thing this table exists to isolate. The table below is therefore left exactly as measured on
> 2026-09-29 and is kept only as the record of that experiment. The port to one addressing form is
> done (#470); re-running --gemm and re-recording the table on this machine is outstanding work.
> Until that lands, treat "no geometry wins" as a statement about the 1D form the family was built
> in, not about the geometries.

171 cells, all PASS, plus **byte-identity PASS** against Row4 on all #440 cells. Same machine,
AC line. The four new geometries are the *plain* kernels only — the fused-epilogue siblings
were not built, because the plain ones did not win and a sibling cannot beat its base.

Ratio to Row4 on the same shape (GMAC/s, `1.00x` = parity, below 1 = slower):

| shape | Row4 GMAC/s | 2x2@KT16 | 2x2@KT32 | 4x2@KT32 | 1x8@KT16 |
|---|---|---|---|---|---|
| laya qkv [512x1024x3072] | 201 | 0.74x | 0.60x | 0.76x | 0.82x |
| laya fc1 (Wi) [512x1024x5248] | 202 | 0.71x | 0.58x | 0.73x | 0.79x |
| laya fc2 (Wo) [512x2624x1024] | 197 | 0.75x | 0.60x | 0.77x | 0.81x |
| laya attn out [512x1024x1024] | 203 | 0.74x | 0.59x | 0.74x | 0.84x |
| laya head ff1 [512x1024x4096] | 204 | 0.76x | 0.58x | 0.76x | 0.82x |
| laya head ff2 [512x4096x1024] | 155 | 0.89x | 0.67x | 0.98x | **1.01x** |
| laya act 1 [512x1028x256] | 189 | 0.76x | 0.60x | 0.74x | 0.84x |
| laya qkv@128 [128x1024x3072] | 193 | 0.73x | 0.58x | 0.77x | 0.78x |
| laya scorer 1 [8x1024x1024] | 59 | 0.41x | 0.42x | 0.25x | 0.37x |
| distilbert qkv/o [128x768x768] | 182 | 0.69x | 0.60x | 0.74x | 0.73x |
| distilbert fc1 [128x768x3072] | 189 | 0.72x | 0.59x | 0.76x | 0.78x |
| distilbert fc2 [128x3072x768] | 186 | 0.68x | 0.60x | 0.76x | 0.72x |
| minilm qkv/o [128x384x384] | 135 | 0.68x | 0.62x | 0.64x | 0.64x |
| edge padded rows [100x770x70] | 61 | 0.64x | 0.74x | 0.43x | 0.43x |
| edge padded K [64x1032x130] | 69 | 0.61x | 0.70x | 0.42x | 0.35x |

The three `#440`-only edge shapes (`edge 1x8 N=100`, `edge 4x2 M=20 N=40`, `edge 2x2 K=17`)
are gated for correctness — byte-identity and halo handling — but are left out of this table
because their absolute rates are so low that the ratio is mostly launch overhead in both
numerator and denominator. Read their rows from the run output when you need them.

**No geometry wins.** The best cell is 1.01x on `laya head ff2` — the one shape already known
to be weak at 155 GMAC/s — and that is a wash inside run-to-run noise. Everything else is a
regression. The launch-bound narrow shapes (`head`, `scorer`) regress hardest, as they should:
a wider tile means fewer groups, so fewer items to hide launch latency behind.

**Why, since the family was built on a theory that did not hold.** The premise was
*shared-memory traffic per MAC* — 2x2 needs 4 shared reads per 4 MACs against Row4's 5, a 20%
cut. The binding constraint on this device is *shared-memory capacity per group*. The pair that
isolates it: `2x2@KT16` and `2x2@KT32` have identical blocking factors, so identical reads per
MAC, and differ only in footprint (4 KB vs 8 KB per group).

**Scope that claim honestly, because the unscoped version is false on 6 of 15 shapes.** On the
nine largest shapes — the ones that carry the throughput — 2x2@KT32 is **18–25% slower than
2x2@KT16, every one of them**. It weakens to 8–13% on mid shapes, and it *inverts* on the three
launch-bound ones, where 2x2@KT32 comes out 2–16% **faster** (`laya scorer 1`, `edge padded
rows`, `edge padded K`). Footprint dominates where the device is saturated with work and is not
a predictor at all where there are too few work groups to saturate it — at which point group
count dominates instead.

`4x2@KT32` is consistent with that mechanism rather than with the traffic metric: it has the
best traffic ratio in the family (0.75 reads/MAC) and the worst footprint (12 KB), and it lands
mid-pack. So going from Row4's 5 KB to 8–12 KB costs more co-resident work groups than the
20–40% traffic saving returns. See [ILGPU.md](../../tests/Nivara.GpuProbe/ILGPU.md) §10.1.

**A second finding, about the gate rather than the kernel.** All four geometries were *wrong*
on the first run (maxAbs 20–119) and `1x8@KT16` failed to compile at all, from an ILGPU OpenCL
lowering bug (#468): two `SharedMemory.Allocate2D` calls in one kernel whose extents disagree
get the second tile mis-placed. `2x2@KT32` passed throughout, and the tell is that its two tiles
happen to share a 32x32 extent, so the lowering has nothing to disagree about. Fixed with a
single `SharedMemory.Allocate<float>` and hand-computed 2D offsets. Nothing about the failure
was visible in the source — every extent, stride and element index was in bounds and the load
destination equalled the read source. **The byte-identity assertion is what caught it**; the
`maxAbs` tolerance would have been argued with.

#### `--gemm-legs` - where the wall-clock actually goes

`dotnet run --project tests/Nivara.PerformanceTests -c Release -- --gemm-legs`

Attributes a whole encoder layer's GPU time to individual kernel *legs* rather than to the GEMM
as one bucket: `BatchedAttention`, all GEMM shapes, `LayerNorm1D`, `SplitColumns`, `GeGlu`,
`Add`, `Rotary`. Profiling, not a gate — it exits 0 and asserts nothing. It exists because the
GEMM-throughput work started from a claim that GEMM is ~99.9% of the cost, and that claim is
about a share of *arithmetic*, not of time.

The claim does not survive contact with the clock. Laya at 512 rows / d=1024 / 28 layers,
2221.12 ms total: **BatchedAttention 1266.87 ms (57.0%)**, GEMM across four shapes 870.84 ms
(39.2%), `LayerNorm1D` 28.15 (1.3%), `SplitColumns` 27.86 (1.3%), `GeGlu` 11.77, `Add` 9.06,
`Rotary` 6.49. ModernBERT base, 1536.53 ms total: **BatchedAttention 939.22 ms (61.1%)**, GEMM
35.3%. So attention — not GEMM — is the single largest leg, and the two are the same order of
magnitude rather than one dwarfing the other. `BatchedAttention` carries the RoPE band
internally but has three unconditional `j < seqLen` passes, so `band` currently reduces no work
at all. Tracked as **#447**.

An earlier run of this probe on **battery** gave attention 51.3% / GEMM 45.4% on Laya. Battery
compressed the gap rather than inventing it — the AC run shifts attention *up* to 57.0% — so
the conclusion strengthened. Worth knowing that the ratio moved ~6 points between power states,
if you ever have to compare a battery figure against an AC one.

**On the `band` parameter, because it is easy to misread 57% as optimistic or pessimistic when
it is neither.** The probe passes `GlobalAttentionBand` for every layer, and ModernBERT-large
is a 3:1 global:sliding mix with `SlidingWindow = 256`, so the natural worry is that this
overstates the real cost. It does not: `BatchedAttention` sweeps `for (int j = 0; j < seqLen;
j++)` three times unconditionally and uses `band` only to decide whether to overwrite a score
with `-inf`. Its cost is therefore **identical for a sliding band**, so no choice of band in
this probe could have changed the number. 57% is what the kernel actually costs today.

The useful corollary is the opposite of the worry: 57% is an upper bound on what attention
*would* cost once the band is made to reduce work rather than only mask it, which is exactly
what #447 would do. **The prize is larger than 57%, not smaller** — and that gap between the
current cost and the banded cost is the size of the opportunity.

Run this before optimising anything on the GPU path. It is the difference between a real 51%
and an assumed 99.9%.

#### `--gpu-alloc` - device-memory ceiling

`dotnet run --project tests/Nivara.PerformanceTests -c Release -- --gpu-alloc`

Answers one binary question: can the iGPU back Laya's working set? Laya's checkpoint is
421,293,830 F16 parameters and the GPU path is F32-only, so F32 needs
`421,293,830 * 4 B = 1.685 GB` (1.569 GiB) of device buffers. Every published GPU row in
`samples/NivaraInference/README.md` is 66-110M parameters (0.26-0.44 GB), so this is a 4-6x
jump beyond anything known to work on this device.

Allocation is chunked at 64 MiB rather than taken as one contiguous block, because Laya's
working set is an embedding table plus ~200 per-layer weight tensors - the real question is
whether the device can back many medium buffers totalling 1.569 GiB. Every chunk is
host-filled and a sample read back, since a reservation that succeeds but cannot be written
is not a working set. Targets step 256 MB to 3 GB so a failure localises to a size.

Exit 0 = Laya's working set allocated, filled and verified; 1 = it did not; 10 = UNBUILT.

Measured 2026-09-27, AC, Intel Arc iGPU (7.559 GiB reported):

| target | buffers | alloc ms | fill GB/s | result |
|---|---|---|---|---|
| 256 MB | 4 | 26.7 | 6.79 | ok |
| 512 MB | 8 | 40.4 | 7.68 | ok |
| 1.000 GB | 16 | 87.3 | 8.04 | ok |
| 1.500 GB | 24 | 104.1 | 8.33 | ok |
| **1.569 GiB (Laya F32)** | 26 | 109.1 | 8.31 | **ok** |
| 2.000 GB | 32 | 245.7 | 8.26 | ok |
| 3.000 GB | 48 | 788.5 | 7.58 | ok |

Allocation cost is superlinear - 109 ms at 1.569 GiB but 789 ms at 3 GB for 1.9x the
memory, which is driver paging/eviction rather than anything in Nivara. It does not affect
a one-time load, but it means the headroom above Laya's size is narrower than the raw
7.559 GiB figure suggests.

**The `alloc ms` and `fill GB/s` columns are not a contract; the verdict is.** Four
consecutive runs on the same machine and AC line gave Laya's row 109.1 / 147.7 / 133.1 /
100.6 ms and 8.31 / 7.32 / 7.18 / 7.77 GB/s, and the 1.500 GB row ranged 104-259 ms. Every
run returned exit 0 with the same verdict, so the answer is stable and the timings are not.
Read this mode as a binary gate plus a rough fill-rate estimate; do not threshold on the
milliseconds. (Same class of instability as the single-row variance noted under
`--cpu-gemm`.)

#### `--silk-gemm` - Silk-only GEMM baseline

`dotnet run --project tests/Nivara.PerformanceTests -c Release -- --silk-gemm`

Native Silk-only GEMM baseline/comparison harness (no ILGPU leg): runs the Silk `gemm`
kernel over the standard GEMM shapes and compares output + timing against an ascending-K
CPU reference (mul+add). Exits 0 on full parity, 10 when the Silk runtime is unavailable.
Usable on Silk-only machines where `--silk-kernels` cannot run.

#### `--lora-profile` - LoRA-enabled decode profiling (#1553)

`dotnet run --project tests/Nivara.PerformanceTests -c Release -- --lora-profile`

Human-run on a machine with an OpenCL GPU. Profiles SmolLM-135M and Qwen2.5-0.5B synthetic
decode with f32 and int8 base weights, no-LoRA vs all-7-target LoRA (Q,K,V,O,Gate,Up,Down,
rank 8, alpha 16, fp32 A/B), and flash-decode off/on when LoRA is active. Reports per-phase
Finish-sync attribution (Embed, QKV, RoPE, CacheCopy, Attn+O, MLP, Final+LM, Argmax),
dispatch/token, and profiled tok/s. Profiling is attribution mode, not steady-state throughput.
Captures data before adding specialized LoRA-aware int8/bf16 kernels; generic `gemm_gemv_int8` /
`gemm_int8` were added for correctness.

#### `--cpu-gemv` - managed single-row GEMV vs OpenBLAS

`dotnet run --project tests/Nivara.PerformanceTests -c Release -- --cpu-gemv`

Human-run. Agents do not run this command. M=1 was excluded from `--cpu-gemm`. The
mode compares `GradKernels.MatMulTransposedB` at `aRows == 1` with `cblas_sgemv` at
1, 4, and 8 OpenBLAS threads. Shapes are hidden widths 384/768/1024/4096 and the
same K against N=30522. The numeric gate is `maxAbs <= 1e-3` against a double-precision
dot. It does not register a provider. Production dispatch is `IGemvProvider`,
opt-in via `--openblas`, using the same `--openblas-threads` pool. Exit 2 if
`lib/libopenblas.dll` is missing; exit 1 if a leg fails the numeric gate.

#### `--cpu-gemm` - CPU GEMM ceiling

`dotnet run --project tests/Nivara.PerformanceTests -c Release -- --cpu-gemm`

Measures what the CPU can do at the same shapes the GPU gate uses, so the two backends are
compared on identical inputs rather than across harnesses. **Four in-tree legs**, all gated
`maxAbs(leg - double-precision truth) <= 1e-3` against the same truth the GPU gate uses, plus
**four optional OpenBLAS legs** (below). Timing is 1 untimed warmup per leg followed by 20
interleaved rounds (first-measured leg alternates each round); `median ms` is the median of those
20 rounds and `min ms` is the fastest of them.

| leg | what it is |
|---|---|
| `AutoDiff` | `GradKernels.MatMulTransposedB`, B as `[N x K]`, no per-call transpose - what the AutoDiff path calls |
| `BTranspose` | `GradKernels.MatMul`, B as `[K x N]`, transposes B on every call |
| `Blocked` | probe-local `Parallel.For` + `Vector<float>` register accumulators held across the whole K loop, A and B read in place with no `RentCopy` and no staging copy |
| `NoRentCopy` | probe-local copy of `MultiplyCore`'s parallel path that reads A in place (no `RentCopy`, no `clearArray`) — isolates the pooled-copy cost; added in #458 |
| `Blas 1t` | `cblas_sgemm`, B as `[N x K]` (`TransB=Trans`), one OpenBLAS thread — optional, see below |
| `Blas 1t-NT` | same call with B as `[K x N]` (`TransB=NoTrans`) — isolates the B-layout question from the thread-pool question |
| `Blas Nt` | `Blas 1t` with `ProcessorCount` OpenBLAS threads |
| `Blas hybrid` | `Parallel.For` over row blocks, one OpenBLAS thread per call |

`Blocked` exists because there is no BCL matrix multiply to compare against
(`TensorPrimitives.Dot` is the *vector* dot product; `Tensor.MatrixMultiply` has not
shipped, dotnet/runtime#95863, noted at `TensorsHelper.cs::TensorsHelper`). It is the shape a
register-blocked CPU GEMM would take, written in the harness so it measures a number
instead of proposing a change to `src/Nivara`.

Note the two in-tree legs take **different B layouts** - `MatMulTransposedB` means "B is
already transposed" and expects `[N x K]`, while `MatMul` takes `[K x N]` and transposes.
Both compute `A[M x K] · B[K x N]`.

#### The OpenBLAS legs (opt-in)

`docs/BLAS.md` (and the probe record in `tests/Nivara.SimdProbe/OPENBLAS.md`) documents the OpenBLAS opt-in path and measurements. There is no official OpenBLAS NuGet, so the DLL is supplied by path and
nothing is restored:

```bash
dotnet run -c Release --project tests/Nivara.PerformanceTests -- --cpu-gemm
```

No build flags are required. The probe checks `lib/libopenblas.dll` (relative to the
repository root, i.e. `../../lib/libopenblas.dll` next to the executable) at runtime; if it
is missing the BLAS legs are skipped and the run prints the full path it looked for,
including the download URL.

Each run prints `openblas_get_config()` and `openblas_get_corename()`, and initialisation
**refuses an ILP64 build** (it looks for `USE64BITINT`), because the binding declares `int`
dimensions and an ILP64 library would silently misread every one of them.

**Where to get the DLL.** Official OpenBLAS release
[`v0.3.34`](https://github.com/xianyi/OpenBLAS/releases/tag/v0.3.34), asset
`OpenBLAS-0.3.34-x64.zip` (39 MB). Extract `libopenblas.dll` to `lib/libopenblas.dll` at the
repository root (that directory is gitignored), then run:

```bash
dotnet run -c Release --project tests/Nivara.PerformanceTests -- --cpu-gemm
```

Nothing is committed to the repository and nothing is restored. This probe does not measure MKL
and does not claim to; MKL is 481 MB on disk and ships no official NuGet, so OpenBLAS is the
lean candidate and the one measured.

The probe consumes `Nivara.Extensions.Blas.OpenBlasInterop` — the same binding the shipped
`OpenBlasGemmProvider`/`OpenBlasGemvProvider` use — so the A/B legs cannot drift from what
ships.

**AVX2 control.** Set `OPENBLAS_CORETYPE=Haswell` to force the AVX2 kernel, and read
`corename: Haswell` in the header before consuming the numbers. Set it as a real process
environment variable - OpenBLAS ignores it when it is set through the CRT.

**`Blas hybrid` is the candidate, not `Blas Nt`.** Two thread pools on one machine
oversubscribe, and on this shape regime OpenBLAS's own pool is the one that misbehaves:
`Blas Nt`'s `min` and `median` columns disagree by up to 30x (`minilm fc1`: 0.76 ms min against
25.6 ms median) because waking the pool costs more than the GEMM, while `Blas hybrid` keeps its
`min` and `median` within 20%. `Blas Nt` stays in the table as the evidence for that, not as a
recommendation.

Projected Laya forward, GEMM only (28 encoder layers of qkv + attn out + Wi + Wo at S=512,
plus the 2-layer decision head and the act/scorer tail; attention, norms and dispatch
excluded, so it is a lower bound on wall-clock for every leg equally):

| leg | enc layer ms | x28 layers ms | head ms | total ms | GMAC/s |
|---|---|---|---|---|---|
| AutoDiff | 81.5 | 2282 | 132.3 | **2414** | 76 |
| BTranspose | 93.0 | 2603 | 188.4 | 2791 | 66 |
| Blocked | 86.1 | 2412 | 117.3 | 2529 | 73 |

That table is from the box recorded in #458 (2026-10). The machine this BLAS probe ran on is
slower and the absolute numbers below are not comparable to it; the ratios between legs are.

#### OpenBLAS probe — recorded 2026-11-10

Machine: i5-1135G7 (4C/8T, AVX-512 enabled), 31.7 GB RAM, .NET 11.0.100-rc.3, AC power,
Balanced power plan. OpenBLAS 0.3.34 `DYNAMIC_ARCH NO_AFFINITY MAX_THREADS=64`, LP64 (no
`USE64BITINT`), linked against `KERNEL32.dll` + `msvcrt.dll` only. Four runs, all with
`Gate PASS` on every row:

| leg | total ms, SkylakeX | GMAC/s | total ms, Haswell (AVX2) | GMAC/s |
|---|---|---|---|---|---|
| AutoDiff | 14286 | 13 | 14147 | 13 |
| BTranspose | 16889 | 11 | 16545 | 11 |
| Blocked | 14788 | 12 | 14364 | 13 |
| Blas 1t | 8988 | 21 | 11038 | 17 |
| Blas 1t-NT | 9368 | 20 | 11224 | 16 |
| Blas 8t | 2191 | 84 | 2612 | 71 |
| Blas hybrid | 2112 | 87 | 2358 | 78 |

Run-to-run spread for the projection: AutoDiff 11238-15018 ms, Blas 1t 4851-11038 ms,
Blas 8t 2178-4838 ms, Blas hybrid 1878-2261 ms. The hybrid's ratio to the managed kernel
is the stable quantity (6.0-6.8x); the absolute GMAC/s figures are not.

Three findings:

1. **Native BLAS closes the gap.** Hybrid is 6.0-6.8x over `AutoDiff` on the GEMM-only forward,
   which is the size of the #458 deficit (~5.6x against PyTorch CPU). Single-threaded native
   is 1.6-2.4x, so even the conservative configuration wins.
2. **Do not let OpenBLAS own the parallelism at M=128.** Its `min` and `median` disagree by
   up to 30x (`minilm fc1`: 0.76 ms min against 25.6 ms median), and in one of four runs
   `Blas 8t`'s projection collapsed to 4838 ms while its mins stayed fast. The pool, not the
   kernel, is the problem. The hybrid matched or beat it in 3 of 4 runs and never had a bad one.
3. **AVX-512 is worth about 10-15% here, not a cliff.** Haswell is 78 GMAC/s against SkylakeX's
   82-87 on the hybrid, and 17 against 20-21 single-threaded. The AVX2 fallback is usable.

`Blocked` still does not beat the in-tree kernel on this box either (14788 vs 14286 ms), so the
"MultiplyRowFloat's one-Dot-per-element is the bottleneck" hypothesis remains falsified.

Caveat: individual rows vary up to 6.5x run to run (`distilbert fc1` `AutoDiff` read 6.3 ms
and 41.3 ms on consecutive runs, most likely `ArrayPool` `clearArray` interacting with GC).
The in-tree legs' projected roll-up is stable to ~2% across three runs (2414 / 2462 /
2453 ms for `AutoDiff`), so read conclusions off the roll-up, not single rows. The
probe-local `Blocked` leg is looser (~9%: 2529 / 2646 / 2772 ms) because it carries its own
`Parallel.For` scheduling behaviour, which widens the interval on the thin `scorer` rows
where task overhead is a large share of the row. It was behind `AutoDiff` in all three
runs, so the conclusion does not depend on the spread.

**Steady-state vs per-call.** The two in-tree legs are exactly the two cases the probe plan
asked to distinguish. `AutoDiff` receives B as `[N x K]` ready-made, so it is the
steady-state case a real inference loop reaches after one transpose at load; `BTranspose`
pays the transpose on every call. Their 2414 vs 2791 ms gap (1.16x overall, 1.51x at
`laya head ff2`) is therefore the measured cost of not hoisting it, and hoisting it is what
the GPU path already does.

**#458 protocol change (2026-10).** `--cpu-gemm` now reports the median of 20 interleaved rounds
instead of best-of-5 per leg, and includes the `NoRentCopy` leg. Under that protocol the
`NoRentCopy` leg does not improve on `AutoDiff`, and `Blocked` sits within ~1% of `AutoDiff`
at both M=128 and M=512. `AutoDiff` vs `BTranspose` remains the real, layout-driven gap. The
6-10x "small-M GEMM inefficiency" recorded under best-of-5 is not reproduced under
interleaved measurement and is treated as run-to-run noise, most likely `ArrayPool`
`clearArray` interacting with GC. The pooled-copy cost (`RentCopy`) is real but sub-percent.
`RentCopy(a)` to be reported separately, on the grounds that they are copies rather than
GEMM work. The `bT` half of that is what the `AutoDiff`/`BTranspose` pair above measures, so
it is covered. The `RentCopy` half was not measured: it sits inside the parallel path that
both in-tree legs take, and separating it would have needed a fourth leg. It was dropped
once the blocked reference failed to beat the in-tree kernel, since the question it was
meant to inform - "is there a CPU GEMM fix worth making" - had been answered no.

### `--mask` — `ApplyMask` vs the `TensorPrimitives.Add` it replaced (#480)

```bash
dotnet run -c Release --project tests/Nivara.PerformanceTests -- --mask
```

#448 replaced a vectorized `TensorPrimitives.Add` over the `[qLen, kvLen]` score
buffer with `AttentionKernels<T>.ApplyMask`'s compare-and-select loop, because BCL
has no select/blend primitive. The justification left on record was an inference
from a MAC count, never a stopwatch reading, so this mode supplies the reading.
It is a **probe, not a gate**: it exits 0 on a healthy run and asserts only the
parity contract. It is deliberately not a scenario row, because the scenario table
measures rows sequentially and cannot produce a ratio within one run — a ratio
there means a recorded baseline JSON, which is cross-day and cross-machine drift.

**Design** (from `tests/Nivara.SimdProbe/TransposeKernelProbe.cs`; the superseded
transpose gate #482 failed 3 of 5 runs on a clean tree on a 0.2% margin because it
took best-of-N per route, measured the routes sequentially with one always first,
and warmed neither up):

| aspect | choice | why |
|---|---|---|
| statistics | interleaved A/B, 30 rounds/cell, first-measured route alternates every round | cancels first-measured systematic drift |
| warmup | 5 untimed passes **per route per `T`** | `ApplyMask<T>` is generic-specialized; tiered JIT settles per instantiation |
| estimate | median ratio + win count + range | a distribution, not a point estimate |
| noise band | ±3% | reused from `TransposeKernelProbe.Classify`, so two probes do not invent two thresholds |
| build | `IsDebugBuild()` guard | Debug numbers are void, not a result |

**Grid**: shapes `[512,512]` / `[2048,2048]` / `[1,512]` × `float` / `double` /
`Half` / `BFloat16` (ADR-001's `IFloatingPointIeee754` domain) × mask regimes
`None` / `Causal` (~50% `-inf`, the unpredictable-branch case) / `All` (`-inf`)
× `rowFlags` empty vs populated (inference vs training). 72 cells.

**Parity contract.** The two routes *cannot* be required to agree everywhere:
assigning `-inf` rather than summing into it **is** the #448 fix, because
`NaN + (-inf) = NaN` lets a diverged score escape suppression. So parity is
asserted exactly (by raw bytes, no tolerance) only where the routes are required
to agree — all-finite scores with a mask in `{0, -inf}` — and the two intentional
divergences (a `NaN` score; a `+inf` score under a `-inf` cell) are documented
rather than papered over. A shortfall is reported as a coverage failure on its own
exit path, never folded into a numeric verdict.

**Recorded baseline** (Release, .NET 11.0.0, x64, AVX2 — `Vector512` *not*
accelerated; parity 72 of 72 bit-identical; exit 0):

Aggregate over measurable cells: **median ratio 1.130**, classified as MASK SLOWER
in 29–32, add faster in 15, within noise in 4 (of 48, second run). Coverage:
**48 of 72 measurable**, 24 excluded as below the clock's resolution.

The aggregate is close to meaningless on its own — it mixes types that disagree in
*direction*. Scoped per type:

| type | shape | flags | `None` | `Causal` | `All` |
|---|---|---|---|---|---|
| `float` | wide prefill | empty | 1.96× | 1.78× | 1.91× |
| `float` | wide prefill | tracked | 3.27× | 2.97× | 2.95× |
| `float` | S=512 | empty | **0.75×** | 1.17× | 1.31× |
| `float` | S=512 | tracked | 2.11× | 2.18× | 1.60× |
| `double` | wide prefill | empty | 1.70× | 2.46× | **0.86×** |
| `double` | wide prefill | tracked | 1.92× | 1.61× | 1.26× |
| `Half` | wide prefill | empty | **0.74×** | **0.56×** | **0.36×** |
| `Half` | wide prefill | tracked | 1.13× | 1.03× | 1.10× |
| `BFloat16` | wide prefill | empty | 1.12× | **0.81×** | **0.48×** |
| `BFloat16` | wide prefill | tracked | 1.36× | 1.06× | **0.65×** |

Three findings, and the third is the one that constrains any fix:

1. **On `float32` at prefill widths the scalar loop is genuinely slower.** All six
   wide-prefill `float` cells are outside the ±3% band with **0 of 30 rounds won**
   — the strongest evidence in the grid, because the win count is independent of
   the ratio. `float` is the shipping path and the only type Laya uses.
2. **It is not uniform, and "add a fast path" is not the whole story.** `float` at
   S=512 with an all-zero mask and no flag tracking *wins* (0.75×, 28 of 30 rounds).
3. **For `Half`, `ApplyMask` is usually FASTER than the BCL add** (0.36–0.74× on
   wide prefill, 30 of 30 rounds in 5 of 6 `Half` cells). GB/s explains it: the
   BCL `Add<Half>` path runs at ~1.6 GB/s while `ApplyMask` reaches 4.5 GB/s —
   neither is vectorized (no `Vector128<Half>`), and the hand-written loop simply
   avoids the BCL's conversion overhead. **So restoring `TensorPrimitives.Add`
   for `Half` would be a regression, not a fix.** This is the concrete form of the
   "no hand-rolled SIMD" convention problem: a `Vector256.ConditionalSelect` fast
   path cannot even be spelled for `Half`/`BFloat16` (`ConditionalSelect<T>`
   throws `NotSupportedException` for them), so the current loop is the *only*
   path for those types and it is currently winning.

**Laya leg profile** (B=1, S=512, d=1024, H=16, headDim=64, 28 layers; legs mirror
`ReverseGradOperations.MultiHeadAttention`). The `QK^T` and `PV` rows below, the
~1.8× gap between them, and the attention total derived from them are **retracted**.
Those calls passed the packed multi-head buffers (`heads * rows * headDim`) into
`MatMulTransposedB` / `MatMul` while declaring one head's dimensions, then the
accounting multiplied that one call by 16. `MultiplyCore` rents, copies and
`clearArray`-returns by `span.Length` (`ArrayPool.Rent` returns at least the
requested length; `Return(clearArray: true)` clears that array), so each published
"head" moved 16× the bytes production moves. No replacement matmul number is
published here; the corrected probe has not been recorded yet (#492).

`ApplyMask`, the `add` counterfactual, `softmax rows`, `scale multiply` and
`ScatterHead` timed `scores` / `outHead`, which are one head's buffer. Their
absolute milliseconds stand. Their share of attention does not, because the total
they were divided by included the bloated matmul. The table is kept so the
retraction has something to point at:

| leg | ms/call A | ms/call B | ms/call C | spread |
|---|---|---|---|---|
| PackHeads (×3) | 1.908 | — | — | — |
| QK^T matmul | 7.743 | 8.292 | — | 7% |
| scale multiply | 0.282 | — | — | — |
| **ApplyMask** | **0.388** | **0.429** | **0.316** | **36%** |
| *add (counterfactual)* | *0.138* | *0.132* | *0.101* | *37%* |
| softmax rows | 17.053 | 7.355 | 6.791 | **2.5× (A is the outlier)** |
| PV matmul | 4.310 | 4.586 | 4.394 | 6% |
| ScatterHead | 0.064 | — | 0.060 | — |
| **attention total (ms/layer)** | **479.4** | **338.1** | **323.7** | **48%** |

The mask's absolute cost is **96–133 ms per 28-layer forward** across the three runs.
That figure is heads times `(maskMs - addMs)` times 28 on the correctly-sized
`scores` buffer, so the span bug does not move it. The *share* (1.3–2.0% of
attention) is retracted with the total it was divided by.

**Two earlier defects in this profile, both corrected here, and both of which had
produced false claims.** The original design timed each leg 30× *in isolation*, and
that is wrong in two separate ways:

1. It never re-ran the chain, so each leg saw the buffer state its predecessor left
   after 30 applications. `SoftmaxRows` is **not idempotent** — iterating it
   converges toward uniform — so softmax was timed on already-softmaxed rows rather
   than on masked scores. Its real cost was understated by **2.3×**.
2. The `add` counterfactual was taken *after* the chain finished, so it was measured
   on softmax output while the mask had been measured on post-scale output. The
   headline delta was therefore comparing two routes on **two different inputs**.

The replacement runs the whole chain in dependency order once per round, timing each
leg in place, so `QK^T` rewrites `scores` from scratch every round and every leg sees
the data it sees in production. The `add` counterfactual now sits immediately beside
`ApplyMask` on the same buffer; both are idempotent and agree bit-for-bit here
(finite scores, mask in `{0,-inf}`: `x + 0 == x`, `-inf + -inf == -inf`), so the
delta is a real A/B on identical input rather than two independent measurements.

**Consequence: the previously published 62% `QK^T` share and its 11× layout gap
were mostly measurement artifact, and are retracted.** The chain design removed the
cause (a converged softmax, a hot cache). The ~1.8× gap the chain design then
published is retracted too, by the span bug above — it was the same two calls. A
materiality argument built on either gap does not survive; neither may be cited
from this file.

**The 9.1–13.4 s reconciliation conflict does not reproduce, and the sentence that
reported it was not reading its own numbers.** A same-day run of the *unfixed*
probe (AC, Release, this machine, 2026-10-15) read 114 ms/layer = 3203 ms of
attention, against a same-day `laya benchmark` of 4001–4312 ms. The probe still
printed "attention alone is larger than the recorded whole forward", which 3203 is
not — that sentence was a string literal. It now prints the comparison its numbers
actually have. 3203 ms is not a baseline: it is the unfixed probe, and it is one
run. `SoftmaxSingle` on a causal mask (no fully-masked row, so every row pays
`Exp`) read 6.8–17 ms/head across the three chain-design runs, 26–65 ns/element.
That absolute range stands; its 33–57% share does not, because the total is
retracted. **No percentage-of-forward is published.** The profile's mask is causal,
not the padding mask `laya benchmark` builds, so it is not that forward's attention
either.

**Two caveats carried in the output.** (a) The `[1,512]` row measures the mask
API *at decode shape*; `DecodeAttention` and `BatchedAttention` use a `Keep`
predicate and never call `ApplyMask`, so it is not the decode path's cost. (b) All
24 `[1,512]` cells are below timer resolution (~10 Stopwatch ticks) and print `n/a`;
before that guard they reported 5–10× "regressions" that were pure clock
quantization — the tell being a `61.44 GB/s` reading that is just a rounded tick
count over 6 KB of L1-resident data. Publishing that as "6× slower at decode" is
the kind of false claim this mode exists to prevent.

**Ratio stability is limited — read this before quoting any single cell.** Two
consecutive runs:

| quantity | run A | run B | run C | verdict |
|---|---|---|---|---|
| parity | 72 of 72 | 72 of 72 | 72 of 72 | **exact, stable** |
| measurable cells | 48 of 72 | 48 of 72 | 48 of 72 | **exact, stable** |
| absolute delta (ms / 28-layer forward) | 112.3 | 133.0 | 96.3 | **39% spread** |
| `float` wide prefill, 6 cells | 0 of 30 rounds won | 0–1 of 30 | 0 of 30 | **stable** |
| aggregate median ratio | 1.130 | 1.168 | — | ±3% wobble |
| `float` `[512,512]` causal/empty | 1.17× (SLOWER) | 1.05× (SLOWER) | — | **straddles the band** |
| `ApplyMask` leg (ms/call) | 0.388 | 0.429 | 0.316 | 36% |
| `add` counterfactual (ms/call) | 0.138 | 0.132 | 0.101 | 37% |
| `softmax rows` leg (ms/call) | 17.05 | 7.36 | 6.79 | **2.5×, A the outlier**; absolute time stands |
| attention total (ms/layer) | 479.4 | 338.1 | 323.7 | **retracted** (16× matmul span) |

Five consequences:

1. **The `float` `[512,512]` causal/empty cell straddles the ±3% band between
   runs** (1.05–1.17×). It is *not* a reliable "slower" verdict, and the table
   above records it as a ratio, not a conclusion.
2. **The earlier "delta stable to 0.02 ms" is retracted.** That stability came
   from the isolated-leg design, where both routes timed the same static buffer
   every round. Under the corrected chain the delta spans 96–133 ms across three
   runs, and both the mask leg (0.316–0.429) and the counterfactual (0.101–0.138)
   move with it in the same direction. The earlier figure was stable *because* it
   was measuring something other than the production data path, not because the
   quantity is stable.
3. **The attention total is retracted, so its 48% spread is not a finding.** It
   included the bloated matmul. What remains unexplained is `softmax rows` itself:
   17.05 ms in run A against 7.36/6.79 in B and C, on a correctly-sized buffer.
   Three runs cannot separate "run A was contaminated" from "the leg has a real
   low-probability slow state". The mask's *absolute* 96–133 ms/forward band is the
   citable quantity. Its share of attention is not.
4. The instability is **not** inherited from the kernel A/B grid: parity (72/72),
   measurable-cell count (48/72) and the win counts are identical in all three
   runs. Only the wall-clock legs move.
5. Within one run, the same nominal configuration also read differently by
   measurement path: `float` `[512,512]` causal/empty was 1.17× in the A/B and
   2.96× in the leg profile.

**What survives:** the `float` wide-prefill regression (all six cells outside the
band, essentially 0 of 30 rounds won, across all three runs), the exact parity and
coverage counts, and the mask's absolute cost as the 96–133 ms/forward band.
**What does not:** any single-cell magnitude near the band, any share of the
attention total, the prior "stable to 0.02 ms" delta, the retracted 62%/11×
`QK^T` figures, and the ~1.8× gap and 9.1–13.4 s total that replaced them — those
were the oversized-span calls.

### `--laya-forward` — same-run reconciliation (#492)

```bash
dotnet run -c Release --project tests/Nivara.PerformanceTests -- --laya-forward
```

A probe, not a gate. Exit 0 when every planned cell ran, 1 on a structural void
(a matmul span that was not one head, a non-finite hidden state or score), 2 on a
Debug build. It does not divide by the recorded 4.1 s or the recorded 2414 ms
GEMM projection: those were not measured in the process that prints the residual.

Three blocks, one process:

1. **Forward.** Resolves `samples/data/laya/model.safetensors` from the working
   directory, walking up. Times `ModernBertEncoder.Forward` at seq 512 for valid
   lengths 40, 119, 48, 39 and 512 (1 warmup + 3 timed, median, min, max — the
   benchmark's protocol). Times the decision head on its own at valid 40, and
   times encoder-plus-head in one stopwatch at valid 40, which is the benchmark's
   unit of work for one question. Ids are random in range with the pad id past
   `validLength`: same shape as the benchmark, not its prompt. If the checkpoint
   is absent the forward is Kaiming-initialized and printed `SYNTHETIC` on every
   line. A synthetic number is not a denominator against the recorded 4.1 s.
2. **Attention legs**, on per-head slices. Causal (the mask `--mask` uses, which
   is not a production mask), full attention at valid 512 / 40 / 119, and sliding
   at the config's band for valid 40 and 512. Prints the fully-masked row count.
   `SoftmaxSingle` skips `Exp` only when the row max is `-inf` — every key
   suppressed — so a mostly-masked row still pays `Exp`. The roll-up is
   `fullLayers * full + slidingLayers * sliding`, with the layer counts read off
   the config. The residual is forward minus that roll-up. It is not called GEMM,
   and it is not a percentage of either recorded figure.
3. **Layout matrix.** QK^T (512×64×512) and PV (512×512×64), each with B already
   transposed and with the per-call transpose, interleaved, same logical B, spans
   exactly the declared shape. A ratio that survives the transposed-B flag being
   held constant is a shape gap. A ratio that appears only when the flag flips is
   the per-call transpose. One run is not the settlement; the mode says so.

An optional diagnostics pass groups one forward by `OperationType`. The tracker
takes a lock per op, so those shares are of the instrumented total, not of the
forward timed above.

**Recorded** (three Release runs, AC, real checkpoint, 2026-10-15, this machine;
exit 0 and coverage 7/7, 6/6, 4/4 in every run). Ids are random, not the fixture
prompt, so this is the same shape as `laya benchmark` and not its number. The
forward moves across runs and the attention roll-up does not, so the forward is a
band and the attention figure is the stable one. A same-day `laya benchmark` on
this machine read 4001–4312 ms and sits inside the encoder band; it was not a
different machine.

| | run 1 | run 2 | run 3 | band |
|---|---|---|---|---|
| encoder, valid 40 | 3935 | 4843 | 4671 | 3935–4843 ms |
| encoder, valid 512 | 4151 | 4689 | 4712 | 4151–4712 ms |
| head, valid 40 | 356 | 313 | 361 | 313–361 ms |
| pair, valid 40 | 4811 | 4536 | 5094 | 4536–5094 ms |
| attention roll-up, valid 40 | 769 | 752 | 745 | **745–769 ms** |
| attention roll-up, valid 512 | 868 | 781 | 827 | **781–868 ms** |

Attention is under the same-run encoder in every run: 15–20% at valid 40
(769/3935, 752/4843, 745/4671), 17–21% at valid 512. The retracted 9.1–13.4 s
figure does not reproduce. The residual (forward minus attention, 3.2–4.1 s) is
not called GEMM — this probe did not time GEMM. The roll-up is a kernel roll-up
under the production masks, not a trace of the forward's own attention. The
diagnostics trace of that attention was 836–970 ms, the same order, and the two
are not averaged.

| leg | run 1 | run 2 | run 3 | band |
|---|---|---|---|---|
| causal/512 (not a production mask) | 32.05 | 27.47 | 31.64 | 27.5–32.1 ms/layer |
| full/512 | 31.97 | 30.58 | 30.10 | 30.1–32.0 |
| full/40 | 32.44 | 31.87 | 30.54 | 30.5–32.4 |
| full/119 | 29.16 | 31.55 | 31.65 | 29.2–31.7 |
| sliding/40, 408 of 512 rows fully masked | 24.72 | 24.07 | 24.42 | 24.1–24.7 |
| sliding/512, 0 fully masked | 30.46 | 26.41 | 29.25 | 26.4–30.5 |

Only the sliding layer at valid 40 has fully-masked rows (408 of 512, every run).
`SoftmaxSingle` early-outs there and that leg is 24.1–24.7 ms. A full-attention
padding row is not fully masked (0 of 512), so valid length does not skip `Exp`
on those 10 layers.

**Layout, settled as a negative.** With the transposed-B flag held constant,
QK^T/PV is 1.157, 0.884, 1.149 — it changes sign, so it is not 11× and not a
stable 1.8×. The flag itself at QK^T is 1.013–1.060 (one run inside the ±3%
band, two just outside). At PV the per-call transpose costs 1.11–1.40×, the same
direction `--cpu-gemm` measured at GEMM shapes: `MatMul` pays the transpose and
`MatMulTransposedB` is the faster, steady-state leg. The issue's candidate, that
the transposed-B path is disproportionately slow, is not what these runs show.

The diagnostics pass is a check, not a denominator. `AutoDiffMultiHeadAttention`
read 836 / 887 / 970 ms (25–30% of the instrumented total) and
`AutoDiffMatMulTransposedB` 2.3–2.7 s (70–75%). The instrumented total
(3.1–3.6 s) is less than the forward, because norms and activations are absent.
The tracker's attention and the roll-up are the same order; they are not averaged.

### No-regression gate (P4)

The harness doubles as an executable perf gate (`ADR-002` P4). Two modes:

- `--json <path>` — emit each scenario's `ops/s`, `ns/op`, `B/op`, `gen0/op`
  as JSON (median across `n` separate child-process runs via `--runs n`,
  default 1).
- `--compare <baseline.json>` - run, compare against a saved `--json` baseline,
  and exit non-zero when any scenario hard-regresses (B/op, gen0, or catastrophic ops/s floor). ops/s-only misses below the target floor warn but do not fail when allocation gates pass.

`--runs n` spawns `n` independent child processes (each a single cold pass via
`--runs 1`) and takes the per-scenario median of their JSON reports. This is
deliberate: an in-process repeat loop is skewed by JIT tiering (later passes
run warmed code — TransformerBlock read 1,256 ops/s in-process vs ~130 honest
across processes), so all `--runs > 1` baselines recorded before commit
`e3ac8b7` must be re-verified with the fixed harness.

| Flag | Default | Meaning |
|---|---|---|
| `--json <path>` | — | write results JSON to `<path>` |
| `--compare <baseline.json>` | - | gate against `<baseline.json>`; exit 1 on hard regression, 2 on unreadable baseline |
| `--runs <n>` | 1 | spawn `n` independent single-pass child processes and take the per-scenario median |
| `--only <substring>` | all | measure only scenarios whose name contains `<substring>` (case-insensitive) - quick targeted gates, e.g. `--only Qwen` |
| `--tolerance <pct>` | 90 | ops/s target floor as a percent of baseline for stable rows only (bandwidth-bound rows use a fixed 25% catastrophic floor, see below) |

Gate criteria (tolerance constants in `GateEvaluator.cs`):
- **B/op (hard, all rows):** `B/op` <= baseline x 1.01 (allocation slack absorbs run-to-run jitter).
- **gen0/op (hard, all rows):** `gen0/op` <= baseline + 0.05 (GC scheduling is not allocation-proportional).
- **Stable-row ops/s (soft target, hard catastrophic floor):** target floor is `--tolerance`% of baseline (default 90%). An ops/s-only miss below the target but at/above the catastrophic floor (`50%` of baseline) prints `WARN` and does **not** fail `--compare` when B/op and gen0 pass (issue #354). An ops/s drop below the catastrophic floor is a hard failure.
- **Bandwidth-bound rows** (name starts with `"Qwen "` - single-row GEMV /
  memory-streaming kernels at the ~30 GB/s DRAM ceiling): `ops/s` uses a single
  catastrophic floor of 25% of baseline (fixed, issue #420), with no separate
  warn band. These rows read ~2.5-3x *slower* under machine load while B/op
  stays byte-stable, which swamped the hard 90% floor and failed every Qwen row
  spuriously for real perf changes ~10% in size.

Bandwidth-bound classification is by name prefix (`"Qwen "`), matching the 16
committed Qwen gate rows exactly. It is the stable key between baseline and
compare. `B/op` and `gen0/op` stay strict for every row, so the gate still catches allocation regressions.

**Gating vs planning interpretation:** for ops/s, a `--compare` PASS/WARN means "no catastrophic throughput regression" (above the catastrophic floor), not "no meaningful perf change". Stable-row ops/s misses below target but above 50% are reported as WARN (non-blocking) when allocation gates pass; bandwidth-bound rows warn only by failing the 25% floor. For release planning, inspect delta-ops% with machine/runtime comparability warnings, and treat `B/op`/`gen0/op` as the hard allocation/GC signals for all rows.

Per-phase workflow (on an idle machine — see the load caveat below):
1. **Baseline** before the phase: `--json baseline.json --runs 3`
2. **Measure** after the phase: `--compare baseline.json --runs 3`
3. `--compare` exits 0 on pass; on FAIL, bisect to the offending change before
   proceeding (ADR-002 no-regression gate).

**Targeted gates:** when a phase touches only one surface (Qwen inference rows,
the AutoDiff kernels, etc.), scope both runs with `--only <substring>` — e.g.
`--only Qwen` measures just the Qwen rows (~1–2 min vs the full cold harness),
and `--compare` ignores every other scenario. Baseline and compare must use the
same filter on the same machine (the committed `qwen-*.json` pairs in this
folder are qwen-only gates).

## Methodology

- **No forced GC** in measurements; steady-state warmup (5 iterations) before
  timing so JIT/type-init effects settle before the baseline is taken.
- **Allocation accounting** starts after warmup, so setup allocations (module
  and column construction) are excluded.
- Compare **on the same machine/config**; use `--runs 3` (three independent
  child processes, per-scenario median) rather than re-running in-process —
  in-process repeats are JIT-tiering-skewed (see the `--runs` note above) and
  run-to-run variance is ~±10% for these scenarios under load.

### Machine-parsable output (for agents) and deterministic runs

The harness writes JSON with `--json <path>`. The schema is defined by `HarnessReport`/`ScenarioResult` in `Program.cs` and serialized with `JsonSerializerDefaults.Web` (camelCase).

| Field | Type | Notes |
|---|---|---|
| `schemaVersion` | int | Current = `1`. Legacy reports missing this field are treated as schema v0. |
| `runtime` | string | .NET runtime version (`Environment.Version`). |
| `machine` | string | Human-readable machine identity string (kept for backward compatibility). |
| `machineInfo` | object | Structured comparability hints: `cpu`, `logicalProcessors`, `architecture`, `os`. May be missing/empty in legacy reports. |
| `timestamp` | string | UTC timestamp. |
| `runs` | int | Child-process runs used for medians. |
| `results[]` | array | Per-scenario medians. |

Each `results[]` row:

| Field | Type | Notes |
|---|---|---|
| `id` | string | Stable scenario identifier. Default is a deterministic slug of `name`; pass explicit `id` to `Run(...)` if display `name` changes but identity must remain stable. Legacy rows without `id` fall back to `name` for comparison. |
| `name` | string | Human display name. |
| `opsPerSec` | number | Median ops/s. |
| `nsPerOp` | number | Median ns/op. |
| `bytesPerOp` | number | Median allocated bytes/op. |
| `gen0PerOp` | number | Median gen0/op. |

**Compatibility/migration:** adding fields is additive for JSON consumers that ignore unknown properties (e.g. `release/regen_perf_table.py` still reads `name/opsPerSec/bytesPerOp/gen0PerOp`). Compare/diff tooling must accept legacy schema v0 files without `schemaVersion`, `id`, or `machineInfo` and fall back to `name` matching. Do not remove or rename existing fields without a migration note.

Deterministic/low-noise guidance:
- Always run in **Release** (`-c Release`). Do not compare Debug vs Release.
- Run on an **idle machine**; prefer `--runs 3` (medians across 3 child processes). More runs reduce noise but cost time.
- Keep machine identity comparable across releases when you compute deltas (same CPU/class/OS/runtime). If machine/runtime differs, report that and do **not** claim a numeric regression/improvement from ops/s alone.
- Use `--compare <prev-nivara-perf.json>` for gating (ops/s floors + strict `B/op`/`gen0` rules in `GateEvaluator.cs`); use `release/perf_diff.py` or equivalent JSON diff for planning.

Agent workflow (compare release A → B):
1. Load `release/vA/nivara-perf.json` and `release/vB/nivara-perf.json` (or `release/vCurrent/nivara-perf.json`). Match rows by `id` when present, else fall back to `name`.
2. Prefer the documented helper:
   ```powershell
   python release/perf_diff.py --baseline release/vA/nivara-perf.json --current release/vB/nivara-perf.json
   ```
   Use `--format json` for machine-readable output or `--output <file>` to save the summary.
3. For each matched row compute: `Δops% = (OpsPerSec_B - OpsPerSec_A)/OpsPerSec_A*100`, and note `BytesPerOp`, `Gen0PerOp` changes (B/op regressions if >1%; flag any `Gen0PerOp` increase beyond noise, gate tolerance +0.05).
4. Summarize: top regressions by Δops%, top improvements, and any `B/op` or `gen0/op` spikes (allocation/GC risk). Report new/missing rows explicitly.
5. Action items to propose: investigate scenarios with large Δops% drop first (bisect recent changes touching that area), check for unintended allocations if `BytesPerOp`/`gen0` rose, and re-run on idle hardware if results look load-noisy. Record machine/runtime in the release notes/PR when comparing.

### Baseline policy (release-by-release rolling history)

- The **Results** table is a release-by-release rolling track on one machine:
  the **Prev** column holds the most recent prior release's reading, the
  **Current** column holds this release's fresh measurement, and **Δ%** is
  the this-vs-last delta: `((Current − Prev) / Prev) × 100`.
- When measuring a new release: shift the existing Current to Prev, place the
  new numbers in Current, and recompute Δ%. The previous Prev is discarded —
  it is superseded by the new Prev. History before that lives in git.
- New scenarios with no prior reading: leave Prev and Δ% blank (e.g.
  `Row.Where nullable-element GetValue 100k`).
- If the Previous reading was on a **different machine**, note the machine
  difference in the Prev column — the delta is not meaningful across machines.
- **B/op** and **gen0/op** are stability indicators (not throughput metrics)
  and are copied alongside, unchanged, as the allocation-driven regression
  signal.

## Results

*Recorded 2026-12-20 - Intel Core Ultra 7 255H, 16 logical processors, .NET 11.0.0 (Release). Medians of 3 child processes (`--runs 3`). Source: `release/v1.5.8/nivara-perf.json`.*

v1.5.9 did not rerun the core harness. This table is the v1.5.8 reading; the JSON copy is `release/v1.5.9/nivara-perf.json`. No v1.5.9 delta was computed.
| Scenario | Prev | Current | Δ% | B/op | gen0/op |
|---|---|---|---|---|---|
| ColumnAdd 1M x float | 1,500 | 1,453 | -3.1% | 4,000,200 | 0.24 |
| ColumnSigmoid 1M x float | 1,076 | 1,022 | -5.0% | 0 | 0.00 |
| Span chain 1M x 3 ops (raw) | 1,021 | 937 | -8.2% | 0 | 0.00 |
| Column chain 1M x 3 ops (wrapper) | 343 | 312 | -9.0% | 12,000,440 | 0.34 |
| Fused chain 1M x (Salary\*1.1)+1000-Tax | 260 | 280 | +7.6% | 16,005,616 | 0.34 |
| Fused chain chunked 1M x 64k rows | 250 | 232 | -7.2% | 16,005,616 | 0.34 |
| Fused single-op TP 1M x (Salary\*1.1) | 743 | 669 | -10.0% | 8,003,106 | 0.24 |
| Column mul-scalar 1M (wrapper) | 672 | 639 | -4.9% | 8,000,280 | 0.22 |
| Linear forward [32x256] -> [32x256] | 495 | 411 | -17.0% | 68,021 | 0.00 |
| Linear forward+backward [32x256] | 135 | 128 | -5.4% | 929,132 | 0.10 |
| TransformerBlock forward [32x64, 4 heads] | 265 | 250 | -5.7% | 184,825 | 0.00 |
| Attn per-seq forward [B16 L128 D64 H4] | 91 | 81 | -10.6% | 2,128,003 | 0.17 |
| Attn batched forward [B16 L128 D64 H4] | 411 | 408 | -0.8% | 528,794 | 0.00 |
| Attn per-seq fwd+bwd [B16 L128 D64 H4] | 29 | 25 | -14.0% | 8,988,398 | 0.58 |
| Attn batched fwd+bwd [B16 L128 D64 H4] | 126 | 125 | -1.1% | 8,925,337 | 0.25 |
| RowScore per-row copy+dot [10k x 128] | 165 | 145 | -11.8% | 2 | 0.00 |
| Frame RowDot [10k x 128] | 482 | 390 | -19.0% | 51,714 | 0.05 |
| Frame Slice [10k x 128] | 21,882 | 20,928 | -4.4% | 98,368 | 0.01 |
| RowDot kernel raw [10k x 128] | 1,304 | 1,219 | -6.5% | 1 | 0.00 |
| RowCosineSimilarity kernel raw [10k x 128] | 453 | 428 | -5.6% | 1 | 0.00 |
| RollingSum null-free 1M x int (w10) | 645 | 565 | -12.4% | 5,000,145 | 0.04 |
| RollingSum nulls 1M x int (w10) | 100 | 91 | -8.9% | 22,000,241 | 0.22 |
| RankKernel RowNumber 100k x int | 35 | 30 | -15.4% | 1,700,644 | 0.04 |
| GroupBy 1M rows x 1000 keys (typed) | 34 | 29 | -13.7% | 8,906,938 | 0.70 |
| GroupBy 1M rows x 100 string keys (typed) | 25 | 24 | -4.9% | 69,188,496 | 5.50 |
| PartitionedWindow RollingSum 1M x 100 parts | 18 | 17 | -6.5% | 92,217,804 | 6.70 |
| Row.Where nullable-element GetValue 100k | 98 | 99 | +0.7% | 9,336,034 | 0.55 |
| Streaming cancel mid-stream 200k x 10k chunk | 5,365 | 2,899 | -46.0% | 5,722 | 0.00 |
| AutoDiff Pow(2.5) fwd+bwd 1M x float | 98 | 88 | -10.3% | 8,001,866 | 0.00 |
| AutoDiff Pow(2.5) scalar baseline 1M x float | 39 | 36 | -6.4% | 2 | 0.00 |
| AutoDiff RMSNorm fwd+bwd 1M x float | 627 | 514 | -18.0% | 8,002,186 | 0.10 |
| AutoDiff RMSNorm scalar baseline 1M x float | 784 | 761 | -3.0% | 2 | 0.00 |
| Qwen LM head matmul [1x896 @ 151936x896] | 37 | 40 | +7.8% | 5 | 0.00 |
| Qwen FFN gate/up/down x3 | 549 | 504 | -8.2% | 1 | 0.00 |
| Qwen attn Q/K/V/O proj | 6,385 | 5,962 | -6.6% | 1 | 0.00 |
| Qwen Linear fwd [1x896 -> 2688] | 4,476 | 4,585 | +2.4% | 22,377 | 0.00 |
| Qwen LM head fwd [1x896 -> 151936] | 45 | 45 | +0.7% | 608,165 | 0.00 |
| Qwen decode-attn fwd [1x896 @ kvLen=64] | 4,849 | 5,016 | +3.5% | 25,161 | 0.03 |
| Qwen decode-attn fwd [1x896 @ kvLen=128] | 3,559 | 4,776 | +34.2% | 25,161 | 0.00 |
| Qwen decode-attn fwd [1x896 @ kvLen=256] | 4,734 | 4,500 | -4.9% | 25,162 | 0.00 |
| Qwen prefill seed [8 tok] | 2 | 2 | -7.9% | 860,503 | 0.00 |
| Qwen prefill seed [16 tok] | 1 | 1 | +25.5% | 860,503 | 0.00 |
| Qwen prefill seed [64 tok] | 0.8 | 0.8 | -0.6% | 958,849 | 0.00 |
| Qwen prefill seed [256 tok] | 0.5 | 0.5 | -7.3% | 2,454,288 | 0.17 |
| Qwen full fwd [64 tok] | 0.4 | 0.4 | -1.3% | 233,931,541 | 0.33 |
| Qwen full fwd [256 tok] | 0.3 | 0.3 | -15.5% | 1,312,553,499 | 0.50 |
| AutoDiff RMSNormModule fwd+bwd 1M x float | 118 | 132 | +11.9% | 29,428,266 | 0.40 |
| Qwen decode block [1x896 @ kvLen=64] | 460 | 435 | -5.5% | 1 | 0.00 |
| Qwen decode fwd [1 step] | 12 | 12 | +0.1% | 608,023 | 0.00 |
| Streaming cancel mid-stream 200k rows x 10k chunk | 6,727 | 6,289 | -6.5% | 5,731 | 0.00 |
### Notes

- **Qwen decode rows added 2026-09-07 with P0-2 (single-row GEMV fast path).** Prev holds
  the pre-fix readings from `qwen-fast-baseline.json` (same machine, same-day medians);
  Current holds the post-fix medians after `TensorsHelper.MultiplyCore` stopped renting/
  copying/clearing the workspace for `bTransposed && aRows == 1`. LM-head matmul +620%
  (B/op 53 → 5, gen0 0.00 both) and LM-head forward +740%; FFN, attn projections, and the
  `Linear` forward all gain the same fast path. The table's other rows are untouched by
  this change; a full-table refresh was deferred because today's machine was not idle
  (non-Qwen rows read ~40% below the 2026-08-30 baseline under load).
- **Qwen decode-attention rows added 2026-09-08 with P0 (fused GQA single-query
  decode-attention).** Prev holds the pre-fix medians from `qwen-gqa-baseline.json`; Current
  holds the post-fix medians after `LlamaCausalAttention.ForwardCached` gained a zero-copy
  fused decode kernel (`AttentionKernels.DecodeAttention` — no BlockCopy of the cached KV
  prefix, no `GqaRepeatKV` expansion, no `PackHeads` re-layout, no mask alloc; inference-only
  behind `GradientUtils`. B/op collapses to a **flat ~26 KB regardless of kvLen** (the residual
  op-boxing allocs tracked by the P1 fused-decoder-block item) — 21×/41×/81× reduction at
  kvLen 64/128/256 respectively, and the context-proportional growth slope is gone. gen0 stays
  0.00 on all three rows.
- **Qwen prefill rows added 2026-09-09 with the Qwen-fast P0 (batched prompt prefill).**
  Prev holds the loop-based `SeedCache` readings from `qwen-prefill-baseline.json` (one
  `ForwardCached` per prompt token); Current holds the post-fix medians after
  `LlamaForCausalLM<T>.ForwardPrefill` seeds the whole prompt in one `[L, hidden]` forward
  (K/V captured at the pre-repeat rows, last-row logits via the single-row LM head). The
  seed rows drop from L full-model walks (761 ms/8 tok, 1,739 ms/16 tok) to a single walk
  plus attention (424 ms/8 tok, 469 ms/16 tok) — +79.5%/+270.6% ops/s with B/op and
  gen0/op down. The 64/256-token seed rows are NEW (the baseline carried loop rows only to
  L=16 because loop L=64+ ≈ 25+ s/op); their before/after is carried by the E2E split
  timing (prefill 5,566 → 747 ms, docs/QWEN.md → *Making Qwen fast*). The `full fwd` siblings are
  unchanged-code `model.Forward` rows and are flat (B/op byte-identical; the [64] row's
  gen0 0.33 → 0.50 is GC-scheduling noise — ops/s and B/op are flat).
- **This table is the current-machine rolling history.** The Prev column
  carries the 2026-11-18 (v1.5.2) readings; the Current column carries the
  2026-11-25 v1.5.4 readings from `release/v1.5.4/nivara-perf-v1.5.4.json`
  (same machine class, .NET 11.0.0, 3 child processes). B/op values are stable
  across runs (allocation-driven), confirming no regressions.
- **This refresh spans a runtime change (net10.0.11 → net11.0).** The Δ%
  compares across runtimes and is **indicative only** — same policy as
  cross-machine comparisons. Notable shifts (Frame Slice −52.7%,
  TransformerBlock +140.7%, Attn per-seq forward −25.3%) reflect the runtime
  retarget, not a code regression; this measurement re-baselines the
  `--compare` gate on the current build.
- **Frame Slice and AutoDiff RMSNorm fwd+bwd tripped the stable ops/s target (90%) on
  an immediate follow-up `--compare` run** (5,366 vs 7,091 and 356 vs 405
  ops/s) with **byte-identical B/op and gen0** — throughput-only noise on a
  load-sensitive microbenchmark (GA .NET 11.0.0 baseline), not an allocation
  regression. Issue #354 tracks the flakiness; the compare gate now treats
  stable-row ops/s as a soft signal (WARN below target, hard-fail only below the
  50% catastrophic floor) while B/op and gen0 remain hard gates.
- **Row.Where nullable-element GetValue 100k** is a new baseline row (no prior
  reading): 116.7 ops/s, **7,316,162 B/op** (~73 B/row) — the FilterByMask
  result-frame construction after the #349 fix removed per-element boxing. It
  now gates in `--compare` instead of printing NEW.
- **Issue #990 (Linear/attention rows):** `Prev` reset to `—` on the four affected
  rows above. The recorded baseline spans the `.NET 10.0.11 → 11.0.0` runtime
  transition and could not be validated as a same-machine comparison, so no `Δ`
  is reported. Allocation columns (`B/op`, `gen0/op`) are unchanged and remain the
  reliable regression signal.

- **B/op and gen0/op are allocation-driven and stable** across runs — they
  are the reliable regression signals for the `--compare` gate.
  ColumnSigmoid and the raw span chain are 0 B/op by construction (destination
  pre-allocated).
- **ops/s are load-sensitive.** Treat ops/s as order-of-magnitude; B/op and
  gen0/op are the reliable signals.

## Release Benchmark

Run this during release prep (step 5 of `RELEASING.md`). No external dependencies
beyond the .NET SDK. Always run **Release**, on an **idle machine**, with `--runs 3` for stable medians.

```powershell
dotnet run --project tests/Nivara.PerformanceTests -c Release -- --json release/vX.Y.Z/nivara-perf.json --runs 3
```

Commit `release/vX.Y.Z/nivara-perf.json` (required). Optionally keep a console capture (e.g. `core.txt`) alongside it per `RELEASING.md`.

**Update the Results table:**
1. Shift existing **Current** ops/s values to the **Prev** column (this is the
   prior release's reading — the previous Prev is superseded).
2. Place fresh measurements in the **Current** column.
3. Compute **Δ%** (`((Current − Prev) / Prev) × 100`) — the this-vs-last delta.
4. Keep **B/op** and **gen0/op** as-is (stability indicators).
5. New scenarios with no prior reading: leave Prev/Δ% blank.
6. Update the machine line and recording date at the top of the table.
