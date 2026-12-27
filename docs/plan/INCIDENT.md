# Incident analyses — fair fight

**Status:** open · **Bar:** five shared analyses under 3 s end to end. Under 1 s is the ideal. Beating Polars is not this plan.

## Where we are

Same Parquet, scenario A, incident window (666,665 returned, 840,000 read). One warmup plus 5 medians. 2026-12-27, this machine.

| | Polars | Nivara |
|---|---:|---:|
| Five analyses | 319.9 ms | 9035.1 ms |

| Analysis | Nivara (ms) | Under 1 s | Under 3 s |
|---|---:|---|---|
| Degradation Ordering | 2398 | no | yes |
| Deployment Correlation | 3085 | no | no |
| Regional Partitioning | 2410 | no | yes |
| Grouped Aggregation | 999 | yes | yes |
| Saturation Ordering | 143 | yes | yes |

The 9.0 s total is the sum of those five medians. Deployment is the analysis that misses 3 s. Degradation and regional miss 1 s and clear 3 s only on their own, not as part of a 3 s total.

Source: `release/vCurrent/nivaraincident-1m-nivara.txt` and `release/vCurrent/nivaraincident-1m-polars.txt`.

## What the seconds are

The rolling mean is 11.4 ms. Silk, OpenBLAS, and CLBlast do not appear in these lines.

- Degradation: `scan=1261.5ms Filter=756.9ms Filter=232.6ms Sort=728.7ms`
- Deployment: `scan=1481.9ms Filter=433.1ms Filter=215.2ms Sort=746.6ms`
- Regional: `Rank=1231.6ms`, then scan 468 ms and two filters

Each filter builds a `List<int>` and reflection-copies every column (`FilterOperation.ApplyMask`, `ColumnFilterHelper.CreateFilteredColumn`). The second `Where` does it again. Sort builds another index and `ReorderColumn` copies every column again. The scan concatenates row groups into one array before any of that.

## Next

1. **Row-group gather.** Issue #2111. Read one row group, apply both timestamp bounds, keep one selection index, gather survivors once, append. Sort once at the end and gather the strings once. This is the filter line and the sort line. It is the first issue. Do not claim the 1 s or 3 s bar inside that issue.
2. **Numeric rank.** Sort `DurationMs` inside each region. The general comparer is still the 1.2 s regional line. File when #2111 has a new phase line.
3. **Scan floor.** After the gather, a Parquet decode that still builds a `string[]` per row can keep degradation and deployment over 1 s. That cut is not #2111.

## Not this plan

- A GEMM or GEMV rewrite of these analyses.
- Memory-mapped files or pipes. The bytes are compressed column chunks. Mapping the file does not skip the decode.
- Treating the old 3.3 s capture as this machine. That was a different session.
