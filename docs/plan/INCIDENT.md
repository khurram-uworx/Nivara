# Incident analyses — fair fight

**Status:** open · **Bar:** five shared analyses under 3 s end to end. Under 1 s is the ideal. Beating Polars is not this plan.

## Where we are

Same Parquet, scenario A, incident window (666,665 returned). One warmup plus 5 medians. Nivara capture 2026-12-28, this machine. Polars capture 2026-12-27.

| | Polars | Nivara |
|---|---:|---:|
| Five analyses | 319.9 ms | 5600.1 ms |

| Analysis | Nivara (ms) | Under 1 s | Under 3 s |
|---|---:|---|---|
| Degradation Ordering | 1204 | no | yes |
| Deployment Correlation | 1381 | no | yes |
| Regional Partitioning | 2099 | no | yes |
| Grouped Aggregation | 809 | yes | yes |
| Saturation Ordering | 107 | yes | yes |

The 5.6 s total is the sum of those five medians. Each analysis is under 3 s on its own. The end-to-end bar is the sum, and 5.6 s does not meet it. Do not read this table as that claim.

Source: `release/vCurrent/nivaraincident-1m-nivara.txt` and `release/vCurrent/nivaraincident-1m-polars.txt`.

## What the seconds are

The rolling mean is 5.5 ms. Silk, OpenBLAS, and CLBlast do not appear in these lines.

- Degradation: `scan=553.2ms Filter=76.1ms Sort=388.4ms Rolling=5.5ms Shift=27.5ms Select=0.1ms`
- Deployment: `scan=758.2ms Filter=64.2ms Sort=433.3ms`
- Regional: `scan=415.2ms Filter=64.3ms Rank=1450.8ms`

#2111 gathered each row group once. The two filter copies are gone. The sort line dropped. The scan is still a Parquet decode, and the regional rank is still the general comparer.

## Next

1. **Row-group gather.** Issue #2111. Done on this capture. The filter line and the sort line dropped. The 1 s and 3 s end-to-end bars are not claimed.
2. **Numeric rank.** Sort `DurationMs` inside each region. The general comparer is the 1.5 s regional line on this capture.
3. **Scan floor.** A Parquet decode that still builds a `string[]` per row keeps degradation and deployment over 1 s. That cut is not #2111.

## Not this plan

- A GEMM or GEMV rewrite of these analyses.
- Memory-mapped files or pipes. The bytes are compressed column chunks. Mapping the file does not skip the decode.
- Treating the old 3.3 s capture as this machine. That was a different session.
