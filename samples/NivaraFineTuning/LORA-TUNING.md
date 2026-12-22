# NivaraFineTuning - LoRA SFT for Llama-family SLMs

This guide covers the LoRA (Low-Rank Adaptation) supervised fine-tuning (SFT) track of the
sample: adapting a pretrained Llama-family causal LM (Qwen2.5-0.5B-Instruct headline,
SmolLM-135M generic verification) to a behavioral task (worklog -> structured `LogTime`)
using Nivara's AutoDiff engine. For the DistilBERT/SST-2 track see [BERT-TUNING.md](BERT-TUNING.md).
For the cross-cutting LoRA feature picture see `docs/LORA.md`.

## Concepts and vocabulary

- **Causal LM**: a model that predicts the next token given previous tokens. Used here as
  the base for behavioral adaptation (not classification).
- **LoRA (Low-Rank Adaptation)**: instead of updating all base weights, inject a small
  trainable low-rank pair (A, B) into selected projections. Base weights stay frozen;
  only A and B train. `output = base(x) + (alpha/rank) * B(A(x))`.
- **Rank (r)**: inner dimension of the low-rank pair. Smaller = fewer trainable params and
  faster; larger = more capacity. Typical 4-16.
- **Alpha**: scaling factor for the LoRA contribution. Common rule: alpha = 2 * rank.
- **Targets**: which projections get LoRA adapters (q, k, v, o, ffn). More targets =
  more capacity and params.
- **Frozen base**: base model weights are not updated (no gradients); only adapter params
  train. Keeps base knowledge and reduces memory.
- **Prompt masking**: during SFT, loss is computed only on answer tokens; prompt tokens
  are masked with ignore index -100 so the model learns to produce the answer, not repeat
  the prompt.
- **Adapter artifact** (canonical `lora_adapter` v1): on-disk binary artifact carrying one slot per
  (layer, target) with raw A/B tensor blocks plus rank/alpha/targets/template/baseModelId
  metadata. Shared by CPU and Silk trainers; round-trips between backends (`Nivara.AI.LoraAdapterIO`).
- **CPU reference vs Silk/iGPU**: CPU path is the reference; Silk path targets iGPU.
  CPU/Silk parity is confirmed by controlled synthetic GPU-gated tests; real-checkpoint
  forward+loss smoke tests are scaffolded as `[Explicit, Category("Gpu")]`.
- **Parity**: numerical agreement between CPU and Silk forward/grad/step within documented
  tolerances (forward/loss 1.5e-3/2e-3, grad/weight rel 3e-2/5e-2).

## LoRA SFT (generic Llama-family, CPU reference)

The sample also ships a generic LoRA SFT trainer for Llama-family causal LMs (Qwen2.5-0.5B headline, SmolLM generic verification).

### CLI

```bash
dotnet run -c Release --project samples/NivaraFineTuning -- --mode ft-lora \
  --model-dir samples/data/qwen2.5-0.5b-instruct \
  --train-data samples/data/worklog/train.jsonl \
  --val-data samples/data/worklog/test.jsonl \
  --template qwen --epochs 1 --max-examples 32 --max-len 256 \
  --rank 8 --alpha 16 --targets q,v --seed 42 --out-dir out/worklog-lora
```

Key options: `--template qwen|smollm`, `--rank`, `--alpha`, `--targets q,k,v,o,ffn`, `--patience` (early stopping, 0=disabled), `--min-delta`, `--grad-accum`, `--max-examples`, `--max-len`, `--seed`, `--log-every`, `--max-memory` (advisory memory budget in bytes, reported in the artifact; not a hard cap), `--eval`/`--no-eval` (run base vs adapted eval during ft-lora; default on), `--precision native|f32|bf16|fp16` (default for ft-lora/ft-eval: `native` = BF16 storage + F32 compute; `f32` = full float32; `bf16` alias of native for qwen/smollm; `fp16` rejected for SmolLM/Qwen; Silk ft-* requires native/bf16).

### SmolLM verification path

```bash
dotnet run -c Release --project samples/NivaraFineTuning -- --mode ft-lora \
  --model-dir samples/data/smollm-135m-instruct \
  --train-data samples/data/worklog/train.jsonl \
  --val-data samples/data/worklog/test.jsonl \
  --template smollm --epochs 1 --max-examples 8 --max-len 128 \
  --rank 4 --alpha 8 --targets q,v --seed 42 --out-dir out/worklog-lora-smollm
```

Follow with eval:

```bash
dotnet run -c Release --project samples/NivaraFineTuning -- --mode ft-eval \
  --model-dir samples/data/smollm-135m-instruct \
  --test-data samples/data/worklog/test.jsonl \
  --adapter out/worklog-lora-smollm/lora-adapter.nva --template smollm
```

## Evaluation harness (Qwen worklog LoRA)

This is the before/after harness for the worklog `LogTime` SFT story: measure base model case success on a fixed eval set, fine-tune with LoRA, measure again, and compare the delta. It is a domain-specific, reproducible sample harness — not a general tool-calling benchmark.

### Metric: tool-call/behavior case success (headline)

The headline metric is **case success** (reported as "Tool-call/behavior success"): the fraction of eval cases whose model output matches the expected behavior for that case.

- **Tool-call case** (`ExpectedClarification == false`): success only when the prediction is a structurally valid tool-call response **and** the predicted `LogTime` calls exactly match the expected calls as a multiset of `(ticket, hours, date)` with the correct count. (This implies ticket/hours/date correctness and correct multi-ticket handling.)
- **Clarification case** (`ExpectedClarification == true`): success only when the prediction is a clarification **and** contains no `LogTime` tool call.
- Otherwise the case fails.

Component rates are reported for diagnosis (not as the headline): `valid_structure`, `ticket`, `hours`, `date`, `multi_ticket`, `clarification`, `convention`. "Tool-call success" is shorthand in docs; the case-success definition above is the authoritative meaning.

### Canonical Qwen + worklog commands (human-run)

All commands are slow/model-dependent. Run explicitly with `-c Release`, capture logs/reports to files, and do not poll or run long benchmarks unprompted. The eval set is the deterministic committed split (`samples/data/worklog/test.jsonl`, provenance in `samples/data/worklog/provenance.json`).

1. **Baseline eval (base model, no adapter):**

```bash
dotnet run -c Release --project samples/NivaraFineTuning -- --mode ft-eval \
  --model-dir samples/data/qwen2.5-0.5b-instruct \
  --test-data samples/data/worklog/test.jsonl \
  --template qwen --max-new-tokens 128 \
  --out-dir out/worklog-eval-base
```

2. **LoRA fine-tune (Qwen headline path, integrated base-vs-adapted eval by default):**

```bash
dotnet run -c Release --project samples/NivaraFineTuning -- --mode ft-lora \
  --model-dir samples/data/qwen2.5-0.5b-instruct \
  --train-data samples/data/worklog/train.jsonl \
  --val-data samples/data/worklog/test.jsonl \
  --template qwen --epochs 3 --max-len 256 \
  --rank 8 --alpha 16 --targets q,v --seed 42 \
  --out-dir out/worklog-lora-qwen
```

Both CPU and Silk `ft-lora` paths save the canonical adapter artifact as `lora-adapter.nva` in the output dir. The report records the actual adapter path and SHA256.

3. **Before/after eval (base vs adapted, same fixed eval set):**

```bash
dotnet run -c Release --project samples/NivaraFineTuning -- --mode ft-eval \
  --model-dir samples/data/qwen2.5-0.5b-instruct \
  --test-data samples/data/worklog/test.jsonl \
  --template qwen --max-new-tokens 128 \
  --adapter out/worklog-lora-qwen/lora-adapter.nva \
  --out-dir out/worklog-eval-qwen
```

For Silk/OpenCL evaluation, add `--silk` (Qwen/SmolLM causal-LM adapters; requires OpenCL and fails clearly when unavailable — no CPU fallback):

```bash
dotnet run -c Release --project samples/NivaraFineTuning -- --mode ft-eval --silk \
  --model-dir samples/data/qwen2.5-0.5b-instruct \
  --test-data samples/data/worklog/test.jsonl \
  --template qwen --max-new-tokens 128 \
  --adapter out/worklog-lora-qwen/lora-adapter.nva \
  --out-dir out/worklog-eval-qwen-silk
```

Verify flag names against `--help` before publishing; if flags differ from this guide, prefer the code. Use `--max-examples` only for smoke checks; do not label smoke numbers as a run-of-record.

### How to read the report

`ft-eval` writes `ft-eval-report.json` and `ft-eval-report.md` (in `--out-dir`, or next to the adapter when `--out-dir` is omitted). `ft-lora` writes `ft-lora-report.json` and `ft-lora-report.md` in the output dir.

- **Summary (headline):** `Tool-call/behavior success (base|adapted): X/Y (P%)` and `Delta: +R pp (x% -> y%)`. This is the before/after case-success view.
- **Component breakdown:** `case_success` plus `valid_structure`, `ticket`, `hours`, `date`, `multi_ticket`, `clarification`, `convention` (from `Base (component breakdown)` / `LoRA-adapted (component breakdown)` and the typed `baseWorklogMetrics` / `adaptedWorklogMetrics` JSON fields). The string fields `baseMetrics` / `adaptedMetrics` and `evalDeltas` capture the same breakdown/delta text.
- **Provenance:** `datasetPath`, `datasetName`, `datasetProvenanceHash` (read from nearby `provenance.json` when available), `decodeMode` (`greedy`), `evalMaxNewTokens`, `timestampUtc`, `commandLine`, plus model/template/backend/device/adapter path+SHA256. A run without provenance fields is a demo run, not a run-of-record.
- **Per-case evidence (optional):** `--per-case-out <path>` writes one JSONL record per eval case (index/kind, expected, predicted, parsed calls, success/failure, reason). When comparing base and adapted, outputs are named `<name>.base.jsonl` and `<name>.adapted.jsonl`; a base-only run writes the given path.

### Honest limits / non-goals

- **Domain-specific, not general tool-calling.** Measures the worklog `LogTime` schema (`ticket`, `hours`, `date`) rendered through Qwen/SmolLM chat templates. A gain here does not imply general agent or tool-use improvement.
- **Synthetic deterministic eval set.** `samples/data/worklog/test.jsonl` is generated deterministically (`WorklogSftDataset.GenerateSynthetic`, provenance in `samples/data/worklog/provenance.json`). Good for regression/showcase; not a real-user distribution.
- **Small model + greedy decode.** Results depend on model checkpoint, template, max length/new tokens, and greedy decoding. Not a sampling-robustness or multi-model benchmark.
- **Structure is not semantic/business success.** A parseable tool call can still be wrong for intent outside the schema; case success is defined by the schema/behavior match above.
- **Base prompt-sensitivity is part of baseline.** A non-SFT base model may emit non-conforming text; that is a real baseline gap and is counted by the same metric.
- **Controlled in-domain split, not OOD proof.** Train/test are deterministic disjoint splits from the same generator/provenance policy.
- **Reproducibility is conditional.** Comparable only when dataset+order, model weights, template/decoding, adapter, and code path match. Run-of-record claims require a committed report with provenance (and no model weights).
- **Slow / human-run.** Qwen inference and LoRA training are slow; capture output to files. Do not label smoke runs as run-of-record.
- **Silk is a separate backend.** `--silk` requires OpenCL and has no CPU fallback. Do not mix CPU and Silk numbers in one before/after claim without labeling backend.
- **No x%/y% claims without evidence.** Do not publish before/after numbers without a run-of-record artifact that includes provenance.

### Measured run-of-record (2026-12-09, Silk iGPU)

Measured on Intel(R) Graphics (OpenCL driver 32.0.101.8826, Intel(R) Corporation), Windows, .NET 11.0.3, Release, Silk backend with `--precision native` (BF16 storage + F32 compute). Model: Qwen2.5-0.5B-Instruct (`samples/data/qwen2.5-0.5b-instruct`, 494,032,768 base params). Dataset: deterministic worklog split (`train.jsonl` 351 / `test.jsonl` 99, provenance hash `45ee448e...5b29a6d`). Greedy decode, `maxNewTokens=128`, seed 42, rank 8, alpha 16, targets `q,v`, maxLen 256, 3 epochs. Source: `samples/NivaraFineTuning/run-of-records/lora/` (PASS, commit `6a545596`); reports/per-case JSONL/summary included, adapter `lora-adapter.nva` committed (SHA256 `7522dff1...a9e2d6`).

This run supersedes the 2026-12-07 Silk iGPU record (same machine/dataset/config), which measured 0/99 -> 0/99 with degenerate adapted outputs before the #1749 training fix and the #1757 canonical adapter-format migration.

**Time/effort (sequential, one machine):**

| Step | Config | Wall time | Notes |
| --- | --- | ---: | --- |
| Baseline eval (`ft-eval`, base only) | 99 cases, maxNewTokens 128 | 292 s (~4.9 min) | ~3.0 s/example incl. model load |
| LoRA training (`ft-lora --silk`) | 351 train / 99 val, 3 epochs, maxLen 256, rank 8, alpha 16, targets q,v | 4322 s (~72.0 min) | incl. epoch val-loss eval; best epoch 3 |
| Integrated base-vs-adapted eval | 99x2 generations, greedy, maxNewTokens 128 | 1003 s (~16.7 min) | ~5.1 s/generation |
| **Total (baseline + train + eval)** | sequential, no reruns | **~94 min (~1h 34m)** | excludes preflight/build/smoke |

**Training loss (measured):**

| Epoch | Train loss | Val loss |
| ---: | ---: | ---: |
| initial | - | 1.8900 |
| 1 | 0.4551 | 0.08857 |
| 2 | 0.04272 | 0.005607 |
| 3 | 0.004415 | 0.002641 (best) |

**Case-success (measured, headline):**

| Config | Case success | Valid structure | Ticket | Hours | Date | Multi-ticket | Clarification | Convention |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base (no adapter) | 0/99 (0.0%) | 0/99 | 0/99 | 0/99 | 0/99 | 0/12 | 0/10 | 0/36 |
| LoRA-adapted | 96/99 (97.0%) | 99/99 | 87/99 | 86/99 | 87/99 | 9/12 | 10/10 | 35/36 |
| Delta | +97.0 pp | +100.0% | +87.9% | +86.9% | +87.9% | +75.0% | +100.0% | +97.2% |

**Caveats.** This is a provenance-backed run-of-record showing a clear domain-adaptation lift on the deterministic worklog eval (0/99 -> 96/99 case success) after #1749/#1757. It is **not a general tool-calling claim**. The 3 failures are case 0 (multi-ticket, dropped one of two expected calls), case 65 (multi-ticket, dropped one of two expected calls), and case 71 (multi-ticket, wrong hours on one call: expected `OPS-19:4:2026-07-12 | UI-77:4:2026-07-12`, predicted `OPS-19:2:2026-07-12 | UI-77:4:2026-07-12`). Timing is a single AC-session iGPU measurement (no run-to-run variance study); expect machine/thermal/driver variance. Results are scoped to this synthetic schema/model/template/decoding/backend; reproduce via the commands above and the committed report fields (provenance hash, command line, adapter SHA256).

### Adapter format and how to use it

Saved as a canonical `lora_adapter` v1 binary artifact (`.nva`) containing manifest + raw A/B tensor blocks (rank/alpha/targets/template/baseModelId metadata). Loaded with shape/rank/count/target validation via `Nivara.AI.LoraAdapterIO`. Both CPU and Silk (`--silk`) paths share this artifact contract, and each `ft-lora`/`ft-eval` run writes a structured JSON report (`ft-lora-report.json` / `ft-eval-report.json`) with device, params, losses, elapsed, adapter path + SHA256, and D2a parity status.

The committed run-of-record adapter is `samples/NivaraFineTuning/run-of-records/lora/run/02-lora-train-eval/lora-adapter.nva` (SHA256 `7522dff1...a9e2d6`; base `qwen2.5-0.5b-instruct`, rank 8, alpha 16, targets `q,v`, template `qwen`). Use it against the matching base model + template:

```bash
# Evaluate base vs adapted on the worklog eval set (Silk/iGPU; drop --silk for CPU)
dotnet run -c Release --project samples/NivaraFineTuning -- --mode ft-eval --silk \
  --model-dir samples/data/qwen2.5-0.5b-instruct \
  --test-data samples/data/worklog/test.jsonl \
  --template qwen --max-new-tokens 128 \
  --adapter samples/NivaraFineTuning/run-of-records/lora/run/02-lora-train-eval/lora-adapter.nva \
  --out-dir out/worklog-eval-qwen-ror
```

For interactive use, load the same adapter in NivaraChat (CPU: `--adapter <path>` / `--merge-adapter <path>`; Silk inference: `--adapter <path>` for runtime unmerged, or `--merge-adapter --silk` to merge into Silk runtime weight buffers natively (`MergeLoadedAdapter`; no whole-model CPU materialization; INT8/INT4 quantized base weights not supported for merge)). Rank/alpha/targets are read from the adapter manifest; the loader validates shape/rank/count/targets and fails fast on mismatch.

The committed adapter is also in-repo at `samples/data/worklog/lora-adapter.nva`, so the NivaraChat showcase needs no path:

```bash
# One command: base vs adapted worklog prompts, adapted LogTime executed as a MEAI AIFunction
dotnet run -c Release --project samples/NivaraChat -- --qwen worklog --max-cases 4
dotnet run -c Release --project samples/NivaraChat -- --qwen worklog --silk --max-cases 4   # Silk/OpenCL
```

See `samples/NivaraChat/README.md` ("Worklog LoRA showcase (committed adapter)") for the tool-dispatch
path, the honest default (case 0 is a known miss) and the scope boundary.

### Defaults / memory guard

Per-example steps, small defaults (`maxLen=256`). `--max-examples` caps data; `--max-len` capped at 2048 and validated against model `MaxPositionEmbeddings`. Gradient accumulation via `--grad-accum`. Early stopping via `--patience`/`--min-delta`.
