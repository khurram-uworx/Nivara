# Worklog SFT seed data

Synthetic worklog fine-tuning seed data for the Nivara LoRA SLM showcase.

## Files

- `train.jsonl` — 351 training examples
- `test.jsonl` — 99 evaluation examples
- `provenance.json` — deterministic generation metadata and hash
- `lora-adapter.nva` — committed run-of-record LoRA adapter (canonical `lora_adapter` v1)

## Committed adapter

`lora-adapter.nva` is the adapter from the measured 2026-12-09 Qwen2.5-0.5B worklog run-of-record
(base 0/99 → adapted 96/99 case success; Silk/iGPU). It is the same artifact as
`samples/NivaraFineTuning/run-of-records/lora/run/02-lora-train-eval/lora-adapter.nva`:

- SHA256: `7522dff145b59f7dbb0c8822c3ff457e69e4bcdba9c0d02fd9f2fbc315a9e2d6`
- Base model: `qwen2.5-0.5b-instruct`, template `qwen`
- Rank 8, alpha 16, targets `q,v`, max length 256, seed 42

Use it in the NivaraChat showcase:

```bash
dotnet run -c Release --project samples/NivaraChat -- --qwen worklog --silk --max-cases 4
```

See `samples/NivaraChat/README.md` ("Worklog LoRA showcase") and
`samples/NivaraFineTuning/LORA-TUNING.md` (measured run-of-record) for scope and caveats.

## Format

Each line is a JSON object with `messages`: `system`, `user`, `assistant`.

The task is behavioral/domain adaptation: convert natural-language worklog entries into
structured `LogTime` tool calls with fields `ticket`, `hours`, `date` (ISO `YYYY-MM-DD`).

## Domain conventions

- Standard office day = 8 hours.
- "all day" / "full day" = 8 hours (not 24h).
- "half day" = 4 hours.
- Explicit durations use the stated value; minute durations use a deterministic fraction rule
  (`minutes / 60`, rounded to 2 decimals, `MidpointRounding.AwayFromZero`).
- Relative dates are resolved deterministically from a fixed base date/seed policy
  (default base date `2026-07-19` in `provenance.json`).
- Multiple tickets produce separate tool calls.
- Ambiguous/non-worklog input asks for clarification.

## Provenance

Synthetic data generated deterministically by `NivaraFineTuning.WorklogSftDataset.GenerateSynthetic`
(seed/count/baseDate/ratios recorded in `provenance.json`). No external path dependency required.
