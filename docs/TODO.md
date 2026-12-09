# TODO: NivaraChat PEFT Silk-only showcase (Ionio ecommerce extraction LoRA)

## Problem

- NivaraChat can load LoRA adapters only as canonical Nivara `.nva` artifacts (`LoraAdapterIO.Load`).
  The selected Hugging Face adapter is a PEFT directory
  (`Ionio-ai/Qwen2.5-0.5B-Instruct-Ecommerce-Extraction-LoRA`, `adapter_config.json` +
  `adapter_model.safetensors`, base `Qwen/Qwen2.5-0.5B-Instruct`, r=32 alpha=64 q/k/v/o/gate/up/down,
  bias=none, LoRA). NivaraChat cannot consume it directly.
- There is no NivaraChat PEFT showcase for this adapter.
- Qwen/SmolLM modes currently report missing model files by printing and returning (soft failure);
  showcase/mode should fail loudly when required model files are missing.

Constraints (user): Silk-only showcase; download adapter/model with `hf` CLI into a gitignored
subfolder of `samples/data`; README gets a PEFT Showcase section with clear download/location
instructions; fail loudly if model/needed files are missing.

## Grounding (G1)

- Codebase (code-memory / source): `Nivara.AI.PeftLoraAdapterIO.Load(dir)` imports supported PEFT
  Llama-family LoRA adapters (safetensors) into canonical `LoraAdapterArtifact` (`src/Nivara.Extensions/AI/PeftLoraAdapterIO.cs`).
  `Nivara.AI.LoraAdapterIO.Load(path)` loads canonical `.nva` only (`src/Nivara.Extensions/AI/LoraAdapterIO.cs`).
  Silk consumption: `SilkQwenGpuRunner.LoadAdapterBundle` / `SilkSmolLMGpuRunner.LoadAdapterBundle` call
  `LoraAdapterIO.Load` then `SilkLoraAdapterLoader.ValidateAndParse` (shape/target validation, fail-fast).
  CPU consumption: `QwenMode.ApplyCpuAdapter` / `SmolLMMode.ApplyCpuAdapter` call `LoraAdapterIO.Load`.
- Adapter config is inside supported PEFT subset (LoRA, bias=none, no modules_to_save, 7 proj targets,
  safetensors, r=32 alpha=64). Base is `Qwen/Qwen2.5-0.5B-Instruct`, which matches NivaraChat's default
  Qwen model dir / ChatML template.
- Prompt format (HF card): Qwen chat template with exactly 2 messages (system + user). System is the
  extraction instruction; user is `E-commerce query:\n{query}\n\nJSON Schema:\n{compact_json_schema}`.
  Greedy decoding (temp 0). This fits existing Qwen ChatML rendering (no raw prompt hack).
- Existing rule: `--merge-adapter --silk` is intentionally unsupported and errors clearly; keep.
  No silent CPU fallback when Silk is selected.

Decision/red flag check: no unresolved decision. Behavior tightening: missing model files in Qwen/SmolLM
mode entrypoints becomes loud failure (stderr + `Environment.Exit(1)`) instead of print+return. This is
consistent with "fail loudly / no silent failure" and has small blast radius (mode entrypoints only).

## Blast radius

- `src/Nivara.Extensions/AI/LoraAdapterIO.cs` - add additive `LoadAuto(path)` dispatch (canonical `.nva`
  or PEFT dir/config). Existing `Load` unchanged.
- `src/Nivara.Extensions/Silk/SilkQwenGpuRunner.cs`, `SilkSmolLMGpuRunner.cs` - use `LoadAuto` for
  adapter bundle loading (enables `--silk --adapter <peft-dir>`). Validation unchanged.
- `samples/NivaraChat/Qwen/QwenMode.cs`, `samples/NivaraChat/SmolLM/SmollmMode.cs` - use `LoadAuto`;
  make missing-model-file path fail loudly. Add Silk-only `ecommerce-extract` Qwen submode that builds
  the card's system+user prompt and runs greedy generation.
- `samples/NivaraChat/Program.cs` - help text mention PEFT/ecommerce showcase (small).
- `samples/NivaraChat/README.md` - add PEFT Showcase (Silk-only) section with download/run instructions.
- `.gitignore` - ignore downloaded model/adapter showcase folders under `samples/data/`.
- `tests/Nivara.Tests` - targeted LoRA adapter IO tests for `LoadAuto`. CLI argument tests only if CLI
  surface contract requires update.
- No public NuGet API break (additive static method). No silent fallback.

## Planned changes

1. **`LoraAdapterIO.LoadAuto(string path)`** (additive)
   - `Directory.Exists(path)` => `PeftLoraAdapterIO.Load(path)`.
   - `File.Exists(path)` && filename is `adapter_config.json` => `PeftLoraAdapterIO.Load(configPath, sibling weights path)`.
   - `File.Exists(path)` => `LoraAdapterIO.Load(path)` (canonical `.nva`).
   - else throw `FileNotFoundException` with actionable message naming canonical `.nva` or PEFT dir
     (`adapter_config.json` + `adapter_model.safetensors`). No guessing.

2. **Silk runners**: `LoadAdapterBundle` calls `LoraAdapterIO.LoadAuto(adapterPath)`.

3. **NivaraChat Qwen/SmolLM**: CPU adapter apply/merge uses `LoadAuto`; missing model files -> stderr +
   `Environment.Exit(1)` with clear missing-file name and download hint. Keep `--merge-adapter --silk`
   unsupported.

4. **`--qwen ecommerce-extract` (Silk-only)**:
   - Requires `--silk` and `--adapter <peft-dir|.nva>`; `--model-dir` optional (defaults to qwen instruct dir).
   - Builds messages per card: system prompt constant + user `E-commerce query:\n{text}\n\nJSON Schema:\n{schema}`.
   - Default schema = small example schema from card (overridable by `--schema`).
   - Greedy by default, `--max-new-tokens` default 256 (overridable). Reuses existing generation options.
   - Fails loudly on missing model files / missing adapter / missing `--silk` / unknown options.

5. **README**: add "PEFT Showcase (Silk-only)" with:
   - what/why (HF PEFT LoRA adapter consumed by NivaraChat Silk Qwen path)
   - download commands (`hf download ...`) into gitignored `samples/data/` subfolders
   - run command for ecommerce-extract
   - notes: Silk/OpenCL required, no CPU fallback, no `--merge-adapter --silk`, adapter must match base model,
     PEFT subset supported (safetensors, LoRA, bias=none, q/k/v/o/gate/up/down); `.bin` PEFT not supported.

6. **.gitignore**: ignore downloaded showcase dirs (qwen model dir if needed and adapter dir), e.g.
   `samples/data/qwen2.5-0.5b-instruct/` (already common local) only if not already ignored? check; and
   `samples/data/hf-adapters/` / specific adapter folder used by README.

7. **Tests** (targeted): `LoadAuto` accepts PEFT dir, accepts canonical `.nva`, throws actionable error for
   missing path; PEFT config-path input resolves.

## Verification

- `dotnet build Nivara.slnx -c Release` (targeted projects at minimum) before committing.
- Ask before running tests. Targeted: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~LoraAdapterIOTests|FullyQualifiedName~PeftLoraAdapterIOTests"`
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` before push/PR.
- Manual smoke (human-run, Silk + model files required):
  - `hf download Qwen/Qwen2.5-0.5B-Instruct config.json model.safetensors tokenizer.json tokenizer_config.json vocab.json merges.txt --local-dir samples/data/qwen2.5-0.5b-instruct`
  - `hf download Ionio-ai/Qwen2.5-0.5B-Instruct-Ecommerce-Extraction-LoRA --local-dir samples/data/hf-adapters/ionio-ecommerce-extraction-lora`
  - `dotnet run -c Release --project samples/NivaraChat -- --qwen ecommerce-extract --silk --adapter samples/data/hf-adapters/ionio-ecommerce-extraction-lora --text "men's Nike running shoes in red under $100"`

## Planned commits

1. `docs: plan NivaraChat PEFT Silk showcase in TODO.md` (exists; update plan)
2. `feat: load PEFT LoRA adapters in NivaraChat Silk path`
3. `feat: add Silk-only Qwen ecommerce extraction PEFT showcase`
4. `docs: add NivaraChat PEFT Silk-only showcase instructions`
5. `test: cover LoRA adapter auto-load path resolution` (or fold into feat if tight)
6. `docs: remove TODO.md — plan executed` (only after G2 reviews clear)

## GitHub issues log

- (none yet - create immediately if deferred work/concern found during execution)

## Notes

- `--merge-adapter --silk` remains unsupported (clear error, no fallback) - out of scope.
- Pickle `.bin` PEFT adapters remain unsupported (existing actionable error) - by design.
- No claim that arbitrary HF PEFT adapters work; only supported Llama-family PEFT safetensors subset.
- Do not guess base model / do not silently swap model dirs.
