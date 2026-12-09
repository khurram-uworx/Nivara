# TODO: NivaraChat PEFT showcase (Qwen2.5-Coder-0.5B-Instruct LoRA, Silk-only)

## Problem

- NivaraChat can load LoRA adapters only as canonical Nivara `.nva` artifacts (`LoraAdapterIO.Load`).
  The target Hugging Face model is a PEFT adapter directory
  (`nschenk16/Masterthesis-Qwen2.5-Coder-0.5B-Instruct-8000`, `adapter_config.json` +
  `adapter_model.safetensors`, base `Qwen/Qwen2.5-Coder-0.5B-Instruct`, r=32 alpha=64 q/k/v/o/gate/up/down).
- NivaraChat has no PEFT showcase instructions for this adapter.
- Qwen mode currently reports missing model files by printing and returning (soft failure); the showcase
  must fail loudly when model/needed files are missing.

Constraints (from user): Silk-only showcase; download adapter/model with `hf` CLI into a gitignored
subfolder of `samples/data`; README gets a PEFT Showcase section with clear download/location
instructions; fail loudly if model/needed files are missing.

## Grounding (G1)

- Codebase (code-memory): `Nivara.AI.PeftLoraAdapterIO.Load(dir)` already imports supported PEFT
  Llama-family LoRA adapters (safetensors) into canonical `LoraAdapterArtifact` (`src/Nivara.Extensions/AI/PeftLoraAdapterIO.cs`).
  `Nivara.AI.LoraAdapterIO.Load(path)` loads canonical `.nva` only (`src/Nivara.Extensions/AI/LoraAdapterIO.cs`).
  Silk consumption: `SilkQwenGpuRunner.LoadAdapterBundle` / `SilkSmolLMGpuRunner.LoadAdapterBundle` call
  `LoraAdapterIO.Load` then `SilkLoraAdapterLoader.ValidateAndParse` (shape/target validation, fail-fast).
  CPU consumption: `QwenMode.ApplyCpuAdapter` / `SmolLMMode.ApplyCpuAdapter` call `LoraAdapterIO.Load`.
- NivaraChat Qwen submodes are ChatML/instruct (`QwenChatTemplate.Render`) which matches this instruct
  adapter; no raw-prompt special case needed. `--merge-adapter --silk` is intentionally unsupported and
  already errors clearly (keep).
- Adapter config is within supported PEFT subset (LoRA, bias=none, no modules_to_save, 7 proj targets,
  safetensors). Base is `Qwen/Qwen2.5-Coder-0.5B-Instruct` (different weights than default
  qwen2.5-0.5b-instruct) so `--model-dir` must be explicit.
- Docs/behavior rules: no silent fallback; wrong/missing knobs fail loudly; keep changes minimal.

Decision/red flag check: no unresolved decision. The only product choice is "fail loudly" semantics for
missing model files in Qwen/SmolLM modes - implement as Console.Error + Environment.Exit(1) (matches
CLI validation style) rather than a silent return. This is a behavior tightening (louder failure) with
small blast radius (CLI mode entry points only).

## Blast radius

- `src/Nivara.Extensions/AI/LoraAdapterIO.cs` - add `LoadAuto` dispatch (canonical `.nva` or PEFT dir).
  Callers that opt in change behavior only for paths that were previously invalid (PEFT dirs) or missing;
  canonical `.nva` path remains routed to `Load`.
- `src/Nivara.Extensions/Silk/SilkQwenGpuRunner.cs`, `SilkSmolLMGpuRunner.cs` - use `LoadAuto` for
  adapter bundle loading (enables `--silk --adapter <peft-dir>`). No shape/validation changes.
- `samples/NivaraChat/Qwen/QwenMode.cs`, `samples/NivaraChat/SmolLM/SmollmMode.cs` - use `LoadAuto`;
  make missing-model-file path fail loudly (stderr + exit 1). Qwen/SmolLM mode entrypoints only.
- `samples/NivaraChat/Program.cs` - no behavior change expected (help text may mention PEFT dir).
- `samples/NivaraChat/README.md` - add PEFT Showcase (Silk-only) section.
- `.gitignore` - ignore downloaded PEFT showcase model/adapter data folders.
- Tests: `tests/Nivara.Tests` LoRA adapter IO tests (+ maybe CLI argument test only if surface changes).
  No public NuGet API break (additive static method only).

## Planned changes

1. **`LoraAdapterIO.LoadAuto(string path)`** (additive)
   - If `Directory.Exists(path)`: return `PeftLoraAdapterIO.Load(path)` (PEFT dir; validates supported subset).
   - If `File.Exists(path)`: return `LoraAdapterIO.Load(path)` (canonical `.nva`).
   - If path looks like a PEFT config file (`adapter_config.json`): load via `PeftLoraAdapterIO.Load(configPath, sibling weights)`.
   - Otherwise throw `FileNotFoundException`/`DirectoryNotFoundException` with actionable message naming
     expected canonical `.nva` or PEFT dir (`adapter_config.json` + `adapter_model.safetensors`).
   - No guessing, no fallback.

2. **Silk runners**: `LoadAdapterBundle` calls `LoraAdapterIO.LoadAuto(adapterPath)`.

3. **NivaraChat Qwen/SmolLM**: CPU adapter apply/merge uses `LoadAuto`; missing model files -> stderr +
   `Environment.Exit(1)` with clear download hint (model dir + expected files). Adapter load errors propagate
   (already loud). Keep `--merge-adapter --silk` unsupported.

4. **README**: add "PEFT Showcase (Silk-only)" with:
   - what it is (PEFT LoRA adapter, Qwen2.5-Coder-0.5B-Instruct, structured ticket output; Silk-only)
   - download commands (`hf download ...`) into gitignored `samples/data/` subfolders
   - run command (`--qwen plain --silk --model-dir ... --adapter ... --text ...`)
   - notes: Silk/OpenCL required, no CPU fallback, no `--merge-adapter --silk`, base/model must match adapter,
     PEFT subset supported (safetensors, LoRA, bias=none, q/k/v/o/gate/up/down)

5. **.gitignore**: add `samples/data/qwen2.5-coder-0.5b-instruct/` and
   `samples/data/qwen-ticket-lora-8000/` (or the exact chosen folder names used in README).

6. **Tests** (targeted): `LoadAuto` accepts PEFT dir (synthetic fixture), accepts canonical `.nva`, throws
   actionable error for missing/invalid path. No full suite without confirmation.

## Verification

- `dotnet build Nivara.slnx -c Release` (or targeted projects) before committing.
- Ask before running tests. Targeted: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~LoraAdapterIOTests|FullyQualifiedName~PeftLoraAdapterIOTests"`
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` before push/PR.
- Manual smoke (human-run, Silk + model files required): download model+adapter then run
  `dotnet run -c Release --project samples/NivaraChat -- --qwen plain --silk --model-dir samples/data/qwen2.5-coder-0.5b-instruct --adapter samples/data/qwen-ticket-lora-8000 --text "..."`

## Planned commits

1. `docs: plan NivaraChat PEFT Silk showcase in TODO.md`
2. `feat: load PEFT LoRA adapter dirs for Silk Qwen/SmolLM`
3. `docs: add NivaraChat PEFT Silk-only showcase instructions`
4. `test: cover LoRA adapter auto-load path resolution` (or fold into feat if small/tight)
5. `docs: remove TODO.md — plan executed` (only after G2 reviews clear)

## GitHub issues log

- (none yet - create immediately if deferred work/concern found during execution)

## Notes

- `--merge-adapter --silk` remains unsupported (clear error, no fallback) - out of scope.
- Pickle `.bin` adapters remain unsupported (existing actionable error) - by design.
- No claim that arbitrary HF PEFT adapters work; only supported Llama-family PEFT safetensors subset.
