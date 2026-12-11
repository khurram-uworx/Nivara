# TODO: Make `LoraAdapterIO.LoadAuto` format detection explicit (point 12)

## Problem

`LoraAdapterIO.LoadAuto` (`src/Nivara.Extensions/AI/LoraAdapterIO.cs`) detects PEFT directories, `adapter_config.json` paths, and GGUF files (extension/magic), then falls back to `LoraAdapterIO.Load(path)` for any other existing file. When a user passes an unsupported/foreign file (e.g. a raw `adapter_model.safetensors`, a `.bin`, or a random file), the canonical envelope parser throws a confusing corruption/format error instead of an actionable "unsupported LoRA adapter format" message.

The missing-path case is already clear (`FileNotFoundException`).

## Proposed changes

1. **`src/Nivara.Extensions/AI/LoraAdapterIO.cs` — explicit routing in `LoadAuto`**
   - Keep existing routing order:
     - directory -> `PeftLoraAdapterIO.Load(path)`
     - file + basename `adapter_config.json` -> `PeftLoraAdapterIO.Load(configPath, sibling adapter_model.safetensors)`
     - file + `LooksLikeGguf(path)` -> `GgufLoraAdapterIO.Load(path)`
   - Replace unconditional fallback `return Load(path);` with:
     - if `LooksLikeNivaraArtifact(path)` -> `return Load(path);`
     - else throw `InvalidOperationException` with supported formats listed (canonical Nivara `.nva` / `lora_adapter` v1, PEFT adapter directory or `adapter_config.json` + `adapter_model.safetensors`, GGUF `.gguf`) and a targeted hint for common mistakes.

2. **`src/Nivara.Extensions/AI/LoraAdapterIO.cs` — add `LooksLikeNivaraArtifact(string path)` (private)**
   - Safe sniff, no throw on non-match (swallow `IOException`/`UnauthorizedAccessException`, like `LooksLikeGguf`).
   - Validate Nivara envelope shape: file >= 8 bytes; read `u64 LE` manifest length; length plausible (> 0, <= remaining file, bounded to sane max e.g. int.MaxValue); read manifest bytes; manifest is JSON object containing Nivara markers (`format == "nivara"` and/or known `kind` such as `lora_adapter`).
   - Do NOT rely on `.nva` extension alone (preserve loading canonical artifacts with odd extensions).
   - **Collision to handle:** SafeTensors also uses `u64 length + JSON`. Disambiguate by manifest markers (SafeTensors header has tensor descriptors/`__metadata__`, not Nivara `format/kind/version` manifest fields).

3. **Error messages (actionable)**
   - Raw `.safetensors` / `.bin` / unknown existing file: `InvalidOperationException` listing supported formats; include hint "pass a PEFT adapter directory containing adapter_config.json and adapter_model.safetensors (or the config file path), not a raw weights file" when the extension/name suggests a weights file (`.safetensors`, `.bin`).
   - Missing path remains `FileNotFoundException` (unchanged).

4. **No change to `Load(path)` strictness** — canonical envelope parse/validation remains strict; routing/UX fix is in `LoadAuto` only.

## Blast radius

- **Code:** `src/Nivara.Extensions/AI/LoraAdapterIO.cs` (public method behavior/message for unsupported inputs only; no signature change; new private helper). No other production code changes expected.
- **Callers:** `samples/NivaraChat/Qwen/QwenMode.cs` and `samples/NivaraChat/SmolLM/SmollmMode.cs` call `LoraAdapterIO.LoadAuto` (behavior unchanged for supported inputs). No other in-repo call sites.
- **Tests:** `tests/Nivara.Tests/AutoDiff/LoraAdapterIOAutoLoadTests.cs` (extend).
- **Public API:** no new/removed public members; exception message/selection changes for previously-invalid inputs only. No `PublicAPI.Unshipped.txt` change expected.
- **Docs/pins:** no docs citation/count changes expected; `DocsCoveragePins` unchanged unless a doc is edited.

## Verification steps

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` (before push/PR).
- Targeted tests (ask before running): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~LoraAdapterIOAutoLoadTests"`
- Broader LoRA/adapter sanity (ask before running): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~LoraAdapterIO|FullyQualifiedName~PeftLoraAdapterIO|FullyQualifiedName~GgufLoraAdapterIO"`
- Build: `dotnet build Nivara.slnx -c Release` (or covered by test).

## Planned commits

1. `docs: plan LoadAuto format detection fix in TODO.md`
2. `fix: make LoraAdapterIO.LoadAuto reject unsupported formats clearly` (code + tests)
3. `docs: remove TODO.md — plan executed` (only after G2 review clears)

## GitHub issues log

- [ ] (none) — create an issue immediately if deferred work/concern is found during execution (`gh issue create --repo khurram-uworx/Nivara`) and record it here.

## Reminder

As each task executes, if you find deferred work or a concern outside this plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record its number in the log — don't rely on memory or wait until the end of the plan.
