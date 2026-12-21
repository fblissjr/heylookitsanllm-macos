# AGENTS.md

Native Swift 6.4 (`v6` language mode) multiplatform (`macOS 27.2+` / `iOS 27.2+`; `27.3+` behind `#available`) inference workbench, multimodal embedding studio, and embedded HTTP/SSE server for Apple Silicon.

## Routing (read only what you touch)

- **Context:** [VISION](VISION.md) · [USER_GUIDE](docs/USER_GUIDE.md) · [wiki](docs/wiki/README.md) · [CURRENT](docs/project/CURRENT.md) · [TODO](docs/project/TODO.md) · [PARITY](docs/project/PARITY_EXECUTION_PLAN.md)
- **Gitignored:** `internal/`, `coderef/`, `models/`, `heylook.toml`, `.agents/skills/`.

| Area | Targets / Paths | Wiki |
|---|---|---|
| Topology & invariants | `Package.swift`, `Sources/HeylookApp/`, `Sources/HeylookCLI/` | [architecture_overview](docs/wiki/architecture_overview.md) |
| Engine contract, samplers, templates | `Sources/HeylookCore/{Engine,Sampling,Parsing,Config}/` | [engine_contract_and_provenance](docs/wiki/engine_contract_and_provenance.md) |
| Providers, streaming, dual-lane compute | `Sources/HeylookEngines/` | [providers_and_heterogeneous_compute](docs/wiki/providers_and_heterogeneous_compute.md) |
| Multimodal embeddings & ANE towers | `Sources/HeylookEmbeddings/` | [multimodal_embeddings_and_ane](docs/wiki/multimodal_embeddings_and_ane.md) |
| HTTP/SSE wire API & SQLite WAL | `Sources/HeylookServer/`, `Sources/HeylookCore/{Wire,Store}/` | [wire_api_and_sqlite_store](docs/wiki/wire_api_and_sqlite_store.md) |
| Model onboarding, quant & export | `ModelTemplateInfo.swift`, `scripts/` | [model_family_onboarding](docs/wiki/model_family_onboarding.md) |
| SwiftUI & macOS 27.2+ design | `Sources/HeylookUI/`, `Sources/HeylookApp/` | [ui_architecture_and_macos27](docs/wiki/ui_architecture_and_macos27.md) |
| Sharp edges & incident rationales | Cross-cutting | [sharp_edges](docs/wiki/sharp_edges.md) |

## Commands

- Fast SwiftPM: `swift build` · `swift test` (sandboxed: `GIT_CONFIG_GLOBAL=/dev/null TMPDIR=/tmp CLANG_MODULE_CACHE_PATH=/tmp/clang-cache swift test --disable-sandbox --scratch-path /tmp/heylook-build --cache-path /tmp/heylook-spm-cache -Xswiftc -module-cache-path -Xswiftc /tmp/swift-module-cache`)
- Native Xcode + Metal (`default.metallib` + MLX/CoreAI): `./scripts/build_native.sh [build|test|app|cli <cmd>]`
- Live smoke probes: `./scripts/live_smoke.sh [--build swiftpm|xcode|none] [--model <id>] [--only <probe,...>]` (`--build none --list` for probe names)
- CLI & export playbooks: see [USER_GUIDE](docs/USER_GUIDE.md) and [model_family_onboarding](docs/wiki/model_family_onboarding.md); toolchain/skills sync: `./scripts/update_dev_env.sh`

## Core rules

- **Remote SwiftPM deps only.** Canonical remote URLs in `Package.swift` — never `.package(path: ...)` or phantom packages.
- **Path privacy.** No personal home paths, sibling traversals, or full names in tracked files; use repo-relative paths, `homeDirectoryForCurrentUser`, or `HEYLOOK_*` env vars.
- **Truthful runtime.** Zero silent synthetic fallbacks or hash-vector masquerades in `Sources/`.
- **Derive, don't copy.** Derive capabilities, sampler schemas, and provenance from canonical Swift definitions and checkpoint files.
- **No migrations.** Solo deploy: idempotent `CREATE TABLE IF NOT EXISTS` or clean table recreation in `SQLiteStore`/`VectorStore`.
- **Git.** Stage files by name (`git add <file>`), never `git add -A` or `git add .`.
- **Read-only config mode.** `HEYLOOK_READONLY_MODEL_CONFIG=1` returns `409` on local model/config/template writes.
