#!/usr/bin/env bash
set -euo pipefail

# Build, test, install, or run heylookitsanllm-macos with remote SwiftPM native packages enabled
# (mlx-swift, mlx-swift-lm, swift-transformers / swift-jinja, optional coreai-models) and Xcode Metal shader compilation.
#
# Examples:
#   ./scripts/build_native.sh install                     # Default: pull latest upstream 'main', compile Release, install CLI + App
#   ./scripts/build_native.sh build [--with-coreai]       # Pull latest upstream 'main' and compile Debug App + CLI
#   ./scripts/build_native.sh test [--no-pull]            # Run HeylookTests against upstream 'main'
#   ./scripts/build_native.sh --pinned install            # Fallback: compile against pinned revisions in Package.swift
#   ./scripts/build_native.sh cli <subcommand...>
#   ./scripts/build_native.sh app

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

export HEYLOOK_ENABLE_NATIVE_MLX="${HEYLOOK_ENABLE_NATIVE_MLX:-1}"
export HEYLOOK_ENABLE_COREAI="${HEYLOOK_ENABLE_COREAI:-0}"
export HEYLOOK_LATEST_SOURCE="${HEYLOOK_LATEST_SOURCE:-1}"

APPS_SUBDIR="Applications"
INSTALL_PREFIX="${HEYLOOK_INSTALL_DIR:-${HOME}/.heylook/bin}"
INSTALL_APP_DIR="${HEYLOOK_INSTALL_APP_DIR:-${HOME}/${APPS_SUBDIR}}"
INSTALL_APP=1
PULL_LATEST=1
BUILD_CONFIG=""
FORCE_REBUILD=0
ACTION=""
PASSTHROUGH_ARGS=()

print_usage() {
  cat >&2 <<EOF
Usage: $0 [--pinned|--no-pull] [--with-coreai] <action> [options]

Actions:
  build                 Pull latest upstream 'main' and build heylook-app + heylook-cli via xcodebuild + Metal
  test                  Pull latest upstream 'main' (unless --no-pull) and run HeylookTests via xcodebuild
  install               Pull latest upstream 'main', compile Release from source, and install ~/.heylook/bin/heylook-cli + <HOME>/Applications/HeylookWorkbench.app
  cli <args...>         Build (if needed) and execute heylook-cli
  app <args...>         Build (if needed) and launch HeylookWorkbench.app

Options:
  --latest-source       Pull and compile bleeding-edge upstream 'main' branches (default)
  --from-source         Alias for --latest-source (default)
  --no-pull             Keep currently resolved Package.resolved commits without hitting GitHub
  --pinned              Use fallback pinned revisions from Package.swift (sets HEYLOOK_LATEST_SOURCE=0)
  --with-coreai         Enable optional apple/coreai-models (CoreAILM + CoreAISpeech)
  --prefix <dir>        Install directory for 'install' CLI + Metal bundles (default: \$HEYLOOK_INSTALL_DIR or ~/.heylook/bin)
  --install-app         Install HeylookWorkbench.app into <HOME>/Applications during 'install' (default)
  --no-app, --cli-only  Skip copying HeylookWorkbench.app into <HOME>/Applications during 'install'
  --app-dir <dir>       Copy HeylookWorkbench.app into <dir> during 'install'
  --release             Use Release configuration (default for 'install')
  --debug               Use Debug configuration (default for 'build'/'test'/'cli'/'app')
EOF
}

# Parse leading flags before ACTION (and flags for build/test/install).
while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help)
      if [[ -z "${ACTION}" || "${ACTION}" == "build" || "${ACTION}" == "test" || "${ACTION}" == "install" ]]; then
        print_usage
        exit 0
      fi
      PASSTHROUGH_ARGS+=("$1")
      shift
      ;;
    --latest-source|--from-source|--pull)
      export HEYLOOK_LATEST_SOURCE=1
      unset HEYLOOK_PINNED_PACKAGES || true
      PULL_LATEST=1
      FORCE_REBUILD=1
      shift
      ;;
    --no-pull)
      PULL_LATEST=0
      shift
      ;;
    --pinned)
      export HEYLOOK_LATEST_SOURCE=0
      export HEYLOOK_PINNED_PACKAGES=1
      PULL_LATEST=0
      FORCE_REBUILD=1
      shift
      ;;
    --with-coreai)
      export HEYLOOK_ENABLE_COREAI=1
      FORCE_REBUILD=1
      shift
      ;;
    --prefix)
      if [[ $# -lt 2 ]]; then
        echo "error: --prefix requires a directory argument" >&2
        exit 1
      fi
      INSTALL_PREFIX="$2"
      shift 2
      ;;
    --install-app)
      INSTALL_APP=1
      INSTALL_APP_DIR="${INSTALL_APP_DIR:-${HOME}/${APPS_SUBDIR}}"
      shift
      ;;
    --no-app|--cli-only)
      INSTALL_APP=0
      shift
      ;;
    --app-dir)
      if [[ $# -lt 2 ]]; then
        echo "error: --app-dir requires a directory argument" >&2
        exit 1
      fi
      INSTALL_APP=1
      INSTALL_APP_DIR="$2"
      shift 2
      ;;
    --release)
      BUILD_CONFIG="Release"
      shift
      ;;
    --debug)
      BUILD_CONFIG="Debug"
      shift
      ;;
    *)
      if [[ -z "${ACTION}" ]]; then
        ACTION="$1"
        shift
        if [[ "${ACTION}" == "cli" || "${ACTION}" == "app" ]]; then
          PASSTHROUGH_ARGS+=("$@")
          break
        fi
      else
        PASSTHROUGH_ARGS+=("$1")
        shift
      fi
      ;;
  esac
done

ACTION="${ACTION:-build}"
if [[ -z "${BUILD_CONFIG}" ]]; then
  if [[ "${ACTION}" == "install" ]]; then
    BUILD_CONFIG="Release"
  else
    BUILD_CONFIG="Debug"
  fi
fi

cd "${REPO_ROOT}"

refresh_latest_source_packages() {
  local resolved="${REPO_ROOT}/Package.resolved"
  local backup=""
  if [[ "${HEYLOOK_LATEST_SOURCE}" == "1" && "${PULL_LATEST}" == "1" ]]; then
    echo "==> [source] Pulling latest upstream 'main' commits from GitHub (HEYLOOK_LATEST_SOURCE=1)..." >&2
    if [[ -f "${resolved}" ]]; then
      backup="$(mktemp -t heylook-package-resolved.XXXXXX)"
      cp "${resolved}" "${backup}"
    fi
    rm -f "${resolved}"
    if ! xcrun swift package --package-path "${REPO_ROOT}" update >&2; then
      if [[ -n "${backup}" && -f "${backup}" ]]; then
        mv -f "${backup}" "${resolved}"
        echo "==> [source] Restored previous Package.resolved after update failure." >&2
      fi
      return 1
    fi
    [[ -n "${backup}" ]] && rm -f "${backup}"
  elif [[ "${HEYLOOK_LATEST_SOURCE}" == "0" && -f "${resolved}" ]]; then
    if grep -q '"branch" : "main"' "${resolved}" 2>/dev/null; then
      echo "==> [pinned] Resetting branch-tracked Package.resolved to pinned revisions..." >&2
      backup="$(mktemp -t heylook-package-resolved.XXXXXX)"
      cp "${resolved}" "${backup}"
      rm -f "${resolved}"
      if ! xcrun swift package --package-path "${REPO_ROOT}" resolve >&2; then
        mv -f "${backup}" "${resolved}"
        echo "==> [pinned] Restored previous Package.resolved after resolve failure." >&2
        return 1
      fi
      rm -f "${backup}"
    fi
  fi
}

# The package has a test target, so Xcode's auto-generated schemes compile every
# target (dependencies too) with code coverage even for a plain `xcodebuild build`:
# the binaries carry LLVM profiling counters and write default.profraw into their
# working directory on exit. `-enableCodeCoverage NO` is refused outside `test` and
# CLANG_ENABLE_CODE_COVERAGE=NO has no effect; CLANG_COVERAGE_MAPPING=NO is the
# switch. The test action keeps coverage. To build instrumented on purpose, pass
# CLANG_COVERAGE_MAPPING=YES (a later setting wins), which also skips the check.
NO_COVERAGE=(CLANG_COVERAGE_MAPPING=NO)

coverage_requested() {
  local arg
  for arg in "$@"; do
    [[ "${arg}" == "CLANG_COVERAGE_MAPPING=YES" ]] && return 0
  done
  return 1
}

# LLVM profiling/coverage section names in a binary; empty when it is clean or missing.
instrumentation_sections() {
  otool -l "$1" 2>/dev/null | awk '/sectname __llvm_(prf|cov)/ {print $2}' | sort -u | tr '\n' ' ' || true
}

require_not_instrumented() {
  local bin sections
  for bin in "$@"; do
    [[ -x "${bin}" ]] || continue
    sections="$(instrumentation_sections "${bin}")"
    if [[ -n "${sections}" ]]; then
      echo "error: ${bin} carries coverage instrumentation (${sections% })." >&2
      echo "       Xcode turned coverage on despite CLANG_COVERAGE_MAPPING=NO; see NO_COVERAGE in this script." >&2
      exit 1
    fi
  done
}

find_products_dir() {
  local cfg="${1:-${BUILD_CONFIG}}"
  local dir
  dir="$(ls -td "${HOME}"/Library/Developer/Xcode/DerivedData/heylookitsanllm-macos-*/Build/Products/"${cfg}" 2>/dev/null | head -n 1 || true)"
  if [[ -z "${dir}" || ! -d "${dir}" ]]; then
    dir="$(xcodebuild -scheme heylook-app -configuration "${cfg}" -destination 'platform=macOS,arch=arm64' -skipPackagePluginValidation -skipMacroValidation -showBuildSettings 2>/dev/null \
      | awk -F' = ' '/^[[:space:]]*BUILT_PRODUCTS_DIR = / {print $2; exit}' || true)"
  fi
  if [[ -z "${dir}" || ! -d "${dir}" ]]; then
    dir="${REPO_ROOT}/.build/out/Products/${cfg}"
  fi
  echo "${dir}"
}

needs_build() {
  local bin="$1"
  if [[ "${FORCE_REBUILD}" -eq 1 ]]; then
    return 0
  fi
  if [[ -z "${bin}" || ! -x "${bin}" ]]; then
    return 0
  fi
  if [[ -n "$(find "${REPO_ROOT}/Sources" "${REPO_ROOT}/Package.swift" -newer "${bin}" -print -quit 2>/dev/null)" ]]; then
    return 0
  fi
  return 1
}

resolve_codesign_identity() {
  if [[ -n "${HEYLOOK_CODESIGN_IDENTITY:-}" ]]; then
    echo "${HEYLOOK_CODESIGN_IDENTITY}"
    return 0
  fi
  local dev_hash
  dev_hash="$(security find-identity -v -p codesigning 2>/dev/null \
    | awk '/"Apple Development:/ {print $2; exit}' || true)"
  if [[ "${dev_hash}" =~ ^[0-9A-Fa-f]{40}$ ]]; then
    echo "${dev_hash}"
    return 0
  fi
  echo "-"
}

assemble_app_bundle() {
  local products_dir="$1"
  local app_dir="${products_dir}/HeylookWorkbench.app"
  mkdir -p "${app_dir}/Contents/MacOS" "${app_dir}/Contents/Resources"
  cp -f "${products_dir}/heylook-app" "${app_dir}/Contents/MacOS/heylook-app"
  chmod +x "${app_dir}/Contents/MacOS/heylook-app"

  for bundle in "${products_dir}"/*.bundle; do
    if [[ -d "${bundle}" ]]; then
      local bname
      bname="$(basename "${bundle}")"
      rm -rf "${app_dir}/Contents/Resources/${bname}" "${app_dir}/Contents/MacOS/${bname}"
      cp -R "${bundle}" "${app_dir}/Contents/Resources/${bname}"
      ln -s "../Resources/${bname}" "${app_dir}/Contents/MacOS/${bname}"
    fi
  done

  cat > "${app_dir}/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDevelopmentRegion</key>
    <string>en</string>
    <key>CFBundleExecutable</key>
    <string>heylook-app</string>
    <key>CFBundleIdentifier</key>
    <string>com.heylook.workbench</string>
    <key>CFBundleInfoDictionaryVersion</key>
    <string>6.0</string>
    <key>CFBundleName</key>
    <string>Heylook Workbench</string>
    <key>CFBundleDisplayName</key>
    <string>Heylook Workbench</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>1.0</string>
    <key>CFBundleVersion</key>
    <string>1</string>
    <key>LSMinimumSystemVersion</key>
    <string>27.2</string>
    <key>NSHighResolutionCapable</key>
    <true/>
    <key>NSPrincipalClass</key>
    <string>NSApplication</string>
    <key>NSMicrophoneUsageDescription</key>
    <string>Heylook Workbench uses the microphone for 16 kHz ANE voice prompt transcription.</string>
    <key>NSSpeechRecognitionUsageDescription</key>
    <string>Heylook Workbench transcribes voice prompts locally on the Apple Neural Engine.</string>
    <key>NSDesktopFolderUsageDescription</key>
    <string>Heylook Workbench reads Desktop folders you select for local model checkpoints, chat attachments, and multimodal indexing.</string>
    <key>NSDocumentsFolderUsageDescription</key>
    <string>Heylook Workbench reads Documents folders you select for local model checkpoints, chat attachments, and multimodal indexing.</string>
    <key>NSDownloadsFolderUsageDescription</key>
    <string>Heylook Workbench reads downloaded model checkpoints and media files you choose to inspect or index.</string>
    <key>NSRemovableVolumesUsageDescription</key>
    <string>Heylook Workbench reads external drives you select for local model checkpoints and multimodal indexing.</string>
    <key>NSNetworkVolumesUsageDescription</key>
    <string>Heylook Workbench reads network volumes you select for local model checkpoints and multimodal indexing.</string>
    <key>NSLocalNetworkUsageDescription</key>
    <string>Heylook Workbench discovers and serves _heylook._tcp inference peers on your local network.</string>
    <key>NSBonjourServices</key>
    <array>
        <string>_heylook._tcp</string>
    </array>
</dict>
</plist>
PLIST

  local sign_identity
  sign_identity="$(resolve_codesign_identity)"
  if [[ "${sign_identity}" != "-" ]]; then
    echo "    Signing ${app_dir} with Apple Development identity (${sign_identity:0:8}...)..." >&2
    if ! codesign --force --deep --sign "${sign_identity}" "${app_dir}" >&2; then
      echo "    [warn] Apple Development signing failed; falling back to ad-hoc (-)." >&2
      codesign --force --deep --sign - "${app_dir}" >&2 || true
    fi
  else
    echo "    [info] No valid Apple Development identity found; signing ${app_dir} ad-hoc (-)." >&2
    codesign --force --deep --sign - "${app_dir}" >&2 || true
  fi
  echo "${app_dir}"
}

stage_and_install_cli() {
  local products_dir="$1"
  local dest_dir="$2"
  local stage_dir="${REPO_ROOT}/.build/native/bin"

  if [[ ! -x "${products_dir}/heylook-cli" ]]; then
    echo "error: expected built binary at ${products_dir}/heylook-cli" >&2
    exit 1
  fi

  for target_dir in "${stage_dir}" "${dest_dir}"; do
    [[ -z "${target_dir}" ]] && continue
    mkdir -p "${target_dir}"
    cp -f "${products_dir}/heylook-cli" "${target_dir}/heylook-cli"
    chmod +x "${target_dir}/heylook-cli"
    for bundle in "${products_dir}"/*.bundle; do
      if [[ -d "${bundle}" ]]; then
        local bname
        bname="$(basename "${bundle}")"
        rm -rf "${target_dir}/${bname}"
        cp -R "${bundle}" "${target_dir}/${bname}"
      fi
    done
    codesign --force --sign - "${target_dir}/heylook-cli" >/dev/null 2>&1 || true
  done

  local mode="pinned"
  [[ "${HEYLOOK_LATEST_SOURCE}" == "1" ]] && mode="latest-source"
  local xcode_ver sdk_ver built_at
  xcode_ver="$(xcodebuild -version 2>/dev/null | tr '\n' ' ' | sed 's/[[:space:]]*$//' || echo "unknown")"
  sdk_ver="$(xcodebuild -version -sdk macosx SDKVersion 2>/dev/null || echo "unknown")"
  built_at="$(date -u +"%Y-%m-%dT%H:%M:%SZ")"

  python3 - "${dest_dir}/heylook-build.json" "${REPO_ROOT}/Package.resolved" "${mode}" "${BUILD_CONFIG}" "${xcode_ver}" "${sdk_ver}" "${built_at}" "${HEYLOOK_ENABLE_COREAI}" <<'PY'
import json, pathlib, sys
out_path = pathlib.Path(sys.argv[1])
resolved_path = pathlib.Path(sys.argv[2])
pins = {}
if resolved_path.is_file():
    try:
        data = json.loads(resolved_path.read_text(encoding="utf-8"))
        for pin in data.get("pins", []):
            ident = pin.get("identity")
            state = pin.get("state") or {}
            if ident:
                pins[ident] = {
                    "revision": state.get("revision"),
                    "version": state.get("version"),
                    "branch": state.get("branch"),
                }
    except Exception:
        pass
manifest = {
    "source_mode": sys.argv[3],
    "configuration": sys.argv[4],
    "xcode": sys.argv[5],
    "sdk": sys.argv[6],
    "built_at": sys.argv[7],
    "coreai_enabled": sys.argv[8] == "1",
    "resolved_packages": pins,
}
out_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
PY
  cp -f "${dest_dir}/heylook-build.json" "${stage_dir}/heylook-build.json" 2>/dev/null || true
}

case "${ACTION}" in
  build)
    refresh_latest_source_packages
    xcodebuild build \
      -scheme heylook-app \
      -configuration "${BUILD_CONFIG}" \
      -destination 'platform=macOS,arch=arm64' \
      -skipPackagePluginValidation \
      -skipMacroValidation \
      "${NO_COVERAGE[@]}" \
      "${PASSTHROUGH_ARGS[@]+"${PASSTHROUGH_ARGS[@]}"}"
    xcodebuild build \
      -scheme heylook-cli \
      -configuration "${BUILD_CONFIG}" \
      -destination 'platform=macOS,arch=arm64' \
      -skipPackagePluginValidation \
      -skipMacroValidation \
      "${NO_COVERAGE[@]}" \
      "${PASSTHROUGH_ARGS[@]+"${PASSTHROUGH_ARGS[@]}"}"
    PRODUCTS_DIR="$(find_products_dir "${BUILD_CONFIG}")"
    if ! coverage_requested "${PASSTHROUGH_ARGS[@]+"${PASSTHROUGH_ARGS[@]}"}"; then
      require_not_instrumented "${PRODUCTS_DIR}/heylook-app" "${PRODUCTS_DIR}/heylook-cli"
    fi
    if [[ -x "${PRODUCTS_DIR}/heylook-app" ]]; then
      assemble_app_bundle "${PRODUCTS_DIR}" >/dev/null
    fi
    ;;
  install)
    refresh_latest_source_packages
    xcodebuild build \
      -scheme heylook-app \
      -configuration "${BUILD_CONFIG}" \
      -destination 'platform=macOS,arch=arm64' \
      -skipPackagePluginValidation \
      -skipMacroValidation \
      "${NO_COVERAGE[@]}" \
      "${PASSTHROUGH_ARGS[@]+"${PASSTHROUGH_ARGS[@]}"}"
    xcodebuild build \
      -scheme heylook-cli \
      -configuration "${BUILD_CONFIG}" \
      -destination 'platform=macOS,arch=arm64' \
      -skipPackagePluginValidation \
      -skipMacroValidation \
      "${NO_COVERAGE[@]}" \
      "${PASSTHROUGH_ARGS[@]+"${PASSTHROUGH_ARGS[@]}"}"
    PRODUCTS_DIR="$(find_products_dir "${BUILD_CONFIG}")"
    if ! coverage_requested "${PASSTHROUGH_ARGS[@]+"${PASSTHROUGH_ARGS[@]}"}"; then
      require_not_instrumented "${PRODUCTS_DIR}/heylook-app" "${PRODUCTS_DIR}/heylook-cli"
    fi
    stage_and_install_cli "${PRODUCTS_DIR}" "${INSTALL_PREFIX}"
    APP_BUNDLE="$(assemble_app_bundle "${PRODUCTS_DIR}")"
    if [[ "${INSTALL_APP}" -eq 1 && -n "${INSTALL_APP_DIR}" ]]; then
      mkdir -p "${INSTALL_APP_DIR}"
      rm -rf "${INSTALL_APP_DIR}/HeylookWorkbench.app"
      cp -R "${APP_BUNDLE}" "${INSTALL_APP_DIR}/HeylookWorkbench.app"
      echo "    Installed app  : ${INSTALL_APP_DIR}/HeylookWorkbench.app" >&2
    fi
    echo "    Staged CLI     : ${REPO_ROOT}/.build/native/bin/heylook-cli" >&2
    echo "    Installed CLI  : ${INSTALL_PREFIX}/heylook-cli" >&2
    echo "    Build manifest : ${INSTALL_PREFIX}/heylook-build.json" >&2
    ;;
  test)
    refresh_latest_source_packages
    xcodebuild test \
      -scheme heylookitsanllm-macos-Package \
      -configuration "${BUILD_CONFIG}" \
      -destination 'platform=macOS,arch=arm64' \
      -only-testing:HeylookTests \
      -skipPackagePluginValidation \
      -skipMacroValidation \
      "${PASSTHROUGH_ARGS[@]+"${PASSTHROUGH_ARGS[@]}"}"
    ;;
  cli)
    PRODUCTS_DIR="$(find_products_dir "${BUILD_CONFIG}")"
    if needs_build "${PRODUCTS_DIR}/heylook-cli" || [[ -n "$(instrumentation_sections "${PRODUCTS_DIR}/heylook-cli")" ]]; then
      refresh_latest_source_packages
      xcodebuild build -scheme heylook-cli -configuration "${BUILD_CONFIG}" -destination 'platform=macOS,arch=arm64' -skipPackagePluginValidation -skipMacroValidation "${NO_COVERAGE[@]}"
      PRODUCTS_DIR="$(find_products_dir "${BUILD_CONFIG}")"
      require_not_instrumented "${PRODUCTS_DIR}/heylook-cli"
    fi
    exec "${PRODUCTS_DIR}/heylook-cli" "${PASSTHROUGH_ARGS[@]+"${PASSTHROUGH_ARGS[@]}"}"
    ;;
  app)
    PRODUCTS_DIR="$(find_products_dir "${BUILD_CONFIG}")"
    if needs_build "${PRODUCTS_DIR}/heylook-app"; then
      refresh_latest_source_packages
      xcodebuild build -scheme heylook-app -configuration "${BUILD_CONFIG}" -destination 'platform=macOS,arch=arm64' -skipPackagePluginValidation -skipMacroValidation "${NO_COVERAGE[@]}"
      PRODUCTS_DIR="$(find_products_dir "${BUILD_CONFIG}")"
    fi
    APP_BUNDLE="$(assemble_app_bundle "${PRODUCTS_DIR}")"
    exec "${APP_BUNDLE}/Contents/MacOS/heylook-app" "${PASSTHROUGH_ARGS[@]+"${PASSTHROUGH_ARGS[@]}"}"
    ;;
  *)
    print_usage
    exit 1
    ;;
esac
