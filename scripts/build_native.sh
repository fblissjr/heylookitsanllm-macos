#!/usr/bin/env bash
set -euo pipefail

# Build, test, or run heylookitsanllm-macos with remote SwiftPM native packages enabled
# (mlx-swift, mlx-swift-lm, swift-transformers / swift-jinja, optional coreai-models) and Xcode Metal shader compilation.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ACTION="${1:-build}"
shift || true

export HEYLOOK_ENABLE_NATIVE_MLX="${HEYLOOK_ENABLE_NATIVE_MLX:-1}"
export HEYLOOK_ENABLE_COREAI="${HEYLOOK_ENABLE_COREAI:-0}"

cd "${REPO_ROOT}"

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
  local dir
  dir="$(ls -td "${HOME}"/Library/Developer/Xcode/DerivedData/heylookitsanllm-macos-*/Build/Products/Debug 2>/dev/null | head -n 1 || true)"
  if [[ -z "${dir}" || ! -d "${dir}" ]]; then
    dir="$(xcodebuild -scheme heylook-app -destination 'platform=macOS,arch=arm64' -skipPackagePluginValidation -skipMacroValidation -showBuildSettings 2>/dev/null \
      | awk -F' = ' '/^[[:space:]]*BUILT_PRODUCTS_DIR = / {print $2; exit}' || true)"
  fi
  if [[ -z "${dir}" || ! -d "${dir}" ]]; then
    dir="${REPO_ROOT}/.build/out/Products/Debug"
  fi
  echo "${dir}"
}

needs_build() {
  local bin="$1"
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

case "${ACTION}" in
  build)
    xcodebuild build \
      -scheme heylook-app \
      -destination 'platform=macOS,arch=arm64' \
      -skipPackagePluginValidation \
      -skipMacroValidation \
      "${NO_COVERAGE[@]}" \
      "$@"
    xcodebuild build \
      -scheme heylook-cli \
      -destination 'platform=macOS,arch=arm64' \
      -skipPackagePluginValidation \
      -skipMacroValidation \
      "${NO_COVERAGE[@]}" \
      "$@"
    PRODUCTS_DIR="$(find_products_dir)"
    if ! coverage_requested "$@"; then
      require_not_instrumented "${PRODUCTS_DIR}/heylook-app" "${PRODUCTS_DIR}/heylook-cli"
    fi
    if [[ -x "${PRODUCTS_DIR}/heylook-app" ]]; then
      assemble_app_bundle "${PRODUCTS_DIR}" >/dev/null
    fi
    ;;
  test)
    xcodebuild test \
      -scheme heylookitsanllm-macos-Package \
      -destination 'platform=macOS,arch=arm64' \
      -only-testing:HeylookTests \
      -skipPackagePluginValidation \
      -skipMacroValidation \
      "$@"
    ;;
  cli)
    PRODUCTS_DIR="$(find_products_dir)"
    if needs_build "${PRODUCTS_DIR}/heylook-cli" || [[ -n "$(instrumentation_sections "${PRODUCTS_DIR}/heylook-cli")" ]]; then
      xcodebuild build -scheme heylook-cli -destination 'platform=macOS,arch=arm64' -skipPackagePluginValidation -skipMacroValidation "${NO_COVERAGE[@]}"
      PRODUCTS_DIR="$(find_products_dir)"
      require_not_instrumented "${PRODUCTS_DIR}/heylook-cli"
    fi
    exec "${PRODUCTS_DIR}/heylook-cli" "$@"
    ;;
  app)
    PRODUCTS_DIR="$(find_products_dir)"
    if needs_build "${PRODUCTS_DIR}/heylook-app"; then
      xcodebuild build -scheme heylook-app -destination 'platform=macOS,arch=arm64' -skipPackagePluginValidation -skipMacroValidation
      PRODUCTS_DIR="$(find_products_dir)"
    fi
    APP_BUNDLE="$(assemble_app_bundle "${PRODUCTS_DIR}")"
    exec "${APP_BUNDLE}/Contents/MacOS/heylook-app" "$@"
    ;;
  *)
    echo "Usage: $0 [build|test|cli <args...>|app]" >&2
    exit 1
    ;;
esac
