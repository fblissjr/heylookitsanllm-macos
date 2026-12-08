#!/usr/bin/env bash
set -euo pipefail

# Build heylook-cli with native MLX, then run the live smoke probes
# (scripts/live_smoke.py) against real checkpoints on this machine.
#
# Usage:
#   ./scripts/live_smoke.sh [--build swiftpm|xcode|none] [probe options...]
#
# Build modes:
#   swiftpm (default)  swift build --product heylook-cli with HEYLOOK_ENABLE_NATIVE_MLX=1
#   xcode              ./scripts/build_native.sh build (xcodebuild + Metal shaders)
#   none               reuse an existing binary (HEYLOOK_SMOKE_BIN, else the SwiftPM one)
#
# Everything after the build flag is passed to live_smoke.py; see
#   ./scripts/live_smoke.sh --build none --help

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_MODE="${HEYLOOK_SMOKE_BUILD:-swiftpm}"
PROBE_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --build)
      BUILD_MODE="${2:?--build needs swiftpm, xcode or none}"
      shift 2
      ;;
    --build=*)
      BUILD_MODE="${1#--build=}"
      shift
      ;;
    *)
      PROBE_ARGS+=("$1")
      shift
      ;;
  esac
done

cd "${REPO_ROOT}"

export HEYLOOK_ENABLE_NATIVE_MLX=1
export HEYLOOK_ENABLE_COREAI="${HEYLOOK_ENABLE_COREAI:-0}"

swiftpm_bin() {
  echo "$(swift build --show-bin-path)/heylook-cli"
}

xcode_bin() {
  local dir
  dir="$(ls -td "${HOME}"/Library/Developer/Xcode/DerivedData/heylookitsanllm-macos-*/Build/Products/Debug 2>/dev/null | head -n 1 || true)"
  echo "${dir}/heylook-cli"
}

case "${BUILD_MODE}" in
  swiftpm)
    echo "==> swift build --product heylook-cli (native MLX on)" >&2
    swift build --product heylook-cli >&2
    BIN="$(swiftpm_bin)"
    ;;
  xcode)
    echo "==> ./scripts/build_native.sh build" >&2
    "${REPO_ROOT}/scripts/build_native.sh" build >&2
    BIN="$(xcode_bin)"
    ;;
  none)
    BIN="${HEYLOOK_SMOKE_BIN:-$(swiftpm_bin)}"
    ;;
  *)
    echo "Unknown --build mode '${BUILD_MODE}' (expected swiftpm, xcode or none)" >&2
    exit 2
    ;;
esac

if [[ ! -x "${BIN}" ]]; then
  echo "heylook-cli not found at ${BIN}. Build first, or set HEYLOOK_SMOKE_BIN." >&2
  exit 2
fi

# MLX aborts inside C++ when the Metal shader bundle is not beside the binary.
# Fail here with a readable message instead.
if [[ -z "$(find "$(dirname "${BIN}")" -maxdepth 4 -name 'default.metallib' -path '*Cmlx*' -print -quit 2>/dev/null)" ]]; then
  echo "No mlx-swift_Cmlx.bundle/default.metallib beside ${BIN}." >&2
  echo "MLX cannot start without it. Rebuild with --build swiftpm or --build xcode." >&2
  exit 2
fi

exec uv run --no-project "${REPO_ROOT}/scripts/live_smoke.py" --bin "${BIN}" ${PROBE_ARGS[@]+"${PROBE_ARGS[@]}"}
