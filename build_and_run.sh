#!/usr/bin/env bash
# ═══════════════════════════════════════════════════════════════════
# build_and_run.sh
#
# Cross-compiles SimpleMNNTest for Android, pushes artefacts to a
# connected device via ADB, and executes the binary.
#
# Usage:
#   ./build_and_run.sh                         # first available device
#   ./build_and_run.sh -s <serial>             # target a specific device
#   ./build_and_run.sh -s <serial> -m model.mnn -f 20
#
# Prerequisites:
#   • ANDROID_NDK  – path to the Android NDK (auto-detected from
#                    ANDROID_HOME / ANDROID_SDK_ROOT if unset).
#   • cmake, git, adb on $PATH.
# ═══════════════════════════════════════════════════════════════════
set -euo pipefail

# ── Defaults ────────────────────────────────────────────────────────
DEVICE_SERIAL=""
MODEL_FILE="model.mnn"
NUM_FRAMES=10
ANDROID_ABI="arm64-v8a"
ANDROID_API=28
BUILD_TYPE="Release"
DEVICE_DIR="/data/local/tmp/simple_mnn_test"

# ── Parse arguments ────────────────────────────────────────────────
while [[ $# -gt 0 ]]; do
    case "$1" in
        -s|--serial)  DEVICE_SERIAL="$2"; shift 2 ;;
        -m|--model)   MODEL_FILE="$2";    shift 2 ;;
        -f|--frames)  NUM_FRAMES="$2";    shift 2 ;;
        -a|--abi)     ANDROID_ABI="$2";   shift 2 ;;
        -l|--api)     ANDROID_API="$2";   shift 2 ;;
        -h|--help)
            echo "Usage: $0 [-s serial] [-m model.mnn] [-f frames] [-a abi] [-l api-level]"
            exit 0
            ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

# Convenience wrapper: inject -s <serial> when provided.
ADB_CMD="adb"
[[ -n "$DEVICE_SERIAL" ]] && ADB_CMD="adb -s $DEVICE_SERIAL"

# ── Locate the Android NDK ─────────────────────────────────────────
if [[ -z "${ANDROID_NDK:-}" ]]; then
    for base in "${ANDROID_HOME:-}" "${ANDROID_SDK_ROOT:-}"; do
        if [[ -d "${base}/ndk" ]]; then
            # Pick the highest installed NDK version.
            ANDROID_NDK="$(ls -1d "${base}/ndk/"* 2>/dev/null | sort -V | tail -1)"
            break
        fi
    done
fi

if [[ -z "${ANDROID_NDK:-}" || ! -d "${ANDROID_NDK}" ]]; then
    echo "ERROR: Cannot locate the Android NDK."
    echo "       Set ANDROID_NDK, ANDROID_HOME, or ANDROID_SDK_ROOT."
    exit 1
fi

echo "Using NDK: ${ANDROID_NDK}"

CMAKE_TOOLCHAIN="${ANDROID_NDK}/build/cmake/android.toolchain.cmake"
if [[ ! -f "$CMAKE_TOOLCHAIN" ]]; then
    echo "ERROR: CMake toolchain not found at ${CMAKE_TOOLCHAIN}"
    exit 1
fi

# ── Project paths ───────────────────────────────────────────────────
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
SRC_DIR="$SCRIPT_DIR"
BUILD_DIR="${SRC_DIR}/build_android_${ANDROID_ABI}"
MNN_SUBMODULE="${SRC_DIR}/third_party/MNN"

# ── Step 1: Set up MNN submodule at tag 3.3.0 ──────────────────────
echo "──────────────────────────────────────────────────────────"
echo "Step 1 · Initialising MNN submodule (tag 3.3.0) …"
echo "──────────────────────────────────────────────────────────"

# Initialise a Git repo if needed (for submodule support).
if [[ ! -d "${SRC_DIR}/.git" ]]; then
    git -C "$SRC_DIR" init
fi

if [[ ! -d "${MNN_SUBMODULE}/.git" ]]; then
    mkdir -p "${SRC_DIR}/third_party"
    git -C "$SRC_DIR" submodule add --force \
        https://github.com/alibaba/MNN.git third_party/MNN || true
fi

git -C "$SRC_DIR" submodule update --init --recursive -- third_party/MNN

# Checkout release tag 3.3.0
(
    cd "$MNN_SUBMODULE"
    git fetch --tags
    git checkout tags/3.3.0 -B release-3.3.0 2>/dev/null || \
        git checkout tags/3.3.0
)

echo "MNN submodule ready at $(git -C "$MNN_SUBMODULE" describe --tags 2>/dev/null || echo 'unknown')"

# ── Step 2: Cross-compile for Android ──────────────────────────────
echo ""
echo "──────────────────────────────────────────────────────────"
echo "Step 2 · Building for ${ANDROID_ABI} (API ${ANDROID_API}) …"
echo "──────────────────────────────────────────────────────────"

cmake -S "$SRC_DIR" -B "$BUILD_DIR" \
    -DCMAKE_TOOLCHAIN_FILE="$CMAKE_TOOLCHAIN" \
    -DANDROID_ABI="$ANDROID_ABI" \
    -DANDROID_NATIVE_API_LEVEL="$ANDROID_API" \
    -DCMAKE_BUILD_TYPE="$BUILD_TYPE" \
    -DANDROID_STL=c++_shared

cmake --build "$BUILD_DIR" --parallel "$(nproc 2>/dev/null || sysctl -n hw.ncpu)"

echo "Build complete."

# ── Step 3: Push artefacts to the device ───────────────────────────
echo ""
echo "──────────────────────────────────────────────────────────"
echo "Step 3 · Pushing to device (${DEVICE_DIR}) …"
echo "──────────────────────────────────────────────────────────"

$ADB_CMD shell "mkdir -p ${DEVICE_DIR}"

# Executable
$ADB_CMD push "${BUILD_DIR}/simple_mnn_test" "${DEVICE_DIR}/"
$ADB_CMD shell "chmod 755 ${DEVICE_DIR}/simple_mnn_test"

# MNN shared library
MNN_SO="$(find "${BUILD_DIR}" -name 'libMNN.so' -print -quit)"
if [[ -n "$MNN_SO" ]]; then
    $ADB_CMD push "$MNN_SO" "${DEVICE_DIR}/"
fi

# ENN shared library (if present locally)
ENN_SO="${SRC_DIR}/third_party/enn/lib/libENN.so"
if [[ -f "$ENN_SO" ]]; then
    $ADB_CMD push "$ENN_SO" "${DEVICE_DIR}/"
fi

# Model file
if [[ -f "${SRC_DIR}/${MODEL_FILE}" ]]; then
    $ADB_CMD push "${SRC_DIR}/${MODEL_FILE}" "${DEVICE_DIR}/"
elif [[ -f "${MODEL_FILE}" ]]; then
    $ADB_CMD push "${MODEL_FILE}" "${DEVICE_DIR}/"
else
    echo "WARNING: Model file '${MODEL_FILE}' not found – skipping push."
    echo "         Push it manually before running."
fi

# libc++_shared.so (required by c++_shared STL)
LIBCXX="${ANDROID_NDK}/toolchains/llvm/prebuilt/*/sysroot/usr/lib/aarch64-linux-android/libc++_shared.so"
LIBCXX_RESOLVED="$(ls $LIBCXX 2>/dev/null | head -1)"
if [[ -n "$LIBCXX_RESOLVED" ]]; then
    $ADB_CMD push "$LIBCXX_RESOLVED" "${DEVICE_DIR}/"
fi

echo "Push complete."

# ── Step 4: Execute on device ──────────────────────────────────────
echo ""
echo "──────────────────────────────────────────────────────────"
echo "Step 4 · Running on device …"
echo "──────────────────────────────────────────────────────────"
echo ""

$ADB_CMD shell "cd ${DEVICE_DIR} && \
    export LD_LIBRARY_PATH=${DEVICE_DIR}:\${LD_LIBRARY_PATH:-} && \
    ./simple_mnn_test ${MODEL_FILE} ${NUM_FRAMES}"

echo ""
echo "Done."
