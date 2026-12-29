#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# build_audio.sh — Build Bare-Metal Pure-C11/ARM64-NEON Bilingual Offline Audio Engine
#
# Modes:
#   ./build_audio.sh cpu [--clean]          Host gcc CLI (q4-audio-host, q4-av-video-host) + unit tests (-Werror)
#   ./build_audio.sh android [--clean]      ARM64 Android API 31 standalone CLIs (q4-audio, q4-av-video, 16KB PT_LOAD)
#   ./build_audio.sh android-jni [--clean]  ARM64 Android API 31 16KB JNI (libharmony_audio_engine.so)
#   ./build_audio.sh av-video-jni [--clean] ARM64 Android API 31 16KB AV Video JNI (libharmony_av_video_engine.so)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
MODE="cpu"
CLEAN="${Q4_CLEAN:-0}"

for arg in "$@"; do
    case "${arg}" in
        --clean) CLEAN=1 ;;
        cpu|android|android-jni|av-video-jni) MODE="${arg}" ;;
        *)
            echo "Usage: $0 [cpu|android|android-jni|av-video-jni] [--clean]" >&2
            exit 2
            ;;
    esac
done

mkdir -p "${BUILD_DIR}"

CORE_SRCS=(
    "${SCRIPT_DIR}/q4_audio_loader.c"
    "${SCRIPT_DIR}/q4_audio_dsp.c"
    "${SCRIPT_DIR}/q4_audio_vad.c"
    "${SCRIPT_DIR}/q4_audio_pipeline.c"
    "${SCRIPT_DIR}/q4_asr_qwen3.c"
    "${SCRIPT_DIR}/q4_asr_cohere2.c"
    "${SCRIPT_DIR}/q4_tts_silma.c"
    "${SCRIPT_DIR}/q4_tts_audar.c"
    "${SCRIPT_DIR}/q4_tts_supertonic3.c"
    "${SCRIPT_DIR}/q4_ar_tts_ctrl.c"
    "${SCRIPT_DIR}/q4_eager_duplex.c"
)

AV_VIDEO_EXTRA_SRCS=(
    "${SCRIPT_DIR}/q4_av_ced_tiny.c"
    "${SCRIPT_DIR}/q4_av_campp.c"
    "${SCRIPT_DIR}/q4_av_diarize.c"
    "${SCRIPT_DIR}/q4_av_visual_asd.c"
)

AV_VIDEO_SRCS=(
    "${SCRIPT_DIR}/q4_audio_loader.c"
    "${SCRIPT_DIR}/q4_audio_dsp.c"
    "${AV_VIDEO_EXTRA_SRCS[@]}"
)

COMMON_FLAGS=(-std=c11 -Wall -Wextra -Werror "-I${SCRIPT_DIR}")
# Single-PD CDSP Hypervisor host coordinator (kept outside CORE_SRCS so standalone
# single-dir static/ASan scanners continue working with -Isrc_audio only).
HYP_HOST_SRC="${ROOT_DIR}/src/q4_cdsp_hypervisor_host.c"
HYP_HOST_INC=("-I${ROOT_DIR}/src" "-I${ROOT_DIR}/include" "-I${ROOT_DIR}/dsp")
ANDROID_API="${ANDROID_API:-31}"
# Base ARMv8.0-A for C TUs (zero SIGILL on base ARMv8.0 CPUs); audio_gemm_aarch64.S
# enables per-function .arch directives gated at runtime via AT_HWCAP/AT_HWCAP2.
ANDROID_MARCH="${ANDROID_MARCH:-armv8-a}"
# Default cortex-x4 (Clang 21 -mtune=oryon-1 leaks sdot/ldadd/ldapr into armv8-a C TUs).
ANDROID_MTUNE="${ANDROID_MTUNE:-cortex-x4}"
Q4_THINLTO="${Q4_THINLTO:-1}"
ANDROID_HARDEN=(-fstack-protector-strong -D_FORTIFY_SOURCE=2)
ANDROID_PERF_CFLAGS=("-mtune=${ANDROID_MTUNE}" -fvisibility=hidden -fno-math-errno -fno-trapping-math -mllvm -unroll-runtime=true)
ANDROID_LTO_CFLAGS=()
ANDROID_LTO_LDFLAGS=()
if [[ "${Q4_THINLTO}" == "1" ]]; then
    ANDROID_LTO_CFLAGS=(-flto=thin)
    ANDROID_LTO_LDFLAGS=(-flto=thin -Wl,-mllvm,-unroll-runtime=true)
fi

resolve_dsp_stub() {
    local sdk="$1"
    local gen_dir="${BUILD_DIR}/gen_idl"
    STUB_SRC=""
    STUB_INC=()
    STUB_DEF=()
    if [[ -f "${ROOT_DIR}/dsp/build/q4_dsp_stub.c" && -f "${ROOT_DIR}/dsp/build/q4_dsp.h" ]]; then
        STUB_SRC="${ROOT_DIR}/dsp/build/q4_dsp_stub.c"
        STUB_INC=("-I${ROOT_DIR}/dsp/build")
        STUB_DEF=(-DQ4_AUDIO_HAVE_DSP_STUB)
        return 0
    fi
    local qaic="${sdk}/ipc/fastrpc/qaic/bin/qaic"
    if [[ -x "${qaic}" && -f "${ROOT_DIR}/dsp/q4_dsp.idl" ]]; then
        mkdir -p "${gen_dir}"
        if [[ ! -f "${gen_dir}/q4_dsp_stub.c" || "${ROOT_DIR}/dsp/q4_dsp.idl" -nt "${gen_dir}/q4_dsp_stub.c" ]]; then
            "${qaic}" -mdll -o "${gen_dir}" \
                "-I${sdk}/incs" "-I${sdk}/incs/stddef" "-I${sdk}/ipc/fastrpc/incs" \
                "${ROOT_DIR}/dsp/q4_dsp.idl"
        fi
        if [[ -f "${gen_dir}/q4_dsp_stub.c" && -f "${gen_dir}/q4_dsp.h" ]]; then
            STUB_SRC="${gen_dir}/q4_dsp_stub.c"
            STUB_INC=("-I${gen_dir}")
            STUB_DEF=(-DQ4_AUDIO_HAVE_DSP_STUB)
            return 0
        fi
    fi
    return 0
}

case "${MODE}" in
    cpu)
        CC="${CC:-gcc}"
        OBJ_DIR="${BUILD_DIR}/obj_cpu"
        [[ "${CLEAN}" == "1" ]] && rm -rf "${OBJ_DIR}"
        mkdir -p "${OBJ_DIR}"
        CFLAGS=("${COMMON_FLAGS[@]}" -O2 -g)
        echo "[build_audio] Host CPU build (${CC}, -Wall -Wextra -Werror)"
        OBJS=()
        for s in "${CORE_SRCS[@]}"; do
            obj="${OBJ_DIR}/$(basename "${s}").o"
            "${CC}" "${CFLAGS[@]}" -c "${s}" -o "${obj}"
            OBJS+=("${obj}")
        done
        if [[ -f "${HYP_HOST_SRC}" ]]; then
            "${CC}" "${CFLAGS[@]}" "${HYP_HOST_INC[@]}" -c "${HYP_HOST_SRC}" \
                -o "${OBJ_DIR}/q4_cdsp_hypervisor_host.c.o"
            OBJS+=("${OBJ_DIR}/q4_cdsp_hypervisor_host.c.o")
        fi
        "${CC}" "${CFLAGS[@]}" -c "${SCRIPT_DIR}/q4_audio_cli.c" -o "${OBJ_DIR}/q4_audio_cli.c.o"
        "${CC}" "${CFLAGS[@]}" -c "${SCRIPT_DIR}/test_audio_unit.c" -o "${OBJ_DIR}/test_audio_unit.c.o"
        "${CC}" -O2 -g "${OBJS[@]}" "${OBJ_DIR}/q4_audio_cli.c.o" \
            -o "${BUILD_DIR}/q4-audio-host" -pthread -lm
        "${CC}" -O2 -g "${OBJS[@]}" "${OBJ_DIR}/test_audio_unit.c.o" \
            -o "${BUILD_DIR}/test_audio_unit" -pthread -lm
        for s in "${AV_VIDEO_EXTRA_SRCS[@]}"; do
            obj="${OBJ_DIR}/$(basename "${s}").o"
            "${CC}" "${CFLAGS[@]}" -c "${s}" -o "${obj}"
        done
        AV_OBJS=()
        for s in "${AV_VIDEO_SRCS[@]}"; do
            AV_OBJS+=("${OBJ_DIR}/$(basename "${s}").o")
        done
        "${CC}" "${CFLAGS[@]}" -c "${SCRIPT_DIR}/q4_av_video_cli.c" -o "${OBJ_DIR}/q4_av_video_cli.c.o"
        "${CC}" -O2 -g "${AV_OBJS[@]}" "${OBJ_DIR}/q4_av_video_cli.c.o" \
            -o "${BUILD_DIR}/q4-av-video-host" -pthread -lm
        if [[ -f "${ROOT_DIR}/tests/test_v42_voice_npu_and_tts_ctrl.c" && -f "${ROOT_DIR}/dsp/q4_audio_hmx.c" ]]; then
            "${CC}" "${CFLAGS[@]}" "${HYP_HOST_INC[@]}" -c "${ROOT_DIR}/dsp/q4_cdsp_hypervisor.c" \
                -o "${OBJ_DIR}/q4_cdsp_hypervisor.c.o"
            "${CC}" "${CFLAGS[@]}" "${HYP_HOST_INC[@]}" -c "${ROOT_DIR}/dsp/q4_audio_hmx.c" \
                -o "${OBJ_DIR}/q4_audio_hmx.c.o"
            "${CC}" "${CFLAGS[@]}" "${HYP_HOST_INC[@]}" -c "${ROOT_DIR}/tests/test_v42_voice_npu_and_tts_ctrl.c" \
                -o "${OBJ_DIR}/test_v42_voice_npu_and_tts_ctrl.c.o"
            "${CC}" -O2 -g "${OBJS[@]}" \
                "${OBJ_DIR}/q4_cdsp_hypervisor.c.o" \
                "${OBJ_DIR}/q4_audio_hmx.c.o" \
                "${OBJ_DIR}/test_v42_voice_npu_and_tts_ctrl.c.o" \
                -o "${BUILD_DIR}/test_v42_voice_npu_and_tts_ctrl" -pthread -lm
        fi
        if [[ -f "${ROOT_DIR}/tests/test_v41_av_video_pack.c" ]]; then
            "${CC}" "${CFLAGS[@]}" -c "${ROOT_DIR}/tests/test_v41_av_video_pack.c" \
                -o "${OBJ_DIR}/test_v41_av_video_pack.c.o"
            "${CC}" -O2 -g "${AV_OBJS[@]}" "${OBJ_DIR}/test_v41_av_video_pack.c.o" \
                -o "${BUILD_DIR}/test_v41_av_video_pack" -pthread -lm
            ls -lh "${BUILD_DIR}/q4-audio-host" "${BUILD_DIR}/test_audio_unit" \
                "${BUILD_DIR}/q4-av-video-host" "${BUILD_DIR}/test_v41_av_video_pack"
        else
            ls -lh "${BUILD_DIR}/q4-audio-host" "${BUILD_DIR}/test_audio_unit" \
                "${BUILD_DIR}/q4-av-video-host"
        fi
        ;;

    android)
        NDK="${ANDROID_NDK_ROOT:-/opt/android-ndk-r29}"
        SDK="${HEXAGON_SDK_ROOT:-/opt/hexagon/6.7.0.0}"
        CC="${NDK}/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android${ANDROID_API}-clang"
        RPC_INC=("-I${SDK}/incs" "-I${SDK}/incs/stddef" "-I${SDK}/ipc/fastrpc/incs")
        OBJ_DIR="${BUILD_DIR}/obj_android"
        [[ "${CLEAN}" == "1" ]] && rm -rf "${OBJ_DIR}"
        mkdir -p "${OBJ_DIR}"
        resolve_dsp_stub "${SDK}"
        CFLAGS=("${COMMON_FLAGS[@]}" -O3 -ffunction-sections -fdata-sections "-march=${ANDROID_MARCH}" "${ANDROID_PERF_CFLAGS[@]}" "${ANDROID_LTO_CFLAGS[@]}" "${ANDROID_HARDEN[@]}" -fPIE)
        HYP_CFLAGS=("${CFLAGS[@]}" "${HYP_HOST_INC[@]}" "${RPC_INC[@]}" "${STUB_INC[@]}" "${STUB_DEF[@]}" -DQ4_AUDIO_FASTRPC_DLOPEN)
        STUB_CFLAGS=(-std=c11 "${RPC_INC[@]}" "${STUB_INC[@]}" -O3 -ffunction-sections -fdata-sections "-march=${ANDROID_MARCH}" "${ANDROID_PERF_CFLAGS[@]}" "${ANDROID_LTO_CFLAGS[@]}" "${ANDROID_HARDEN[@]}" -fPIE -Wno-unused-parameter -Wno-incompatible-pointer-types)
        ASM_FLAGS=(-O3 "-march=${ANDROID_MARCH}" -fPIE -Wall -Wextra -Werror)
        echo "[build_audio] ARM64 Android API ${ANDROID_API} standalone CLI (q4-audio, mtune=${ANDROID_MTUNE}, thinlto=${Q4_THINLTO}, -Wall -Wextra -Werror, cdsp_stub=${STUB_SRC:+yes})"
        OBJS=()
        for s in "${CORE_SRCS[@]}" "${SCRIPT_DIR}/q4_audio_cli.c"; do
            obj="${OBJ_DIR}/$(basename "${s}").o"
            "${CC}" "${CFLAGS[@]}" -c "${s}" -o "${obj}"
            OBJS+=("${obj}")
        done
        if [[ -f "${HYP_HOST_SRC}" ]]; then
            "${CC}" "${HYP_CFLAGS[@]}" -c "${HYP_HOST_SRC}" -o "${OBJ_DIR}/q4_cdsp_hypervisor_host.c.o"
            OBJS+=("${OBJ_DIR}/q4_cdsp_hypervisor_host.c.o")
        fi
        if [[ -n "${STUB_SRC}" ]]; then
            "${CC}" "${STUB_CFLAGS[@]}" -c "${STUB_SRC}" -o "${OBJ_DIR}/q4_dsp_stub.c.o"
            OBJS+=("${OBJ_DIR}/q4_dsp_stub.c.o")
        fi
        if [[ -f "${SCRIPT_DIR}/asm/audio_gemm_aarch64.S" ]]; then
            "${CC}" "${ASM_FLAGS[@]}" -c "${SCRIPT_DIR}/asm/audio_gemm_aarch64.S" -o "${OBJ_DIR}/audio_gemm_aarch64.S.o"
            OBJS+=("${OBJ_DIR}/audio_gemm_aarch64.S.o")
        fi
        "${CC}" -O3 "-march=${ANDROID_MARCH}" "-mtune=${ANDROID_MTUNE}" "${ANDROID_LTO_LDFLAGS[@]}" -fstack-protector-strong -fPIE -pie \
            -Wl,-z,max-page-size=16384 -Wl,--gc-sections -Wl,--icf=safe -Wl,--pack-dyn-relocs=android+relr \
            "${OBJS[@]}" -lm -ldl -llog -o "${BUILD_DIR}/q4-audio.tmp.$$"
        "${NDK}/toolchains/llvm/prebuilt/linux-x86_64/bin/llvm-strip" -s "${BUILD_DIR}/q4-audio.tmp.$$" || true
        mv -f "${BUILD_DIR}/q4-audio.tmp.$$" "${BUILD_DIR}/q4-audio"
        for s in "${AV_VIDEO_EXTRA_SRCS[@]}"; do
            obj="${OBJ_DIR}/$(basename "${s}").o"
            "${CC}" "${CFLAGS[@]}" -c "${s}" -o "${obj}"
        done
        AV_OBJS=()
        for s in "${AV_VIDEO_SRCS[@]}"; do
            AV_OBJS+=("${OBJ_DIR}/$(basename "${s}").o")
        done
        "${CC}" "${CFLAGS[@]}" -c "${SCRIPT_DIR}/q4_av_video_cli.c" -o "${OBJ_DIR}/q4_av_video_cli.c.o"
        AV_OBJS+=("${OBJ_DIR}/q4_av_video_cli.c.o")
        if [[ -f "${OBJ_DIR}/audio_gemm_aarch64.S.o" ]]; then
            AV_OBJS+=("${OBJ_DIR}/audio_gemm_aarch64.S.o")
        fi
        "${CC}" -O3 "-march=${ANDROID_MARCH}" "-mtune=${ANDROID_MTUNE}" "${ANDROID_LTO_LDFLAGS[@]}" -fstack-protector-strong -fPIE -pie \
            -Wl,-z,max-page-size=16384 -Wl,--gc-sections -Wl,--icf=safe -Wl,--pack-dyn-relocs=android+relr \
            "${AV_OBJS[@]}" -lm -llog -o "${BUILD_DIR}/q4-av-video.tmp.$$"
        "${NDK}/toolchains/llvm/prebuilt/linux-x86_64/bin/llvm-strip" -s "${BUILD_DIR}/q4-av-video.tmp.$$" || true
        mv -f "${BUILD_DIR}/q4-av-video.tmp.$$" "${BUILD_DIR}/q4-av-video"
        ls -lh "${BUILD_DIR}/q4-audio" "${BUILD_DIR}/q4-av-video"
        ;;

    android-jni)
        NDK="${ANDROID_NDK_ROOT:-/opt/android-ndk-r29}"
        SDK="${HEXAGON_SDK_ROOT:-/opt/hexagon/6.7.0.0}"
        LLVM_BIN="${NDK}/toolchains/llvm/prebuilt/linux-x86_64/bin"
        CC="${LLVM_BIN}/aarch64-linux-android${ANDROID_API}-clang"
        LLVM_OBJCOPY="${LLVM_BIN}/llvm-objcopy"
        LLVM_STRIP="${LLVM_BIN}/llvm-strip"
        RPC_INC=("-I${SDK}/incs" "-I${SDK}/incs/stddef" "-I${SDK}/ipc/fastrpc/incs")
        OBJ_DIR="${BUILD_DIR}/obj_android_jni"
        [[ "${CLEAN}" == "1" ]] && rm -rf "${OBJ_DIR}"
        mkdir -p "${OBJ_DIR}"
        resolve_dsp_stub "${SDK}"
        VERSION_MAP="${SCRIPT_DIR}/harmony_audio_jni.map"
        DEBUG_FLAGS=(-g1 "-fdebug-prefix-map=${ROOT_DIR}=." -fdebug-compilation-dir=.)
        CFLAGS=("${COMMON_FLAGS[@]}" -O3 "${DEBUG_FLAGS[@]}" -ffunction-sections -fdata-sections "-march=${ANDROID_MARCH}" "${ANDROID_PERF_CFLAGS[@]}" "${ANDROID_LTO_CFLAGS[@]}" "${ANDROID_HARDEN[@]}" -fPIC)
        HYP_CFLAGS=("${CFLAGS[@]}" "${HYP_HOST_INC[@]}" "${RPC_INC[@]}" "${STUB_INC[@]}" "${STUB_DEF[@]}" -DQ4_AUDIO_FASTRPC_DLOPEN)
        STUB_CFLAGS=(-std=c11 "${RPC_INC[@]}" "${STUB_INC[@]}" -O3 "${DEBUG_FLAGS[@]}" -ffunction-sections -fdata-sections "-march=${ANDROID_MARCH}" "${ANDROID_PERF_CFLAGS[@]}" "${ANDROID_LTO_CFLAGS[@]}" "${ANDROID_HARDEN[@]}" -fPIC -Wno-unused-parameter -Wno-incompatible-pointer-types)
        ASM_FLAGS=(-O3 "${DEBUG_FLAGS[@]}" "-march=${ANDROID_MARCH}" -fPIC -Wall -Wextra -Werror)
        SYM_DIR="${BUILD_DIR}/symbols/arm64-v8a"
        DBG_OUT="${SYM_DIR}/libharmony_audio_engine.so.dbg"
        echo "[build_audio] ARM64 Android API ${ANDROID_API} 16KB JNI (libharmony_audio_engine.so, mtune=${ANDROID_MTUNE}, thinlto=${Q4_THINLTO}, -Wall -Wextra -Werror, cdsp_stub=${STUB_SRC:+yes})"
        OBJS=()
        for s in "${CORE_SRCS[@]}" "${SCRIPT_DIR}/q4_audio_jni.c"; do
            obj="${OBJ_DIR}/$(basename "${s}").o"
            "${CC}" "${CFLAGS[@]}" -c "${s}" -o "${obj}"
            OBJS+=("${obj}")
        done
        if [[ -f "${HYP_HOST_SRC}" ]]; then
            "${CC}" "${HYP_CFLAGS[@]}" -c "${HYP_HOST_SRC}" -o "${OBJ_DIR}/q4_cdsp_hypervisor_host.c.o"
            OBJS+=("${OBJ_DIR}/q4_cdsp_hypervisor_host.c.o")
        fi
        if [[ -n "${STUB_SRC}" ]]; then
            "${CC}" "${STUB_CFLAGS[@]}" -c "${STUB_SRC}" -o "${OBJ_DIR}/q4_dsp_stub.c.o"
            OBJS+=("${OBJ_DIR}/q4_dsp_stub.c.o")
        fi
        if [[ -f "${SCRIPT_DIR}/asm/audio_gemm_aarch64.S" ]]; then
            "${CC}" "${ASM_FLAGS[@]}" -c "${SCRIPT_DIR}/asm/audio_gemm_aarch64.S" -o "${OBJ_DIR}/audio_gemm_aarch64.S.o"
            OBJS+=("${OBJ_DIR}/audio_gemm_aarch64.S.o")
        fi
        mkdir -p "${SYM_DIR}"
        "${CC}" -shared -fPIC -O3 -g1 "-march=${ANDROID_MARCH}" "-mtune=${ANDROID_MTUNE}" "${ANDROID_LTO_LDFLAGS[@]}" -fstack-protector-strong \
            -Wl,-z,max-page-size=16384 \
            -Wl,--build-id=sha1 \
            -Wl,--soname,libharmony_audio_engine.so \
            -Wl,--version-script="${VERSION_MAP}" \
            -Wl,-Bsymbolic-functions \
            -Wl,--pack-dyn-relocs=android+relr \
            -Wl,--gc-sections \
            -Wl,--icf=safe \
            -Wl,--exclude-libs,ALL \
            "${OBJS[@]}" -lc -lm -ldl -llog \
            -o "${BUILD_DIR}/libharmony_audio_engine.so.tmp.$$"
        "${LLVM_OBJCOPY}" --only-keep-debug \
            "${BUILD_DIR}/libharmony_audio_engine.so.tmp.$$" \
            "${DBG_OUT}.tmp.$$"
        mv -f "${DBG_OUT}.tmp.$$" "${DBG_OUT}"
        "${LLVM_STRIP}" --strip-unneeded \
            "${BUILD_DIR}/libharmony_audio_engine.so.tmp.$$"
        mv -f "${BUILD_DIR}/libharmony_audio_engine.so.tmp.$$" "${BUILD_DIR}/libharmony_audio_engine.so"
        ls -lh "${BUILD_DIR}/libharmony_audio_engine.so" "${DBG_OUT}"
        ;;

    av-video-jni)
        NDK="${ANDROID_NDK_ROOT:-/opt/android-ndk-r29}"
        LLVM_BIN="${NDK}/toolchains/llvm/prebuilt/linux-x86_64/bin"
        CC="${LLVM_BIN}/aarch64-linux-android${ANDROID_API}-clang"
        LLVM_OBJCOPY="${LLVM_BIN}/llvm-objcopy"
        LLVM_STRIP="${LLVM_BIN}/llvm-strip"
        OBJ_DIR="${BUILD_DIR}/obj_av_video_jni"
        [[ "${CLEAN}" == "1" ]] && rm -rf "${OBJ_DIR}"
        mkdir -p "${OBJ_DIR}"
        VERSION_MAP="${SCRIPT_DIR}/harmony_av_video_jni.map"
        DEBUG_FLAGS=(-g1 "-fdebug-prefix-map=${ROOT_DIR}=." -fdebug-compilation-dir=.)
        CFLAGS=("${COMMON_FLAGS[@]}" -O3 "${DEBUG_FLAGS[@]}" -ffunction-sections -fdata-sections "-march=${ANDROID_MARCH}" "${ANDROID_PERF_CFLAGS[@]}" "${ANDROID_LTO_CFLAGS[@]}" "${ANDROID_HARDEN[@]}" -fPIC)
        ASM_FLAGS=(-O3 "${DEBUG_FLAGS[@]}" "-march=${ANDROID_MARCH}" -fPIC -Wall -Wextra -Werror)
        SYM_DIR="${BUILD_DIR}/symbols/arm64-v8a"
        DBG_OUT="${SYM_DIR}/libharmony_av_video_engine.so.dbg"
        echo "[build_audio] ARM64 Android API ${ANDROID_API} 16KB AV Video JNI (libharmony_av_video_engine.so, mtune=${ANDROID_MTUNE}, thinlto=${Q4_THINLTO}, -Wall -Wextra -Werror)"
        OBJS=()
        for s in "${AV_VIDEO_SRCS[@]}" "${SCRIPT_DIR}/q4_av_video_jni.c"; do
            obj="${OBJ_DIR}/$(basename "${s}").o"
            "${CC}" "${CFLAGS[@]}" -c "${s}" -o "${obj}"
            OBJS+=("${obj}")
        done
        if [[ -f "${SCRIPT_DIR}/asm/audio_gemm_aarch64.S" ]]; then
            "${CC}" "${ASM_FLAGS[@]}" -c "${SCRIPT_DIR}/asm/audio_gemm_aarch64.S" -o "${OBJ_DIR}/audio_gemm_aarch64.S.o"
            OBJS+=("${OBJ_DIR}/audio_gemm_aarch64.S.o")
        fi
        mkdir -p "${SYM_DIR}"
        "${CC}" -shared -fPIC -O3 -g1 "-march=${ANDROID_MARCH}" "-mtune=${ANDROID_MTUNE}" "${ANDROID_LTO_LDFLAGS[@]}" -fstack-protector-strong \
            -Wl,-z,max-page-size=16384 \
            -Wl,--build-id=sha1 \
            -Wl,--soname,libharmony_av_video_engine.so \
            -Wl,--version-script="${VERSION_MAP}" \
            -Wl,-Bsymbolic-functions \
            -Wl,--pack-dyn-relocs=android+relr \
            -Wl,--gc-sections \
            -Wl,--icf=safe \
            -Wl,--exclude-libs,ALL \
            "${OBJS[@]}" -lc -lm -llog \
            -o "${BUILD_DIR}/libharmony_av_video_engine.so.tmp.$$"
        "${LLVM_OBJCOPY}" --only-keep-debug \
            "${BUILD_DIR}/libharmony_av_video_engine.so.tmp.$$" \
            "${DBG_OUT}.tmp.$$"
        mv -f "${DBG_OUT}.tmp.$$" "${DBG_OUT}"
        "${LLVM_STRIP}" --strip-unneeded \
            "${BUILD_DIR}/libharmony_av_video_engine.so.tmp.$$"
        mv -f "${BUILD_DIR}/libharmony_av_video_engine.so.tmp.$$" "${BUILD_DIR}/libharmony_av_video_engine.so"
        ls -lh "${BUILD_DIR}/libharmony_av_video_engine.so" "${DBG_OUT}"
        ;;
esac
