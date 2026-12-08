#!/usr/bin/env sh
# termux_launch.sh - Launch q4-npu cleanly from EITHER Termux OR adb shell
#                    on Redmagic 11 Pro (SM8850, Android 16, Hexagon v81).
set -eu

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

# Locate binary & libq4_dsp_skel.so
BIN="${Q4_BIN:-${SCRIPT_DIR}/q4-npu}"
if [ ! -x "${BIN}" ] && [ -x "${SCRIPT_DIR}/build/q4-npu" ]; then
    BIN="${SCRIPT_DIR}/build/q4-npu"
fi
if [ ! -x "${BIN}" ]; then
    echo "ERROR: q4-npu executable not found next to this script." >&2
    exit 1
fi

SKEL_DIR="${Q4_SKEL_DIR:-$(dirname "${BIN}")}"

# Auto-detect Termux vs adb shell library paths (hw-gate #25 & online research #20)
export ADSP_LIBRARY_PATH="${SKEL_DIR};/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp;/system/lib/rfsa/adsp"
export CDSP_LIBRARY_PATH="${ADSP_LIBRARY_PATH}"
if [ -n "${PREFIX:-}" ] && [ -d "${PREFIX}/lib" ]; then
    # Android 16: /vendor/lib64/libcdsprpc.so is SP-HAL (rpath embedded in q4-npu).
    # Avoid blindly prepending /vendor/lib64 before system/Termux libs (prevents err 0x72).
    export LD_LIBRARY_PATH="${SKEL_DIR}:${PREFIX}/lib:/vendor/lib64"
    ENV_KIND="Termux"
else
    export LD_LIBRARY_PATH="/vendor/lib64:/system/lib64:${SKEL_DIR}"
    ENV_KIND="adb shell"
fi

# Auto-locate model directory (note: Android 16 SELinux blocks Termux from /data/local/tmp;
# shared unrooted staging path is /sdcard/Android/data/com.termux/files/qwen4)
MODEL_DIR="${Q4_MODEL_DIR:-}"
for d in "${SCRIPT_DIR}" "${SCRIPT_DIR}/models" "${HOME:-/data/local/tmp}/qwen4" \
         "/sdcard/Android/data/com.termux/files/qwen4" "/data/local/tmp/qwen4"; do
    if [ -z "${MODEL_DIR}" ] && [ -f "${d}/qwen4_iq3xxs.q4rm" ]; then
        MODEL_DIR="${d}"
    fi
done

ARGS=""
if [ -n "${MODEL_DIR}" ]; then
    [ -f "${MODEL_DIR}/qwen4_iq3xxs.q4rm" ] && ARGS="${ARGS} --model ${MODEL_DIR}/qwen4_iq3xxs.q4rm"
    [ -f "${MODEL_DIR}/engram_bf16.q4e" ]   && ARGS="${ARGS} --engram ${MODEL_DIR}/engram_bf16.q4e"
    [ -f "${MODEL_DIR}/tokenizer.q4t" ]     && ARGS="${ARGS} --tokenizer ${MODEL_DIR}/tokenizer.q4t"
    [ -f "${MODEL_DIR}/dflash2_q8.q4d" ]    && ARGS="${ARGS} --dflash2 ${MODEL_DIR}/dflash2_q8.q4d"
    [ -f "${MODEL_DIR}/expert_freq_40x256.q4p" ] && ARGS="${ARGS} --expert-profile ${MODEL_DIR}/expert_freq_40x256.q4p"
    [ -f "${MODEL_DIR}/expert_profile.q4p" ] && ARGS="${ARGS} --expert-profile ${MODEL_DIR}/expert_profile.q4p"
fi

if [ $# -eq 0 ]; then
    HOST="${Q4_HOST:-127.0.0.1}"
    PORT="${Q4_PORT:-8080}"
    echo "[q4-npu] env=${ENV_KIND} bin=${BIN}"
    echo "[q4-npu] Open http://${HOST}:${PORT} in your browser (Ctrl-C to stop)"
    # shellcheck disable=SC2086
    exec "${BIN}" ${ARGS} --serve --host "${HOST}" --port "${PORT}"
else
    # shellcheck disable=SC2086
    exec "${BIN}" ${ARGS} "$@"
fi
