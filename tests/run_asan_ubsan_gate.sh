#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
#
# tests/run_asan_ubsan_gate.sh - TRUST.md V2.1-5 Dynamic Memory & UB Gate
#
# Compiles and runs ALL 5 host C11 unit test suites PLUS the container/HTTP
# fuzzing harness under AddressSanitizer + LeakSanitizer + UndefinedBehaviorSanitizer:
#   - src/test_host_unit.c
#   - src_img/test_img_host_unit.c
#   - src_ocr/test_ocr_unit.c
#   - 
#   - src_audio/test_audio_unit.c
#   - tests/fuzz/fuzz_containers_and_http.c (-DHARMONY_FUZZ_STANDALONE)
#
# Strictly out-of-tree: builds ALL objects & binaries under /tmp so ZERO files
# are written into src/, src_img/, src_ocr/, src_audio/, or tests/.
#
# Usage:
#   bash tests/run_asan_ubsan_gate.sh
#   bash tests/run_asan_ubsan_gate.sh --suites host,img,ocr,audio,fuzz
#   bash tests/run_asan_ubsan_gate.sh --fuzz-iters 2000 --continue-on-error
#   bash tests/run_asan_ubsan_gate.sh --libfuzzer-runs 1000   # requires clang+libFuzzer
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

SUITES="host,img,ocr,audio,fuzz"
FUZZ_ITERS=2000
FUZZ_TARGET="all"
CONTINUE_ON_ERROR=0
KEEP_BUILD_DIR=0
LIBFUZZER_RUNS=0
CC="${CC:-}"
if [[ -z "${CC}" ]]; then
    if command -v gcc >/dev/null 2>&1; then
        CC="gcc"
    elif command -v clang >/dev/null 2>&1; then
        CC="clang"
    else
        CC="gcc"
    fi
fi
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 4)}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --suites)            SUITES="$2"; shift 2 ;;
        --fuzz-iters)        FUZZ_ITERS="$2"; shift 2 ;;
        --fuzz-target)       FUZZ_TARGET="$2"; shift 2 ;;
        --continue-on-error) CONTINUE_ON_ERROR=1; shift ;;
        --keep-build-dir)    KEEP_BUILD_DIR=1; shift ;;
        --libfuzzer-runs)    LIBFUZZER_RUNS="$2"; shift 2 ;;
        --cc)                CC="$2"; shift 2 ;;
        -h|--help)
            sed -n '2,22p' "$0"
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

# Validate --suites tokens fail-closed so removed/misspelled suites (e.g. legacy 'reflex')
# never silently succeed with exit 0!
if [[ "${SUITES}" != "all" ]]; then
    IFS=',' read -r -a _REQ_SUITES <<< "${SUITES}"
    if [[ ${#_REQ_SUITES[@]} -eq 0 ]]; then
        echo "[asan-gate] ERROR: empty --suites list" >&2
        exit 2
    fi
    for _st in "${_REQ_SUITES[@]}"; do
        case "${_st}" in
            host|img|ocr|audio|fuzz) ;;
            *)
                echo "[asan-gate] ERROR: unknown/retired suite '${_st}' (allowed: all,host,img,ocr,audio,fuzz)" >&2
                exit 2
                ;;
        esac
    done
fi

BUILD_DIR="${ASAN_BUILD_DIR:-$(mktemp -d /tmp/harmony_asan_gate.XXXXXX)}"
cleanup() {
    if [[ "${KEEP_BUILD_DIR}" != "1" ]]; then
        rm -rf "${BUILD_DIR}"
    else
        echo "[asan-gate] Keeping build dir: ${BUILD_DIR}"
    fi
}
trap cleanup EXIT

export ASAN_OPTIONS="${ASAN_OPTIONS:-detect_leaks=1:abort_on_error=1:halt_on_error=1:symbolize=1}"
export UBSAN_OPTIONS="${UBSAN_OPTIONS:-print_stacktrace=1:halt_on_error=1}"

SAN_FLAGS="-std=c11 -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined"
LINK_SAN_FLAGS="-O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined"

suite_enabled() {
    local needle="$1"
    [[ ",${SUITES}," == *",${needle},"* || "${SUITES}" == "all" ]]
}

# Ensure web_index_hex.h exists inside BUILD_DIR/gen_inc without writing into src/build/
GEN_INC="${BUILD_DIR}/gen_inc"
mkdir -p "${GEN_INC}"
if [[ -f "${ROOT_DIR}/src/build/web_index_hex.h" ]]; then
    cp "${ROOT_DIR}/src/build/web_index_hex.h" "${GEN_INC}/web_index_hex.h"
else
    python3 -B - "${ROOT_DIR}/web/index.html" "${GEN_INC}/web_index_hex.h" <<'PYEOF'
import os, sys
data = (
    open(sys.argv[1], "rb").read()
    if os.path.isfile(sys.argv[1])
    else b"<!doctype html><html><body><h1>Harmony q4-npu</h1></body></html>"
)
out = [
    "#ifndef Q4_WEB_INDEX_HEX_H\n#define Q4_WEB_INDEX_HEX_H\n",
    "#include <stddef.h>\n#include <stdint.h>\n",
    f"static const size_t q4_web_index_html_len = {len(data)}u;\n",
    "static const uint8_t q4_web_index_html[] = {\n",
]
for i in range(0, len(data), 16):
    out.append("  " + ",".join(f"0x{b:02x}" for b in data[i:i+16]) + ",\n")
out.append("  0x00\n};\n#endif\n")
open(sys.argv[2], "wb").write("".join(out).encode("ascii"))
PYEOF
fi

# Helper: extract CORE_SRCS filenames from a module's build script so new .c TUs
# (e.g., q4_audio_vad.c, q4_loader.c) are picked up automatically.
extract_core_srcs() {
    local script_path="$1"
    local module_dir="$2"
    python3 -B - "${script_path}" "${module_dir}" <<'PYEOF'
import os, re, sys
script_path, mod_dir = sys.argv[1], sys.argv[2]
txt = open(script_path, "r", encoding="utf-8").read()
m = re.search(r'CORE_SRCS=\((.*?)\)', txt, re.DOTALL)
if not m:
    sys.exit(1)
for tok in re.findall(r'"([^"]+)"', m.group(1)):
    base = os.path.basename(tok)
    cand = os.path.join(mod_dir, base)
    if os.path.isfile(cand):
        print(cand)
PYEOF
}

compile_parallel() {
    local obj_dir="$1"
    local cflags="$2"
    shift 2
    mkdir -p "${obj_dir}"
    local pids=()
    local srcs=("$@")
    local fail=0
    for s in "${srcs[@]}"; do
        local obj="${obj_dir}/$(basename "${s}").o"
        # shellcheck disable=SC2086
        "${CC}" ${cflags} -c "${s}" -o "${obj}" &
        pids+=($!)
        if [[ ${#pids[@]} -ge ${JOBS} ]]; then
            wait "${pids[0]}" || fail=1
            pids=("${pids[@]:1}")
        fi
    done
    for p in "${pids[@]}"; do
        wait "${p}" || fail=1
    done
    return "${fail}"
}

TOTAL_FAILS=0
RESULTS=()

record_result() {
    local name="$1"
    local rc="$2"
    local note="$3"
    if [[ "${rc}" -eq 0 ]]; then
        RESULTS+=("PASS | ${name} | ${note}")
    else
        RESULTS+=("FAIL | ${name} | rc=${rc} ${note}")
        TOTAL_FAILS=$((TOTAL_FAILS + 1))
        if [[ "${CONTINUE_ON_ERROR}" != "1" ]]; then
            echo "[asan-gate] ABORTING on ${name} failure (rc=${rc})" >&2
            exit "${rc}"
        fi
    fi
}

echo "========================================================================"
echo "[asan-gate] Harmony TRUST.md V2.1-5 ASan + LSan + UBSan Gate"
echo "[asan-gate] CC=${CC} ($( "${CC}" --version | head -n 1 ))"
echo "[asan-gate] BUILD_DIR=${BUILD_DIR}"
echo "[asan-gate] SUITES=${SUITES} | FUZZ_ITERS=${FUZZ_ITERS} | FUZZ_TARGET=${FUZZ_TARGET}"
echo "========================================================================"

# Build core objects once so both unit tests and fuzz harness reuse them.
HOST_OBJ_DIR="${BUILD_DIR}/obj_host"
IMG_OBJ_DIR="${BUILD_DIR}/obj_img"
OCR_OBJ_DIR="${BUILD_DIR}/obj_ocr"
AUDIO_OBJ_DIR="${BUILD_DIR}/obj_audio"

mapfile -t HOST_CORE_SRCS < <(extract_core_srcs "${ROOT_DIR}/src/build_host.sh" "${ROOT_DIR}/src")
DEQ_SRCS=()
DEQ_FLAGS=""
if [[ -f "${ROOT_DIR}/dsp/q4_dequant_ref.c" && -f "${ROOT_DIR}/dsp/q4_iq_tables.c" ]]; then
    DEQ_SRCS=("${ROOT_DIR}/dsp/q4_dequant_ref.c" "${ROOT_DIR}/dsp/q4_iq_tables.c")
    if [[ -f "${ROOT_DIR}/dsp/q4_turboquant_kv.c" ]]; then
        DEQ_SRCS+=("${ROOT_DIR}/dsp/q4_turboquant_kv.c")
    fi
    DEQ_FLAGS="-DQ4_HAVE_DEQUANT_REF -I${ROOT_DIR}/dsp"
fi
HOST_CFLAGS="${SAN_FLAGS} -Wall -Wextra -Werror -Wno-unused-function -I${ROOT_DIR}/src -I${GEN_INC} -I${ROOT_DIR}/include ${DEQ_FLAGS} -DQ4_CPU_REF -DQ4_NO_ASM -DQ4_ENABLE_TEST_MOCKS"

mapfile -t IMG_CORE_SRCS < <(extract_core_srcs "${ROOT_DIR}/src_img/build_img_host.sh" "${ROOT_DIR}/src_img")
IMG_CFLAGS="${SAN_FLAGS} -Wall -Wextra -Werror -I${ROOT_DIR}/src_img -I${ROOT_DIR}/include -I${ROOT_DIR}/dsp_img"

mapfile -t OCR_CORE_SRCS < <(extract_core_srcs "${ROOT_DIR}/src_ocr/build_ocr_host.sh" "${ROOT_DIR}/src_ocr")
OCR_CFLAGS="${SAN_FLAGS} -Wall -Wextra -Werror -I${ROOT_DIR}/src_ocr -I${ROOT_DIR}/include -I${ROOT_DIR}/dsp_img"

mapfile -t AUDIO_CORE_SRCS < <(extract_core_srcs "${ROOT_DIR}/src_audio/build_audio.sh" "${ROOT_DIR}/src_audio")
AUDIO_AV_EXTRA_SRCS=(
    "${ROOT_DIR}/src_audio/q4_av_ced_tiny.c"
    "${ROOT_DIR}/src_audio/q4_av_campp.c"
    "${ROOT_DIR}/src_audio/q4_av_diarize.c"
    "${ROOT_DIR}/src_audio/q4_av_visual_asd.c"
)
AUDIO_CFLAGS="${SAN_FLAGS} -Wall -Wextra -Werror -I${ROOT_DIR}/src_audio"

BUILT_HOST=0
BUILT_IMG=0
BUILT_OCR=0
BUILT_AUDIO=0

build_host_objs() {
    if [[ "${BUILT_HOST}" == "1" ]]; then return 0; fi
    echo "[asan-gate] Compiling src/ core objects (${#HOST_CORE_SRCS[@]} + ${#DEQ_SRCS[@]} TUs)..."
    compile_parallel "${HOST_OBJ_DIR}" "${HOST_CFLAGS}" "${HOST_CORE_SRCS[@]}" "${DEQ_SRCS[@]}" || return 1
    BUILT_HOST=1
}

build_img_objs() {
    if [[ "${BUILT_IMG}" == "1" ]]; then return 0; fi
    echo "[asan-gate] Compiling src_img/ core objects (${#IMG_CORE_SRCS[@]} TUs)..."
    compile_parallel "${IMG_OBJ_DIR}" "${IMG_CFLAGS}" "${IMG_CORE_SRCS[@]}" || return 1
    BUILT_IMG=1
}

build_ocr_objs() {
    if [[ "${BUILT_OCR}" == "1" ]]; then return 0; fi
    echo "[asan-gate] Compiling src_ocr/ core objects (${#OCR_CORE_SRCS[@]} TUs)..."
    compile_parallel "${OCR_OBJ_DIR}" "${OCR_CFLAGS}" "${OCR_CORE_SRCS[@]}" || return 1
    BUILT_OCR=1
}

build_audio_objs() {
    if [[ "${BUILT_AUDIO}" == "1" ]]; then return 0; fi
    echo "[asan-gate] Compiling src_audio/ core objects (${#AUDIO_CORE_SRCS[@]} TUs)..."
    compile_parallel "${AUDIO_OBJ_DIR}" "${AUDIO_CFLAGS}" "${AUDIO_CORE_SRCS[@]}" || return 1
    BUILT_AUDIO=1
}

# 1. src/test_host_unit
if suite_enabled "host"; then
    echo "--- [1/6] ASan+UBSan: src/test_host_unit ---"
    set +e
    build_host_objs
    HOST_OBJS=()
    for s in "${HOST_CORE_SRCS[@]}" "${DEQ_SRCS[@]}"; do
        HOST_OBJS+=("${HOST_OBJ_DIR}/$(basename "${s}").o")
    done
    # shellcheck disable=SC2086
    "${CC}" ${HOST_CFLAGS} -c "${ROOT_DIR}/src/test_host_unit.c" -o "${HOST_OBJ_DIR}/test_host_unit.c.o"
    BUILD_RC=$?
    if [[ ${BUILD_RC} -eq 0 ]]; then
        # shellcheck disable=SC2086
        "${CC}" ${LINK_SAN_FLAGS} "${HOST_OBJS[@]}" "${HOST_OBJ_DIR}/test_host_unit.c.o" \
            -o "${BUILD_DIR}/test_host_unit_asan" -pthread -lm -ldl
        BUILD_RC=$?
    fi
    if [[ ${BUILD_RC} -eq 0 ]]; then
        "${BUILD_DIR}/test_host_unit_asan" > "${BUILD_DIR}/host.log" 2>&1
        RUN_RC=$?
        if [[ ${RUN_RC} -eq 0 ]]; then
            tail -n 15 "${BUILD_DIR}/host.log"
        else
            grep -n -E "ERROR:|SUMMARY:|runtime error:|#[0-9]+ |FAIL" "${BUILD_DIR}/host.log" | head -n 45 || true
        fi
        SUMMARY="$(grep -E "passed|failed|ERROR:|runtime error:" "${BUILD_DIR}/host.log" | tail -n 3 | tr '\n' ' ')"
        record_result "test_host_unit" "${RUN_RC}" "${SUMMARY}"
    else
        record_result "test_host_unit" "${BUILD_RC}" "compile/link failed"
    fi

    # v4.2 + v5.0: Also execute v4.2 & v5.0 host regression binaries under ASan+LSan+UBSan
    for v42_t in test_hkv_v051 test_v42_srv_perf_guard test_v42_gdn_ckpt_dasc \
                 test_v50_fitq207_loader test_v50_prefetch_dflash test_v50_silicon_survival; do
        v42_src="${ROOT_DIR}/tests/${v42_t}.c"
        if [[ ! -f "${v42_src}" ]]; then continue; fi
        echo "--- [1/6] ASan+UBSan: tests/${v42_t}.c ---"
        # shellcheck disable=SC2086
        "${CC}" ${HOST_CFLAGS} -c "${v42_src}" -o "${HOST_OBJ_DIR}/${v42_t}.c.o"
        V42_BRC=$?
        if [[ ${V42_BRC} -eq 0 ]]; then
            # shellcheck disable=SC2086
            "${CC}" ${LINK_SAN_FLAGS} "${HOST_OBJS[@]}" "${HOST_OBJ_DIR}/${v42_t}.c.o" \
                -o "${BUILD_DIR}/${v42_t}_asan" -pthread -lm -ldl
            V42_BRC=$?
        fi
        if [[ ${V42_BRC} -eq 0 ]]; then
            "${BUILD_DIR}/${v42_t}_asan" > "${BUILD_DIR}/${v42_t}.log" 2>&1
            V42_RRC=$?
            if [[ ${V42_RRC} -eq 0 ]]; then
                tail -n 10 "${BUILD_DIR}/${v42_t}.log"
            else
                grep -n -E "ERROR:|SUMMARY:|runtime error:|#[0-9]+ |FAIL" "${BUILD_DIR}/${v42_t}.log" | head -n 45 || true
            fi
            V42_SUM="$(grep -E "passed|failed|PASS|FAIL|ERROR:|runtime error:" "${BUILD_DIR}/${v42_t}.log" | tail -n 3 | tr '\n' ' ')"
            record_result "${v42_t}" "${V42_RRC}" "${V42_SUM}"
        else
            record_result "${v42_t}" "${V42_BRC}" "compile/link failed"
        fi
    done
    set -e
fi

# 2. src_img/test_img_host_unit
if suite_enabled "img"; then
    echo "--- [2/6] ASan+UBSan: src_img/test_img_host_unit ---"
    set +e
    build_img_objs
    # shellcheck disable=SC2086
    "${CC}" ${IMG_CFLAGS} -c "${ROOT_DIR}/src_img/test_img_host_unit.c" -o "${IMG_OBJ_DIR}/test_img_host_unit.c.o"
    BUILD_RC=$?
    if [[ ${BUILD_RC} -eq 0 ]]; then
        IMG_OBJS=()
        for s in "${IMG_CORE_SRCS[@]}"; do
            IMG_OBJS+=("${IMG_OBJ_DIR}/$(basename "${s}").o")
        done
        # shellcheck disable=SC2086
        "${CC}" ${LINK_SAN_FLAGS} "${IMG_OBJS[@]}" "${IMG_OBJ_DIR}/test_img_host_unit.c.o" \
            -o "${BUILD_DIR}/test_img_host_unit_asan" -pthread -lm -ldl
        BUILD_RC=$?
    fi
    if [[ ${BUILD_RC} -eq 0 ]]; then
        "${BUILD_DIR}/test_img_host_unit_asan" > "${BUILD_DIR}/img.log" 2>&1
        RUN_RC=$?
        if [[ ${RUN_RC} -eq 0 ]]; then
            tail -n 15 "${BUILD_DIR}/img.log"
        else
            grep -n -E "ERROR:|SUMMARY:|runtime error:|#[0-9]+ |FAIL" "${BUILD_DIR}/img.log" | head -n 45 || true
        fi
        SUMMARY="$(grep -E "passed|failed|ERROR:|runtime error:" "${BUILD_DIR}/img.log" | tail -n 3 | tr '\n' ' ')"
        record_result "test_img_host_unit" "${RUN_RC}" "${SUMMARY}"
    else
        record_result "test_img_host_unit" "${BUILD_RC}" "compile/link failed"
    fi

    if [[ -f "${ROOT_DIR}/tests/test_img_v42_features.c" ]]; then
        echo "--- [2/5] ASan+UBSan: tests/test_img_v42_features.c ---"
        # shellcheck disable=SC2086
        "${CC}" ${IMG_CFLAGS} -c "${ROOT_DIR}/tests/test_img_v42_features.c" -o "${IMG_OBJ_DIR}/test_img_v42_features.c.o"
        V42I_BRC=$?
        if [[ ${V42I_BRC} -eq 0 ]]; then
            # shellcheck disable=SC2086
            "${CC}" ${LINK_SAN_FLAGS} "${IMG_OBJS[@]}" "${IMG_OBJ_DIR}/test_img_v42_features.c.o" \
                -o "${BUILD_DIR}/test_img_v42_features_asan" -pthread -lm -ldl
            V42I_BRC=$?
        fi
        if [[ ${V42I_BRC} -eq 0 ]]; then
            "${BUILD_DIR}/test_img_v42_features_asan" > "${BUILD_DIR}/img_v42.log" 2>&1
            V42I_RRC=$?
            if [[ ${V42I_RRC} -eq 0 ]]; then
                tail -n 10 "${BUILD_DIR}/img_v42.log"
            else
                grep -n -E "ERROR:|SUMMARY:|runtime error:|#[0-9]+ |FAIL" "${BUILD_DIR}/img_v42.log" | head -n 45 || true
            fi
            V42I_SUM="$(grep -E "passed|failed|PASS|FAIL|ERROR:|runtime error:" "${BUILD_DIR}/img_v42.log" | tail -n 3 | tr '\n' ' ')"
            record_result "test_img_v42_features" "${V42I_RRC}" "${V42I_SUM}"
        else
            record_result "test_img_v42_features" "${V42I_BRC}" "compile/link failed"
        fi
    fi
    set -e
fi

# 3. src_ocr/test_ocr_unit
if suite_enabled "ocr"; then
    echo "--- [3/6] ASan+UBSan: src_ocr/test_ocr_unit ---"
    set +e
    build_ocr_objs
    # shellcheck disable=SC2086
    "${CC}" ${OCR_CFLAGS} -c "${ROOT_DIR}/src_ocr/test_ocr_unit.c" -o "${OCR_OBJ_DIR}/test_ocr_unit.c.o"
    BUILD_RC=$?
    if [[ ${BUILD_RC} -eq 0 ]]; then
        OCR_OBJS=()
        for s in "${OCR_CORE_SRCS[@]}"; do
            OCR_OBJS+=("${OCR_OBJ_DIR}/$(basename "${s}").o")
        done
        # shellcheck disable=SC2086
        "${CC}" ${LINK_SAN_FLAGS} "${OCR_OBJS[@]}" "${OCR_OBJ_DIR}/test_ocr_unit.c.o" \
            -o "${BUILD_DIR}/test_ocr_unit_asan" -pthread -lm -ldl
        BUILD_RC=$?
    fi
    if [[ ${BUILD_RC} -eq 0 ]]; then
        "${BUILD_DIR}/test_ocr_unit_asan" > "${BUILD_DIR}/ocr.log" 2>&1
        RUN_RC=$?
        if [[ ${RUN_RC} -eq 0 ]]; then
            tail -n 15 "${BUILD_DIR}/ocr.log"
        else
            grep -n -E "ERROR:|SUMMARY:|runtime error:|#[0-9]+ |FAIL" "${BUILD_DIR}/ocr.log" | head -n 45 || true
        fi
        SUMMARY="$(grep -E "passed|failed|ERROR:|runtime error:" "${BUILD_DIR}/ocr.log" | tail -n 3 | tr '\n' ' ')"
        record_result "test_ocr_unit" "${RUN_RC}" "${SUMMARY}"
    else
        record_result "test_ocr_unit" "${BUILD_RC}" "compile/link failed"
    fi
    set -e
fi

# 5. src_audio/test_audio_unit
if suite_enabled "audio"; then
    echo "--- [5/6] ASan+UBSan: src_audio/test_audio_unit ---"
    set +e
    build_audio_objs
    # shellcheck disable=SC2086
    "${CC}" ${AUDIO_CFLAGS} -c "${ROOT_DIR}/src_audio/test_audio_unit.c" -o "${AUDIO_OBJ_DIR}/test_audio_unit.c.o"
    BUILD_RC=$?
    if [[ ${BUILD_RC} -eq 0 ]]; then
        AUDIO_OBJS=()
        for s in "${AUDIO_CORE_SRCS[@]}"; do
            AUDIO_OBJS+=("${AUDIO_OBJ_DIR}/$(basename "${s}").o")
        done
        # shellcheck disable=SC2086
        "${CC}" ${LINK_SAN_FLAGS} "${AUDIO_OBJS[@]}" "${AUDIO_OBJ_DIR}/test_audio_unit.c.o" \
            -o "${BUILD_DIR}/test_audio_unit_asan" -pthread -lm
        BUILD_RC=$?
    fi
    if [[ ${BUILD_RC} -eq 0 ]]; then
        "${BUILD_DIR}/test_audio_unit_asan" > "${BUILD_DIR}/audio.log" 2>&1
        RUN_RC=$?
        if [[ ${RUN_RC} -eq 0 ]]; then
            tail -n 15 "${BUILD_DIR}/audio.log"
        else
            grep -n -E "ERROR:|SUMMARY:|runtime error:|#[0-9]+ |FAIL" "${BUILD_DIR}/audio.log" | head -n 45 || true
        fi
        SUMMARY="$(grep -E "passed|failed|ERROR:|runtime error:" "${BUILD_DIR}/audio.log" | tail -n 3 | tr '\n' ' ')"
        record_result "test_audio_unit" "${RUN_RC}" "${SUMMARY}"
    else
        record_result "test_audio_unit" "${BUILD_RC}" "compile/link failed"
    fi

    if [[ -f "${ROOT_DIR}/tests/test_v41_av_video_pack.c" ]]; then
        echo "--- [4/5] ASan+UBSan: tests/test_v41_av_video_pack.c ---"
        compile_parallel "${AUDIO_OBJ_DIR}" "${AUDIO_CFLAGS}" "${AUDIO_AV_EXTRA_SRCS[@]}"
        AV_BRC=$?
        if [[ ${AV_BRC} -eq 0 ]]; then
            # shellcheck disable=SC2086
            "${CC}" ${AUDIO_CFLAGS} -c "${ROOT_DIR}/tests/test_v41_av_video_pack.c" -o "${AUDIO_OBJ_DIR}/test_v41_av_video_pack.c.o"
            AV_BRC=$?
        fi
        if [[ ${AV_BRC} -eq 0 ]]; then
            AV_LINK_OBJS=(
                "${AUDIO_OBJ_DIR}/q4_audio_loader.c.o"
                "${AUDIO_OBJ_DIR}/q4_audio_dsp.c.o"
            )
            for s in "${AUDIO_AV_EXTRA_SRCS[@]}"; do
                AV_LINK_OBJS+=("${AUDIO_OBJ_DIR}/$(basename "${s}").o")
            done
            # shellcheck disable=SC2086
            "${CC}" ${LINK_SAN_FLAGS} "${AV_LINK_OBJS[@]}" "${AUDIO_OBJ_DIR}/test_v41_av_video_pack.c.o" \
                -o "${BUILD_DIR}/test_v41_av_video_pack_asan" -pthread -lm
            AV_BRC=$?
        fi
        if [[ ${AV_BRC} -eq 0 ]]; then
            "${BUILD_DIR}/test_v41_av_video_pack_asan" > "${BUILD_DIR}/av_video.log" 2>&1
            AV_RRC=$?
            if [[ ${AV_RRC} -eq 0 ]]; then
                tail -n 10 "${BUILD_DIR}/av_video.log"
            else
                grep -n -E "ERROR:|SUMMARY:|runtime error:|#[0-9]+ |FAIL" "${BUILD_DIR}/av_video.log" | head -n 45 || true
            fi
            AV_SUM="$(grep -E "passed|failed|PASS|FAIL|ERROR:|runtime error:" "${BUILD_DIR}/av_video.log" | tail -n 3 | tr '\n' ' ')"
            record_result "test_v41_av_video_pack" "${AV_RRC}" "${AV_SUM}"
        else
            record_result "test_v41_av_video_pack" "${AV_BRC}" "compile/link failed"
        fi
    fi
    set -e
fi

# 6. tests/fuzz/fuzz_containers_and_http.c (Standalone ASan+UBSan + optional libFuzzer)
if suite_enabled "fuzz"; then
    echo "--- [6/6] ASan+UBSan: tests/fuzz/fuzz_containers_and_http.c ---"
    set +e
    build_host_objs
    build_img_objs
    build_ocr_objs
    build_audio_objs

    # Compile DSP host-ref objects for container/dequant fuzzing
    DSP_OBJ_DIR="${BUILD_DIR}/obj_dsp"
    DSP_FUZZ_SRCS=(
        "${ROOT_DIR}/dsp/q4_fitq_ops.c"
        "${ROOT_DIR}/dsp/q4_matmul.c"
        "${ROOT_DIR}/dsp/q4_engine.c"
        "${ROOT_DIR}/dsp/deltanet_hmx.c"
        "${ROOT_DIR}/dsp/qsa_attn.c"
        "${ROOT_DIR}/dsp/moe_fused.c"
        "${ROOT_DIR}/dsp/spec_draft.c"
        "${ROOT_DIR}/dsp/vision_vit.c"
    )
    DSP_FUZZ_CFLAGS="${SAN_FLAGS} -D_POSIX_C_SOURCE=200809L -Wall -Wextra -Wno-unused-parameter -Wno-missing-field-initializers -Wno-unused-function -I${ROOT_DIR}/dsp -I${ROOT_DIR}/include"
    echo "[asan-gate] Compiling dsp/ host-ref objects (${#DSP_FUZZ_SRCS[@]} TUs)..."
    compile_parallel "${DSP_OBJ_DIR}" "${DSP_FUZZ_CFLAGS}" "${DSP_FUZZ_SRCS[@]}"

    # Compile bounded FITQ32 dequant bridge for Target 0 fuzzing
    # shellcheck disable=SC2086
    "${CC}" ${SAN_FLAGS} -Wall -Wextra -Werror -Wno-unknown-pragmas -DQ4_HOST_REF \
        -I"${ROOT_DIR}/include" -I"${ROOT_DIR}/dsp" \
        -I"${ROOT_DIR}/hw_quant/engram" \
        -c "${ROOT_DIR}/tools/hf_intelligence_eval/q4_dequant_bridge.c" \
        -o "${BUILD_DIR}/q4_dequant_bridge.c.o"

    # Link all core objects EXCEPT http_server.c.o (which is #included directly
    # inside fuzz_containers_and_http.c to fuzz static HTTP/JSON parsers).
    FUZZ_LINK_OBJS=()
    for s in "${HOST_CORE_SRCS[@]}" "${DEQ_SRCS[@]}"; do
        if [[ "$(basename "${s}")" == "http_server.c" ]]; then continue; fi
        FUZZ_LINK_OBJS+=("${HOST_OBJ_DIR}/$(basename "${s}").o")
    done
    for s in "${DSP_FUZZ_SRCS[@]}"; do
        FUZZ_LINK_OBJS+=("${DSP_OBJ_DIR}/$(basename "${s}").o")
    done
    FUZZ_LINK_OBJS+=("${BUILD_DIR}/q4_dequant_bridge.c.o")
    FUZZ_LINK_OBJS+=(
        "${IMG_OBJ_DIR}/q4_img_loader.c.o"
        "${IMG_OBJ_DIR}/q4_img_math.c.o"
        "${IMG_OBJ_DIR}/q4_img_flux2k_v8.c.o"
        "${IMG_OBJ_DIR}/q4_img_scheduler.c.o"
        "${IMG_OBJ_DIR}/q4_img_vae.c.o"
        "${IMG_OBJ_DIR}/q4_img_fastrpc.c.o"
    )
    for s in "${OCR_CORE_SRCS[@]}"; do
        FUZZ_LINK_OBJS+=("${OCR_OBJ_DIR}/$(basename "${s}").o")
    done
    for s in "${AUDIO_CORE_SRCS[@]}"; do
        FUZZ_LINK_OBJS+=("${AUDIO_OBJ_DIR}/$(basename "${s}").o")
    done

    FUZZ_CFLAGS="${SAN_FLAGS} -Wall -Wextra -Wno-unused-function -DHARMONY_FUZZ_STANDALONE \
        -I${ROOT_DIR}/src -I${GEN_INC} -I${ROOT_DIR}/include -I${ROOT_DIR}/dsp_img \
        -I${ROOT_DIR}/src_audio -I${ROOT_DIR}/src_ocr -I${ROOT_DIR}/src_img \
        ${DEQ_FLAGS} -DQ4_CPU_REF -DQ4_NO_ASM"

    # shellcheck disable=SC2086
    "${CC}" ${FUZZ_CFLAGS} -c "${ROOT_DIR}/tests/fuzz/fuzz_containers_and_http.c" \
        -o "${BUILD_DIR}/fuzz_containers_and_http.c.o"
    BUILD_RC=$?
    if [[ ${BUILD_RC} -eq 0 ]]; then
        # shellcheck disable=SC2086
        "${CC}" ${LINK_SAN_FLAGS} "${BUILD_DIR}/fuzz_containers_and_http.c.o" "${FUZZ_LINK_OBJS[@]}" \
            -o "${BUILD_DIR}/fuzz_containers_and_http_asan" -pthread -lm -ldl
        BUILD_RC=$?
    fi

    if [[ ${BUILD_RC} -eq 0 ]]; then
        if [[ "${CONTINUE_ON_ERROR}" == "1" && "${FUZZ_TARGET}" == "all" ]]; then
            # Run each of the 10 targets separately so a crash in one target does
            # not mask findings in the remaining targets during triage!
            for tid in 0 1 2 3 4 5 6 7 8 9; do
                "${BUILD_DIR}/fuzz_containers_and_http_asan" --target "${tid}" --iters "${FUZZ_ITERS}" \
                    > "${BUILD_DIR}/fuzz_t${tid}.log" 2>&1
                TRC=$?
                if [[ ${TRC} -eq 0 ]]; then
                    grep -E "FUZZ PASS|FUZZ SUMMARY" "${BUILD_DIR}/fuzz_t${tid}.log" || true
                    SUMMARY="$(grep -E "FUZZ PASS" "${BUILD_DIR}/fuzz_t${tid}.log" | head -n 1)"
                else
                    grep -E "FUZZ PASS|FUZZ SUMMARY|\[FAIL\]|AddressSanitizer|LeakSanitizer|SUMMARY:|runtime error:|#[0-5] " \
                        "${BUILD_DIR}/fuzz_t${tid}.log" | head -n 30 || true
                    SUMMARY="$(grep -E "AddressSanitizer|LeakSanitizer|runtime error:|\[FAIL\]" "${BUILD_DIR}/fuzz_t${tid}.log" | head -n 2 | tr '\n' ' ')"
                fi
                record_result "fuzz_target_${tid}" "${TRC}" "${SUMMARY}"
            done
        else
            "${BUILD_DIR}/fuzz_containers_and_http_asan" --target "${FUZZ_TARGET}" --iters "${FUZZ_ITERS}" \
                > "${BUILD_DIR}/fuzz.log" 2>&1
            RUN_RC=$?
            grep -E "FUZZ PASS|FUZZ SUMMARY|\[FAIL\]|AddressSanitizer|LeakSanitizer|SUMMARY:|runtime error:|#[0-5] " \
                "${BUILD_DIR}/fuzz.log" | head -n 45 || true
            SUMMARY="$(grep -E "FUZZ SUMMARY|AddressSanitizer|LeakSanitizer|runtime error:|\[FAIL\]" "${BUILD_DIR}/fuzz.log" | head -n 3 | tr '\n' ' ')"
            record_result "fuzz_containers_and_http" "${RUN_RC}" "${SUMMARY}"
        fi
    else
        record_result "fuzz_containers_and_http" "${BUILD_RC}" "compile/link failed"
    fi

    # Optional real libFuzzer smoke run (when --libfuzzer-runs > 0 and clang is available)
    if [[ "${LIBFUZZER_RUNS}" -gt 0 ]]; then
        if command -v clang >/dev/null 2>&1; then
            echo "--- [libFuzzer] clang -fsanitize=fuzzer,address,undefined (-runs=${LIBFUZZER_RUNS}) ---"
            LF_DIR="${BUILD_DIR}/libfuzzer"
            mkdir -p "${LF_DIR}"
            LF_SAN="-std=c11 -O1 -g -fno-omit-frame-pointer -fsanitize=fuzzer-no-link,address,undefined"
            LF_OBJS=()
            for s in "${HOST_CORE_SRCS[@]}" "${DEQ_SRCS[@]}"; do
                if [[ "$(basename "${s}")" == "http_server.c" ]]; then continue; fi
                obj="${LF_DIR}/host_$(basename "${s}").o"
                # shellcheck disable=SC2086
                clang ${LF_SAN} -Wall -Wextra -Wno-unused-function -I"${ROOT_DIR}/src" -I"${GEN_INC}" \
                    -I"${ROOT_DIR}/include" ${DEQ_FLAGS} -DQ4_CPU_REF -DQ4_NO_ASM -c "${s}" -o "${obj}"
                LF_OBJS+=("${obj}")
            done
            for s in "${DSP_FUZZ_SRCS[@]}"; do
                obj="${LF_DIR}/dsp_$(basename "${s}").o"
                # shellcheck disable=SC2086
                clang ${LF_SAN} -D_POSIX_C_SOURCE=200809L -Wall -Wextra -Wno-unused-parameter -Wno-missing-field-initializers -Wno-unused-function \
                    -I"${ROOT_DIR}/dsp" -I"${ROOT_DIR}/include" -c "${s}" -o "${obj}"
                LF_OBJS+=("${obj}")
            done
            # shellcheck disable=SC2086
            clang ${LF_SAN} -Wall -Wextra -Wno-unknown-pragmas -DQ4_HOST_REF \
                -I"${ROOT_DIR}/include" -I"${ROOT_DIR}/dsp" \
                -I"${ROOT_DIR}/hw_quant/engram" \
                -c "${ROOT_DIR}/tools/hf_intelligence_eval/q4_dequant_bridge.c" -o "${LF_DIR}/q4_dequant_bridge.c.o"
            LF_OBJS+=("${LF_DIR}/q4_dequant_bridge.c.o")
            for s in q4_img_loader.c q4_img_math.c q4_img_flux2k_v8.c q4_img_scheduler.c q4_img_vae.c q4_img_fastrpc.c; do
                obj="${LF_DIR}/${s}.o"
                # shellcheck disable=SC2086
                clang ${LF_SAN} -Wall -Wextra -I"${ROOT_DIR}/src_img" -I"${ROOT_DIR}/include" -I"${ROOT_DIR}/dsp_img" \
                    -c "${ROOT_DIR}/src_img/${s}" -o "${obj}"
                LF_OBJS+=("${obj}")
            done
            for s in "${OCR_CORE_SRCS[@]}"; do
                obj="${LF_DIR}/ocr_$(basename "${s}").o"
                # shellcheck disable=SC2086
                clang ${LF_SAN} -Wall -Wextra -I"${ROOT_DIR}/src_ocr" -I"${ROOT_DIR}/include" -I"${ROOT_DIR}/dsp_img" \
                    -c "${s}" -o "${obj}"
                LF_OBJS+=("${obj}")
            done
            for s in "${AUDIO_CORE_SRCS[@]}"; do
                obj="${LF_DIR}/audio_$(basename "${s}").o"
                # shellcheck disable=SC2086
                clang ${LF_SAN} -Wall -Wextra -I"${ROOT_DIR}/src_audio" -c "${s}" -o "${obj}"
                LF_OBJS+=("${obj}")
            done

            # shellcheck disable=SC2086
            clang -std=c11 -O1 -g -fno-omit-frame-pointer -fsanitize=fuzzer,address,undefined \
                -Wall -Wextra -Wno-unused-function \
                -I"${ROOT_DIR}/src" -I"${GEN_INC}" -I"${ROOT_DIR}/include" -I"${ROOT_DIR}/dsp_img" \
                -I"${ROOT_DIR}/src_audio" -I"${ROOT_DIR}/src_ocr" -I"${ROOT_DIR}/src_img" \
                ${DEQ_FLAGS} -DQ4_CPU_REF -DQ4_NO_ASM \
                "${ROOT_DIR}/tests/fuzz/fuzz_containers_and_http.c" "${LF_OBJS[@]}" \
                -o "${LF_DIR}/fuzz_libfuzzer" -pthread -lm -ldl
            LF_BUILD_RC=$?
            if [[ ${LF_BUILD_RC} -eq 0 ]]; then
                "${LF_DIR}/fuzz_libfuzzer" -runs="${LIBFUZZER_RUNS}" -max_len=8192 \
                    > "${BUILD_DIR}/libfuzzer.log" 2>&1
                LF_RUN_RC=$?
                tail -n 15 "${BUILD_DIR}/libfuzzer.log"
                record_result "libfuzzer_smoke" "${LF_RUN_RC}" "runs=${LIBFUZZER_RUNS}"
            else
                record_result "libfuzzer_smoke" "${LF_BUILD_RC}" "clang libFuzzer build failed"
            fi
        else
            echo "[asan-gate] WARN: --libfuzzer-runs requested but clang not found on PATH" >&2
        fi
    fi
    set -e
fi

echo "========================================================================"
echo "[asan-gate] SUMMARY (total_fails=${TOTAL_FAILS})"
for line in "${RESULTS[@]}"; do
    echo "  ${line}"
done
echo "========================================================================"
exit "${TOTAL_FAILS}"
