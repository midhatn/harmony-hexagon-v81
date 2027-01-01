#!/usr/bin/env sh
# SPDX-License-Identifier: Apache-2.0
# termux_launch.sh - Harmony v4.1+ Qwen4-35B-A3B Android 16 Termux & adb shell launcher
#
# Android 16 SELinux + native F2FS layout:
#   - Executables (q4-npu, libq4_dsp_skel.so):  $HOME/harmony/
#   - Large weights (.q4rm/.q4e2/.q4d/.q4v):    $HOME/harmony/models/ (native F2FS, 0 FUSE O_DIRECT overhead!)
#     (falls back to /sdcard/Android/data/com.termux/files/harmony/ if weights exist there,
#      or /data/local/tmp/q4 when invoked from adb shell)
#
# CRITICAL Android 16 Termux rule:
#   NEVER put /vendor/lib64 into LD_LIBRARY_PATH inside Termux!
#   q4-npu embeds RUNPATH=[/vendor/lib64] to load SP-HAL libcdsprpc.so cleanly.
#   Set ONLY ADSP_LIBRARY_PATH="$SKEL_DIR;/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp".
set -eu

SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"

is_termux() {
    [ -n "${PREFIX:-}" ] && [ -d "${PREFIX}/bin" ]
}

# ---- Locate executable binary & DSP skeleton ----
HARMONY_BIN_DIR="${HARMONY_HOME:-${HOME:-/data/local/tmp}/harmony}"
BIN="${HARMONY_BIN:-${Q4_BIN:-}}"
if [ -z "${BIN}" ]; then
    for cand in \
        "${HARMONY_BIN_DIR}/q4-npu" \
        "${SCRIPT_DIR}/q4-npu" \
        "${SCRIPT_DIR}/../src/build/q4-npu" \
        "/data/local/tmp/q4/q4-npu"; do
        if [ -x "${cand}" ]; then
            BIN="${cand}"
            break
        fi
    done
fi

SKEL_DIR="${HARMONY_SKEL_DIR:-${Q4_SKEL_DIR:-}}"
if [ -z "${SKEL_DIR}" ]; then
    for cand in \
        "${HARMONY_BIN_DIR}" \
        "$([ -n "${BIN}" ] && dirname -- "${BIN}" || printf '%s' "${SCRIPT_DIR}")" \
        "/data/local/tmp/q4"; do
        if [ -f "${cand}/libq4_dsp_skel.so" ]; then
            SKEL_DIR="${cand}"
            break
        fi
    done
fi
if [ -z "${SKEL_DIR}" ]; then
    SKEL_DIR="${HARMONY_BIN_DIR}"
fi

# ---- Configure Android 16 Hexagon FastRPC environment ----
export ADSP_LIBRARY_PATH="${SKEL_DIR};/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp"
export CDSP_LIBRARY_PATH="${ADSP_LIBRARY_PATH}"

# Strip /vendor/lib64 from LD_LIBRARY_PATH in Termux so Android 16 linker namespace stays clean.
if is_termux && [ -n "${LD_LIBRARY_PATH:-}" ]; then
    CLEAN_LD=""
    OLD_IFS="${IFS}"
    IFS=":"
    for entry in ${LD_LIBRARY_PATH}; do
        case "${entry}" in
            ""|/vendor/lib64|/vendor/lib64/*) ;;
            *) CLEAN_LD="${CLEAN_LD:+${CLEAN_LD}:}${entry}" ;;
        esac
    done
    IFS="${OLD_IFS}"
    if [ -n "${CLEAN_LD}" ]; then
        export LD_LIBRARY_PATH="${CLEAN_LD}"
    else
        unset LD_LIBRARY_PATH
    fi
fi

# ---- Auto-locate weight directory & resolve latest assets in priority order ----
pick_first_glob() {
    # Usage: pick_first_glob <dir> <pattern>
    _dir="$1"
    _pat="$2"
    _best=""
    _cand_list=""
    _cnt=0
    # Sort version-descending under LC_ALL=C so newest versioned file
    # (e.g. V4_fitq_10g > V4_fitq_2g, V10 > V9) wins deterministically (#430).
    for _f in "${_dir}"/${_pat}; do
        if [ -f "${_f}" ]; then
            _best="${_f}"
            _cnt=$((_cnt + 1))
            if [ "${_cnt}" -eq 1 ]; then
                _cand_list="${_f}"
            else
                _cand_list="${_cand_list}
${_f}"
            fi
        fi
    done
    if [ "${_cnt}" -gt 1 ]; then
        if _sorted="$(printf '%s\n' "${_cand_list}" | LC_ALL=C sort -V -r 2>/dev/null)"; then
            _best="$(printf '%s\n' "${_sorted}" | sed -n '1p')"
        else
            _best="$(printf '%s\n' "${_cand_list}" | LC_ALL=C sort -r | sed -n '1p')"
        fi
    fi
    printf '%s' "${_best}"
}

dir_has_q4rm() {
    _d="$1"
    [ -d "${_d}" ] || return 1
    for _f in "${_d}"/*.q4rm; do
        [ -f "${_f}" ] && return 0
    done
    return 1
}

MODEL_DIR="${HARMONY_MODEL_DIR:-${Q4_MODEL_DIR:-}}"
if [ -z "${MODEL_DIR}" ]; then
    if is_termux; then
        for _d in \
            "${HARMONY_BIN_DIR}/models" \
            "${HARMONY_BIN_DIR}" \
            "/sdcard/Android/data/com.termux/files/harmony" \
            "/data/local/tmp/q4"; do
            if dir_has_q4rm "${_d}"; then
                MODEL_DIR="${_d}"
                break
            fi
        done
    else
        for _d in \
            "/data/local/tmp/q4" \
            "${HARMONY_BIN_DIR}/models" \
            "${HARMONY_BIN_DIR}" \
            "/sdcard/Android/data/com.termux/files/harmony"; do
            if dir_has_q4rm "${_d}"; then
                MODEL_DIR="${_d}"
                break
            fi
        done
    fi
    if [ -z "${MODEL_DIR}" ]; then
        if is_termux; then
            MODEL_DIR="${HARMONY_BIN_DIR}/models"
        else
            MODEL_DIR="/data/local/tmp/q4"
        fi
    fi
fi

MODEL_FILE=""
ENGRAM_FILE=""
DFLASH2_FILE=""
DFLY2_FILE=""
LMHEAD_W2_FILE=""
LMHEAD_W2_ORPHAN=""
VISION_FILE=""
PROFILE_FILE=""
TOK_FILE=""
EXPERT_PERM_FILE=""
ACE_GSP_FILE=""
FRSPEC_FILE=""
WARMSEED_FILE=""
QURAN_DB_FILE=""

format_url_host() {
    case "$1" in
        *:*)
            case "$1" in
                \[*\]) printf '%s' "$1" ;;
                *)     printf '[%s]' "$1" ;;
            esac
            ;;
        *)
            printf '%s' "$1"
            ;;
    esac
}

q4sc_sidecar_ready() {
    [ -f "$1" ] && [ -r "$1" ] && [ -f "$1.json" ] && [ -s "$1.json" ] && [ -r "$1.json" ]
}

detect_assets() {
    MODEL_FILE=""
    ENGRAM_FILE=""
    DFLASH2_FILE=""
    DFLY2_FILE=""
    LMHEAD_W2_FILE=""
    LMHEAD_W2_ORPHAN=""
    VISION_FILE=""
    PROFILE_FILE=""
    TOK_FILE=""
    EXPERT_PERM_FILE=""
    ACE_GSP_FILE=""
    FRSPEC_FILE=""
    WARMSEED_FILE=""
    QURAN_DB_FILE=""
    [ -d "${MODEL_DIR}" ] || return 0

    # 1. Main .q4rm priority: Harmony V41 (v4.1) -> V8 -> V7 -> V6-B AC -> V5-A -> V4 -> V3_bal_11g -> *.q4rm
    for _mpat in \
        "Qwen4-35B-A3B-Harmony-V41*.q4rm" \
        "Qwen4-35B-A3B-Harmony-V8*.q4rm" \
        "Qwen4-35B-A3B-Harmony-V7*.q4rm" \
        "Qwen4-35B-A3B-Harmony-V6B*.q4rm" \
        "Qwen4-35B-A3B-Harmony-V5A*.q4rm" \
        "Qwen4-35B-A3B-Harmony-V4*.q4rm"; do
        MODEL_FILE="$(pick_first_glob "${MODEL_DIR}" "${_mpat}")"
        [ -n "${MODEL_FILE}" ] && break
    done
    if [ -z "${MODEL_FILE}" ] && [ -f "${MODEL_DIR}/qwen4_rm11_V3_bal_11g.q4rm" ]; then
        MODEL_FILE="${MODEL_DIR}/qwen4_rm11_V3_bal_11g.q4rm"
    fi
    if [ -z "${MODEL_FILE}" ]; then
        MODEL_FILE="$(pick_first_glob "${MODEL_DIR}" "*.q4rm")"
    fi

    # 2. Engram priority: engram_page4k_q4.q4e2 -> engram_page4k_i8.q4e2 -> engram_bf16.q4e
    if [ -f "${MODEL_DIR}/engram_page4k_q4.q4e2" ]; then
        ENGRAM_FILE="${MODEL_DIR}/engram_page4k_q4.q4e2"
    elif [ -f "${MODEL_DIR}/engram_page4k_i8.q4e2" ]; then
        ENGRAM_FILE="${MODEL_DIR}/engram_page4k_i8.q4e2"
    elif [ -f "${MODEL_DIR}/engram_bf16.q4e" ]; then
        ENGRAM_FILE="${MODEL_DIR}/engram_bf16.q4e"
    fi

    # 3. C2A 2-bit FWHT-128 LM-head sidecar (--lm-head-w2): trunk-matched & require companion .q4sc.json
    _model_base=""
    [ -n "${MODEL_FILE}" ] && _model_base="$(basename -- "${MODEL_FILE}")"
    _w2_cands=""
    case "${_model_base}" in
        *V41*|*v41*|*V4.1*|*v4.1*)
            _v41_w2_glob="$(pick_first_glob "${MODEL_DIR}" "lm_head_2bit_fwht128_v41*.q4sc")"
            if [ -n "${_v41_w2_glob}" ]; then
                if q4sc_sidecar_ready "${_v41_w2_glob}"; then
                    LMHEAD_W2_FILE="${_v41_w2_glob}"
                else
                    LMHEAD_W2_ORPHAN="${_v41_w2_glob}"
                fi
            fi
            _w2_cands="lm_head_2bit_fwht128_v41.q4sc lm_head_2bit_fwht128.q4sc"
            ;;
        *V8*|*v8*|*V7*|*v7*)
            _w2_cands="lm_head_2bit_fwht128_v41.q4sc lm_head_2bit_fwht128_v8.q4sc lm_head_2bit_fwht128_v7.q4sc lm_head_2bit_fwht128.q4sc"
            ;;
        *V6B*|*v6b*|*V6-B*|*v6-b*)
            _w2_cands="lm_head_2bit_fwht128_v6b.q4sc lm_head_2bit_fwht128.q4sc"
            ;;
        *V5A*|*v5a*|*V5-A*|*v5-a*)
            _w2_cands="lm_head_2bit_fwht128_v5a.q4sc lm_head_2bit_fwht128.q4sc"
            ;;
        *)
            _w2_cands="lm_head_2bit_fwht128_v41.q4sc lm_head_2bit_fwht128.q4sc"
            ;;
    esac
    if [ -z "${LMHEAD_W2_FILE}" ]; then
        for _wc in ${_w2_cands}; do
            _wp="${MODEL_DIR}/${_wc}"
            if q4sc_sidecar_ready "${_wp}"; then
                LMHEAD_W2_FILE="${_wp}"
                break
            elif [ -f "${_wp}" ] && [ -z "${LMHEAD_W2_ORPHAN}" ]; then
                LMHEAD_W2_ORPHAN="${_wp}"
            fi
        done
    fi

    # 4. DFlash2 drafter (--dflash2): v4.1 OceanZ GU64 -> dflash2_v41* -> legacy V6-B -> OceanZ -> dflash2*.q4d
    DFLASH2_FILE="$(pick_first_glob "${MODEL_DIR}" "dflash2_v41_oceanz_gu64*.q4d")"
    if [ -z "${DFLASH2_FILE}" ]; then
        DFLASH2_FILE="$(pick_first_glob "${MODEL_DIR}" "dflash2_v41*.q4d")"
    fi
    if [ -z "${DFLASH2_FILE}" ]; then
        if [ -f "${MODEL_DIR}/dflash2_harmony_v6b_ac_swift_w4q8.q4d" ]; then
            DFLASH2_FILE="${MODEL_DIR}/dflash2_harmony_v6b_ac_swift_w4q8.q4d"
        elif [ -f "${MODEL_DIR}/dflash2_v6b_ac_swift_fitq_t4_hmx20.q4d" ]; then
            DFLASH2_FILE="${MODEL_DIR}/dflash2_v6b_ac_swift_fitq_t4_hmx20.q4d"
        elif [ -f "${MODEL_DIR}/dflash2_oceanz_hvx_w4q8.q4d" ]; then
            DFLASH2_FILE="${MODEL_DIR}/dflash2_oceanz_hvx_w4q8.q4d"
        else
            DFLASH2_FILE="$(pick_first_glob "${MODEL_DIR}" "dflash2*.q4d")"
        fi
    fi

    # 5. DFly2 zero-KV QSA drafter (--dfly2): Shisuiki v2 -> dfly2*.q4d
    if [ -f "${MODEL_DIR}/dfly2_shisuiki_v2_hc3_w4.q4d" ]; then
        DFLY2_FILE="${MODEL_DIR}/dfly2_shisuiki_v2_hc3_w4.q4d"
    else
        DFLY2_FILE="$(pick_first_glob "${MODEL_DIR}" "dfly2*.q4d")"
    fi

    # 6. Vision encoder: qwen4_vision_q8.q4v -> *.q4v
    if [ -f "${MODEL_DIR}/qwen4_vision_q8.q4v" ]; then
        VISION_FILE="${MODEL_DIR}/qwen4_vision_q8.q4v"
    else
        VISION_FILE="$(pick_first_glob "${MODEL_DIR}" "*.q4v")"
    fi

    # 7. Expert frequency profile & tokenizer
    if [ -f "${MODEL_DIR}/expert_profile_40x256.q4p" ]; then
        PROFILE_FILE="${MODEL_DIR}/expert_profile_40x256.q4p"
    elif [ -f "${MODEL_DIR}/expert_freq_40x256.q4p" ]; then
        PROFILE_FILE="${MODEL_DIR}/expert_freq_40x256.q4p"
    fi
    if [ -f "${MODEL_DIR}/tokenizer.q4t" ]; then
        TOK_FILE="${MODEL_DIR}/tokenizer.q4t"
    fi

    # 8. v4.1 Core Sidecars (.q4ep expert perm, q4ac_*.bin ACE GSP, .q4vp FR-Spec, .q4ws PLE warm-seed, .q4qr Quran DB)
    _model_stem=""
    if [ -n "${_model_base}" ]; then
        _model_stem="${_model_base%.q4rm}"
        if [ -f "${MODEL_DIR}/${_model_stem}.q4ep" ]; then
            EXPERT_PERM_FILE="${MODEL_DIR}/${_model_stem}.q4ep"
        fi
    fi
    if [ -z "${EXPERT_PERM_FILE}" ]; then
        for _eppat in "expert_perm_v41*.q4ep" "expert_perm_v7*.q4ep" "expert_perm*.q4ep" "*.q4ep"; do
            EXPERT_PERM_FILE="$(pick_first_glob "${MODEL_DIR}" "${_eppat}")"
            [ -n "${EXPERT_PERM_FILE}" ] && break
        done
    fi
    ACE_GSP_FILE="$(pick_first_glob "${MODEL_DIR}" "q4ac_*.bin")"
    FRSPEC_FILE="$(pick_first_glob "${MODEL_DIR}" "*.q4vp")"
    WARMSEED_FILE="$(pick_first_glob "${MODEL_DIR}" "*.q4ws")"
    QURAN_DB_FILE="$(pick_first_glob "${MODEL_DIR}" "*.q4qr")"
}

run_q4_npu() {
    if [ -z "${BIN}" ] || [ ! -x "${BIN}" ]; then
        echo "[harmony] ERROR: q4-npu executable not found (checked ${HARMONY_BIN_DIR}/q4-npu and /data/local/tmp/q4/q4-npu)." >&2
        echo "[harmony] Run scripts/termux_install_harmony.sh first." >&2
        exit 1
    fi
    detect_assets
    if [ -z "${MODEL_FILE}" ]; then
        echo "[harmony] ERROR: no .q4rm weight file found in ${MODEL_DIR}." >&2
        echo "[harmony] Place weights in ${HARMONY_BIN_DIR}/models/ (native F2FS recommended) or set HARMONY_MODEL_DIR." >&2
        exit 1
    fi

    # Export env-configured v4.1 sidecars only when not explicitly overridden by the caller
    if [ -n "${EXPERT_PERM_FILE}" ] && [ -z "${Q4_EXPERT_PERM+x}" ]; then
        export Q4_EXPERT_PERM="${EXPERT_PERM_FILE}"
    fi
    if [ -n "${ACE_GSP_FILE}" ] && [ -z "${Q4_ACE_GSP_PATH+x}" ]; then
        export Q4_ACE_GSP_PATH="${ACE_GSP_FILE}"
    fi
    if [ -n "${QURAN_DB_FILE}" ] && [ -z "${HARMONY_QURAN_DB+x}" ]; then
        export HARMONY_QURAN_DB="${QURAN_DB_FILE}"
    fi

    # Build argument list safely preserving spaces via positional parameters
    _user_count=$#
    [ -n "${MODEL_FILE}" ]     && set -- "$@" --model "${MODEL_FILE}"
    [ -n "${ENGRAM_FILE}" ]    && set -- "$@" --engram "${ENGRAM_FILE}"
    [ -n "${TOK_FILE}" ]       && set -- "$@" --tokenizer "${TOK_FILE}"
    [ -n "${LMHEAD_W2_FILE}" ] && set -- "$@" --lm-head-w2 "${LMHEAD_W2_FILE}"
    [ -n "${DFLASH2_FILE}" ]   && set -- "$@" --dflash2 "${DFLASH2_FILE}"
    [ -n "${DFLY2_FILE}" ]     && set -- "$@" --dfly2 "${DFLY2_FILE}"
    [ -n "${VISION_FILE}" ]    && set -- "$@" --vision "${VISION_FILE}"
    [ -n "${PROFILE_FILE}" ]   && set -- "$@" --expert-profile "${PROFILE_FILE}"
    [ -n "${FRSPEC_FILE}" ]    && set -- "$@" --frspec-vocab "${FRSPEC_FILE}"
    [ -n "${WARMSEED_FILE}" ]  && set -- "$@" --engram-warmseed "${WARMSEED_FILE}"

    # Rotate detected defaults BEFORE user args so user flags override defaults cleanly!
    _total=$#
    _def_count=$((_total - _user_count))
    _i=0
    while [ "${_i}" -lt "${_user_count}" ]; do
        _arg="$1"
        shift
        set -- "$@" "${_arg}"
        _i=$((_i + 1))
    done
    exec "${BIN}" "$@"
}

cmd_usage() {
    cat <<'EOF'
Harmony Qwen4-35B-A3B Hexagon v81 Launcher (Termux & adb shell)

Usage:
  harmony serve [--lan] [--port 8080] [--api-key KEY] [q4-npu flags...]
  harmony chat [q4-npu flags...]
  harmony status [--host 127.0.0.1] [--port 8080]
  harmony doctor [--port 8080]
  harmony help

Environment overrides:
  HARMONY_HOME       Executable/skel dir (default: $HOME/harmony)
  HARMONY_MODEL_DIR  Weight directory (default: $HOME/harmony/models, fallback /sdcard/Android/data/com.termux/files/harmony)
  HARMONY_API_KEY    Optional Bearer key for /v1/* endpoints
EOF
}

generate_api_key() {
    if command -v python3 >/dev/null 2>&1; then
        python3 -c 'import secrets; print(secrets.token_hex(24))'
        return 0
    fi
    if [ -r /dev/urandom ] && command -v od >/dev/null 2>&1; then
        head -c 24 /dev/urandom | od -An -tx1 | tr -d ' \n'
        printf '\n'
        return 0
    fi
    if command -v openssl >/dev/null 2>&1; then
        openssl rand -hex 24
        return 0
    fi
    return 1
}

cmd_serve() {
    HOST="${HARMONY_HOST:-127.0.0.1}"
    PORT="${HARMONY_PORT:-8080}"
    API_KEY="${HARMONY_API_KEY:-}"
    API_KEY_AUTO=0
    ALLOW_UNAUTH_LAN=0
    WAKE_HELD=0

    # Parse launcher flags while preserving exact order of extra q4-npu flags
    _orig_n=$#
    _seen=0
    while [ "${_seen}" -lt "${_orig_n}" ]; do
        case "$1" in
            --lan)
                HOST="0.0.0.0"
                shift
                _seen=$((_seen + 1))
                ;;
            --allow-unauth-lan)
                ALLOW_UNAUTH_LAN=1
                shift
                _seen=$((_seen + 1))
                ;;
            --host)
                [ $((_orig_n - _seen)) -ge 2 ] || { echo "[harmony] ERROR: --host requires a value" >&2; exit 2; }
                HOST="$2"
                shift 2
                _seen=$((_seen + 2))
                ;;
            --port)
                [ $((_orig_n - _seen)) -ge 2 ] || { echo "[harmony] ERROR: --port requires a value" >&2; exit 2; }
                PORT="$2"
                shift 2
                _seen=$((_seen + 2))
                ;;
            --api-key)
                [ $((_orig_n - _seen)) -ge 2 ] || { echo "[harmony] ERROR: --api-key requires a value" >&2; exit 2; }
                API_KEY="$2"
                shift 2
                _seen=$((_seen + 2))
                ;;
            *)
                _a="$1"
                shift
                set -- "$@" "${_a}"
                _seen=$((_seen + 1))
                ;;
        esac
    done

    # Fail closed on non-loopback LAN bind: require or auto-generate a Bearer API key
    case "${HOST}" in
        127.0.0.1|localhost|::1) ;;
        *)
            if [ -z "${API_KEY}" ] && [ "${ALLOW_UNAUTH_LAN}" -ne 1 ]; then
                API_KEY="$(generate_api_key || true)"
                if [ -z "${API_KEY}" ]; then
                    echo "[harmony] ERROR: non-loopback host (${HOST}) requires --api-key <KEY> or HARMONY_API_KEY" >&2
                    exit 2
                fi
                API_KEY_AUTO=1
            fi
            ;;
    esac

    if is_termux && command -v termux-wake-lock >/dev/null 2>&1; then
        termux-wake-lock >/dev/null 2>&1 || true
        WAKE_HELD=1
        trap 'termux-wake-unlock >/dev/null 2>&1 || true' EXIT INT TERM
    fi

    detect_assets
    URL_HOST="$(format_url_host "${HOST}")"
    echo "[harmony] Starting OpenAI API + Web UI"
    echo "[harmony]   Binary       : ${BIN:-<missing>}"
    echo "[harmony]   Model        : ${MODEL_FILE:-<missing>}"
    echo "[harmony]   Engram       : ${ENGRAM_FILE:-none}"
    echo "[harmony]   LM-Head W2   : ${LMHEAD_W2_FILE:-none}"
    echo "[harmony]   DFlash2      : ${DFLASH2_FILE:-none}"
    echo "[harmony]   DFly2        : ${DFLY2_FILE:-none}"
    echo "[harmony]   Vision       : ${VISION_FILE:-none}"
    echo "[harmony]   Expert Perm  : ${EXPERT_PERM_FILE:-none}"
    echo "[harmony]   ACE GSP      : ${ACE_GSP_FILE:-none}"
    echo "[harmony]   FR-Spec      : ${FRSPEC_FILE:-none}"
    echo "[harmony]   PLE WarmSeed : ${WARMSEED_FILE:-none}"
    echo "[harmony]   Quran DB     : ${QURAN_DB_FILE:-none}"
    echo "[harmony]   Web UI       : http://${URL_HOST}:${PORT}/"
    if [ "${HOST}" = "0.0.0.0" ]; then
        echo "[harmony]   OpenAI Base  : http://127.0.0.1:${PORT}/v1  (LAN enabled on 0.0.0.0:${PORT})"
    else
        echo "[harmony]   OpenAI Base  : http://${URL_HOST}:${PORT}/v1"
    fi
    if [ -n "${API_KEY}" ]; then
        if [ "${API_KEY_AUTO}" -eq 1 ]; then
            echo "[harmony]   Auth         : auto-generated LAN Bearer API key: ${API_KEY}"
        else
            echo "[harmony]   Auth         : Bearer API key enabled"
        fi
    else
        echo "[harmony]   Auth         : open (loopback-only or explicit --allow-unauth-lan)"
    fi

    # Pass API key via HARMONY_API_KEY env var (never in q4-npu argv / /proc/<pid>/cmdline!)
    if [ -n "${API_KEY}" ]; then
        export HARMONY_API_KEY="${API_KEY}"
    fi
    set -- --serve --host "${HOST}" --port "${PORT}" "$@"
    if [ -n "${DFLASH2_FILE}" ] && [ -n "${DFLY2_FILE}" ]; then
        set -- --spec auto "$@"
    elif [ -n "${DFLASH2_FILE}" ]; then
        set -- --spec dflash2 "$@"
    elif [ -n "${DFLY2_FILE}" ]; then
        set -- --spec dfly2 "$@"
    fi

    if [ "${WAKE_HELD}" -eq 1 ]; then
        ( run_q4_npu "$@" )
        rc=$?
        termux-wake-unlock >/dev/null 2>&1 || true
        exit "${rc}"
    else
        run_q4_npu "$@"
    fi
}

cmd_chat() {
    detect_assets
    if [ -n "${DFLASH2_FILE}" ] && [ -n "${DFLY2_FILE}" ]; then
        set -- --spec auto -i "$@"
    elif [ -n "${DFLASH2_FILE}" ]; then
        set -- --spec dflash2 -i "$@"
    elif [ -n "${DFLY2_FILE}" ]; then
        set -- --spec dfly2 -i "$@"
    else
        set -- -i "$@"
    fi
    run_q4_npu "$@"
}

cmd_status() {
    HOST="${HARMONY_HOST:-127.0.0.1}"
    PORT="${HARMONY_PORT:-8080}"
    while [ $# -gt 0 ]; do
        case "$1" in
            --host)
                [ $# -ge 2 ] || { echo "[harmony] ERROR: --host requires a value" >&2; exit 2; }
                HOST="$2"; shift 2
                ;;
            --port)
                [ $# -ge 2 ] || { echo "[harmony] ERROR: --port requires a value" >&2; exit 2; }
                PORT="$2"; shift 2
                ;;
            *) shift ;;
        esac
    done
    URL_HOST="$(format_url_host "${HOST}")"
    URL="http://${URL_HOST}:${PORT}/api/stats"
    HURL="http://${URL_HOST}:${PORT}/v1/health"
    if command -v curl >/dev/null 2>&1; then
        echo "[harmony] Health (${HURL}):"
        curl -fsS --max-time 3 "${HURL}" || { echo "[harmony] Server not reachable at ${URL_HOST}:${PORT}" >&2; exit 1; }
        echo ""
        echo "[harmony] Stats (${URL}):"
        if [ -n "${HARMONY_API_KEY:-}" ]; then
            _esc_key="$(printf '%s' "${HARMONY_API_KEY}" | tr -d '\r\n' | sed 's/\\/\\\\/g; s/"/\\"/g')"
            printf 'header = "Authorization: Bearer %s"\n' "${_esc_key}" | curl -fsS --max-time 3 -K - "${URL}"
        else
            curl -fsS --max-time 3 "${URL}"
        fi
        echo ""
    elif command -v python3 >/dev/null 2>&1; then
        python3 - "${HURL}" "${URL}" <<'PYEOF'
import os, sys, urllib.request
hurl, surl = sys.argv[1], sys.argv[2]
key = os.environ.get("HARMONY_API_KEY", "")
hdrs = {"Authorization": f"Bearer {key}"} if key else {}
for lbl, u in [("Health", hurl), ("Stats", surl)]:
    req = urllib.request.Request(u, headers=hdrs if lbl == "Stats" else {})
    with urllib.request.urlopen(req, timeout=3) as r:
        print(f"[harmony] {lbl} ({u}):\n{r.read().decode('utf-8', 'replace')}")
PYEOF
    else
        echo "[harmony] ERROR: install curl (pkg install curl) or python3 to query ${URL}" >&2
        exit 1
    fi
}

cmd_doctor() {
    PORT="${HARMONY_PORT:-8080}"
    while [ $# -gt 0 ]; do
        case "$1" in
            --port)
                [ $# -ge 2 ] || { echo "[harmony] ERROR: --port requires a value" >&2; exit 2; }
                PORT="$2"; shift 2
                ;;
            *) shift ;;
        esac
    done

    detect_assets
    ENV_KIND="adb shell"
    is_termux && ENV_KIND="Termux"
    OK=1

    echo "=== Harmony Qwen4-35B-A3B Doctor (${ENV_KIND}) ==="
    if [ -n "${BIN}" ] && [ -x "${BIN}" ]; then
        echo "  [OK]   q4-npu binary       : ${BIN}"
    else
        echo "  [FAIL] q4-npu binary       : not found in ${HARMONY_BIN_DIR}/q4-npu"
        OK=0
    fi

    if [ -f "${SKEL_DIR}/libq4_dsp_skel.so" ]; then
        echo "  [OK]   DSP skeleton        : ${SKEL_DIR}/libq4_dsp_skel.so"
    else
        echo "  [WARN] DSP skeleton        : libq4_dsp_skel.so not found in ${SKEL_DIR}"
        OK=0
    fi

    DEV_NODE=""
    for _dev in "/dev/adsprpc-smd" "/dev/fastrpc-cdsp" "/dev/fastrpc-cdsp-secure"; do
        if [ -e "${_dev}" ] && [ -r "${_dev}" ] && [ -w "${_dev}" ]; then
            DEV_NODE="${_dev}"
            break
        fi
    done
    if [ -z "${DEV_NODE}" ]; then
        for _dev in "/dev/adsprpc-smd" "/dev/fastrpc-cdsp" "/dev/fastrpc-cdsp-secure"; do
            if [ -e "${_dev}" ]; then
                DEV_NODE="${_dev}"
                break
            fi
        done
    fi
    if [ -n "${DEV_NODE}" ]; then
        if [ -r "${DEV_NODE}" ] && [ -w "${DEV_NODE}" ]; then
            echo "  [OK]   FastRPC device      : ${DEV_NODE} (rw)"
        else
            echo "  [WARN] FastRPC device      : ${DEV_NODE} present (check rw permissions)"
        fi
    else
        echo "  [WARN] FastRPC device      : /dev/adsprpc-smd not found (non-Snapdragon host or sandbox)"
    fi

    echo "  [OK]   ADSP_LIBRARY_PATH   : ${ADSP_LIBRARY_PATH}"
    if is_termux; then
        case ":${LD_LIBRARY_PATH:-}:" in
            *:/vendor/lib64:*)
                echo "  [FAIL] LD_LIBRARY_PATH     : contains /vendor/lib64 (forbidden on Android 16 Termux!)"
                OK=0
                ;;
            *)
                echo "  [OK]   LD_LIBRARY_PATH     : clean (relies on q4-npu RUNPATH=[/vendor/lib64])"
                ;;
        esac
    fi

    if [ -r "/proc/meminfo" ]; then
        MEM_TOT_KB="$(awk '/^MemTotal:/ {print $2; exit}' /proc/meminfo 2>/dev/null || echo 0)"
        MEM_AV_KB="$(awk '/^MemAvailable:/ {print $2; exit}' /proc/meminfo 2>/dev/null || echo 0)"
        MEM_TOT_MB=$((MEM_TOT_KB / 1024))
        MEM_AV_MB=$((MEM_AV_KB / 1024))
        echo "  [OK]   System Memory       : MemAvailable=${MEM_AV_MB} MiB / MemTotal=${MEM_TOT_MB} MiB"
    fi

    echo "  [INFO] Weight directory    : ${MODEL_DIR}"
    if [ -n "${MODEL_FILE}" ]; then
        echo "  [OK]   Main model (.q4rm)  : ${MODEL_FILE}"
    else
        echo "  [FAIL] Main model (.q4rm)  : not found in ${MODEL_DIR}"
        OK=0
    fi
    echo "  [INFO] Engram (.q4e2/.q4e) : ${ENGRAM_FILE:-not found}"
    if [ -n "${LMHEAD_W2_FILE}" ]; then
        echo "  [OK]   LM-Head W2 (.q4sc)  : ${LMHEAD_W2_FILE}"
    elif [ -n "${LMHEAD_W2_ORPHAN}" ]; then
        echo "  [WARN] LM-Head W2 (.q4sc)  : skipped orphan ${LMHEAD_W2_ORPHAN} (missing non-empty .q4sc.json)"
    else
        echo "  [INFO] LM-Head W2 (.q4sc)  : not found"
    fi
    echo "  [INFO] DFlash2 (.q4d)      : ${DFLASH2_FILE:-not found}"
    echo "  [INFO] DFly2 (.q4d)        : ${DFLY2_FILE:-not found}"
    echo "  [INFO] Vision (.q4v)       : ${VISION_FILE:-not found}"
    echo "  [INFO] Profile (.q4p)      : ${PROFILE_FILE:-not found}"
    echo "  [INFO] Tokenizer (.q4t)    : ${TOK_FILE:-not found}"
    echo "  [INFO] Expert Perm (.q4ep) : ${EXPERT_PERM_FILE:-not found}"
    echo "  [INFO] ACE GSP (q4ac_*.bin): ${ACE_GSP_FILE:-not found}"
    echo "  [INFO] FR-Spec (.q4vp)     : ${FRSPEC_FILE:-not found}"
    echo "  [INFO] PLE WarmSeed (.q4ws): ${WARMSEED_FILE:-not found}"
    echo "  [INFO] Quran DB (.q4qr)    : ${QURAN_DB_FILE:-not found}"
    echo ""
    echo "  OpenAI Base URL            : http://127.0.0.1:${PORT}/v1"
    echo "  Web UI URL                 : http://127.0.0.1:${PORT}/"
    echo "  Health Endpoint            : http://127.0.0.1:${PORT}/v1/health"
    [ "${OK}" -eq 1 ] && return 0 || return 1
}

SUBCMD="${1:-serve}"
case "${SUBCMD}" in
    serve)
        [ $# -gt 0 ] && shift
        cmd_serve "$@"
        ;;
    chat)
        shift
        cmd_chat "$@"
        ;;
    status)
        shift
        cmd_status "$@"
        ;;
    doctor)
        shift
        cmd_doctor "$@"
        ;;
    help|-h|--help)
        cmd_usage
        ;;
    *)
        # Direct pass-through to q4-npu (e.g. harmony --bench ... or harmony -p "...")
        run_q4_npu "$@"
        ;;
esac
