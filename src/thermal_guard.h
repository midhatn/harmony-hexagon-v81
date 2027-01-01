/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * thermal_guard.h - Cancel-aware NDK AThermalManager guard (dlopen-only),
 *                   RAM-tiered ZRAM-safe watermarks, exact .q4rm dense probe,
 *                   non-Prime worker pinning, and KMP_BLOCKTIME=0 runtime init.
 *
 * Clean-room C11 module with 0 extra DT_NEEDED dependencies:
 *   - Dynamically resolves AThermal_acquireManager / AThermal_getCurrentThermalStatus /
 *     AThermal_releaseManager via dlopen("libandroid.so", RTLD_LAZY) + dlsym().
 *   - 0 ms overhead below SEVERE (status < 3); cancel-interruptible cooldown
 *     (<= 5 ms wakeup latency) at >= SEVERE.
 *   - RAM-tiered /proc/meminfo MemAvailable hysteresis watermarks preventing ZRAM storms.
 *   - Exact .q4rm header + tensor directory dense-byte probe (no file-size heuristics).
 *   - Heterogeneous SoC non-Prime CPU pinning + nice(+4) for background I/O workers.
 */
#ifndef Q4_THERMAL_GUARD_H
#define Q4_THERMAL_GUARD_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdatomic.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Canonical Android NDK AThermalStatus enum values */
#define Q4_THERMAL_NONE       0
#define Q4_THERMAL_LIGHT      1
#define Q4_THERMAL_MODERATE   2
#define Q4_THERMAL_SEVERE     3
#define Q4_THERMAL_CRITICAL   4
#define Q4_THERMAL_EMERGENCY  5
#define Q4_THERMAL_SHUTDOWN   6

#define Q4_THERMAL_POLL_SLICE_MS        5u
#define Q4_THERMAL_DEFAULT_POLL_MS    250u
#define Q4_THERMAL_SEVERE_COOLDOWN_MS  50u
#define Q4_THERMAL_CRIT_COOLDOWN_MS   200u
#define Q4_THERMAL_EMERG_COOLDOWN_MS  500u

/* Proactive 10-second predictive thermal headroom pacing (API 31+ AThermal_getThermalHeadroom).
 * Android rate-limits getThermalHeadroom to ~1 Hz (faster calls may return NaN), so real NDK
 * headroom polls enforce a >= Q4_THERMAL_HEADROOM_MIN_POLL_MS (1000 ms) cache window. */
#define Q4_THERMAL_HEADROOM_FORECAST_SEC     10
#define Q4_THERMAL_HEADROOM_DEFAULT_POLL_MS  1500u
#define Q4_THERMAL_HEADROOM_MIN_POLL_MS      1000u
#define Q4_THERMAL_HEADROOM_WARN_THRESH      0.85f
#define Q4_THERMAL_HEADROOM_CLIFF_THRESH     0.95f
#define Q4_THERMAL_PROACTIVE_WARN_MS         10u
#define Q4_THERMAL_PROACTIVE_CLIFF_MS        25u

/* v4.2.1 4-Tier Decoupled CDSP Thermal Headroom Ladder (Bus-MAX / Core-Stepped):
 *   Steps CDSP core & HMX clocks smoothly via Q4_OP_SET_POWER_MODE (set_power=FALSE,
 *   set_clock=TRUE) while keeping LPDDR5X bus_params=MAX + CENG=MAX BEFORE hitting
 *   thermal-engine cliff throttling. Downward hysteresis prevents tier ping-pong. */
#define Q4_THERMAL_LADDER_T1_THRESH          0.72f
#define Q4_THERMAL_LADDER_T2_THRESH          0.85f
#define Q4_THERMAL_LADDER_T3_THRESH          0.96f
#define Q4_THERMAL_LADDER_HYSTERESIS         0.04f

/* Mobiinfer #820/#830: 13-second sustained THERMAL_STATUS_CRITICAL transient hysteresis.
 * Prevents instant hard-unload on short skin/SoC hotspots (< 13 s); only authorizes
 * hard-unload once CRITICAL persists continuously for >= 13,000 ms (or immediate EMERGENCY). */
#define Q4_THERMAL_CRITICAL_UNLOAD_HYSTERESIS_MS 13000ULL

/* Portable CDSP power_mode mirror values (kept 1:1 with dsp/q4_dcvs.h Q4_POWER_MODE_*) */
#define Q4_THERMAL_CDSP_MODE_TURBO           1u
#define Q4_THERMAL_CDSP_MODE_DECODE_BW_OPT   3u
#define Q4_THERMAL_CDSP_MODE_T1              4u
#define Q4_THERMAL_CDSP_MODE_T2              5u
#define Q4_THERMAL_CDSP_MODE_T3              6u

typedef enum q4_thermal_cdsp_tier {
    Q4_THERMAL_CDSP_TIER_0_BURST = 0, /* hr < 0.72: MAX (prefill) or DECODE_BW_OPT (decode) */
    Q4_THERMAL_CDSP_TIER_1_WARM  = 1, /* 0.72..0.85: Bus=MAX, Core=TURBO, HMX=NOM_PLUS (0 sleep) */
    Q4_THERMAL_CDSP_TIER_2_HOT   = 2, /* 0.85..0.96: Bus=MAX, Core=NOM_PLUS, HMX=NOM (off-Prime) */
    Q4_THERMAL_CDSP_TIER_3_CLIFF = 3  /* >=0.96 or SEVERE: Bus=TURBO, Core=NOM, sleep safety floor */
} q4_thermal_cdsp_tier_t;

typedef struct q4_thermal_cdsp_plan {
    q4_thermal_cdsp_tier_t tier;
    uint32_t               cdsp_power_mode;   /* Maps 1:1 to dsp/q4_dcvs.h Q4_POWER_MODE_* */
    uint32_t               fallback_sleep_ms; /* 0 ms on T0..T2 when decoupled CDSP active; safety floor on T3 */
    bool                   prefer_non_prime;  /* true on T2/T3: keep Oryon workers off Prime cores */
    bool                   release_gpu_peel;  /* true on T2/T3: shed Adreno Pass-B before thermal cliff */
    bool                   tier_changed;      /* true iff tier or power_mode changed since previous plan */
} q4_thermal_cdsp_plan_t;

typedef int32_t (*q4_thermal_cdsp_mode_cb_t)(uint32_t cdsp_power_mode, void *user);

typedef enum q4_thermal_wait_rc {
    Q4_THERMAL_OK        = 0, /* Below SEVERE (0 ms) or cooldown completed cleanly */
    Q4_THERMAL_COOLED    = 1, /* Slept full cooldown window cleanly */
    Q4_THERMAL_CANCELLED = 2  /* Cooldown interrupted immediately by cancel flag/cb */
} q4_thermal_wait_rc_t;

typedef bool (*q4_thermal_cancel_cb_t)(void *user);

typedef struct q4_thermal_guard q4_thermal_guard_t;

typedef struct q4_thermal_guard_stats {
    bool     ndk_loaded;          /* true iff libandroid.so AThermal_* status symbols resolved */
    int32_t  last_status;         /* Last observed AThermalStatus (0..6) */
    uint64_t checks;              /* Total check_and_cooldown calls */
    uint64_t cooldown_events;     /* Number of cooldown sleeps entered (reactive or proactive) */
    uint64_t cancel_breaks;       /* Number of cooldowns interrupted by cancellation */
    uint64_t total_sleep_ms;      /* Cumulative cooldown milliseconds slept */
    /* v4.1 additive predictive thermal headroom telemetry (API 31+ AThermal_getThermalHeadroom) */
    bool     headroom_ndk_loaded; /* true iff AThermal_getThermalHeadroom resolved via dlsym */
    float    last_headroom_10s;   /* Last observed 10s headroom (>=0.0f), or NAN if unavailable */
    uint64_t headroom_polls;      /* Number of live/mock 10s headroom queries executed */
    uint64_t proactive_events;    /* Number of proactive pacing sleeps triggered by headroom alone */
    /* v4.2.1 additive 4-tier decoupled CDSP ladder telemetry */
    uint32_t last_cdsp_tier;       /* Last q4_thermal_cdsp_tier_t (0..3) */
    uint32_t last_cdsp_power_mode; /* Last planned/dispatched Q4_POWER_MODE_* */
    uint64_t cdsp_tier_transitions;/* Number of CDSP thermal-ladder mode changes */
} q4_thermal_guard_stats_t;

q4_thermal_guard_t *q4_thermal_guard_create(void);
void                q4_thermal_guard_destroy(q4_thermal_guard_t *g);

/* Configure poll cache interval and cooldown durations (ms). 0 keeps default for cooldowns. */
void q4_thermal_guard_configure(q4_thermal_guard_t *g,
                                uint32_t poll_interval_ms,
                                uint32_t severe_ms,
                                uint32_t critical_ms,
                                uint32_t emergency_ms);

/* Configure proactive 10-second predictive headroom pacing (API 31+ AThermal_getThermalHeadroom).
 * - poll_interval_ms: cache window between real NDK headroom queries (0 keeps existing;
 *   non-zero values are clamped to >= Q4_THERMAL_HEADROOM_MIN_POLL_MS to avoid Android's
 *   < 1 Hz NaN rate limit).
 * - warn_thresh / cliff_thresh: headroom thresholds in (0, 1] with warn_thresh < cliff_thresh
 *   (<= 0 or non-finite keeps existing; inverted pairs are ignored fail-closed).
 * - warn_ms / cliff_ms: proactive pacing durations in ms (0 keeps existing). */
void q4_thermal_guard_configure_headroom(q4_thermal_guard_t *g,
                                         uint32_t poll_interval_ms,
                                         float warn_thresh,
                                         float cliff_thresh,
                                         uint32_t warn_ms,
                                         uint32_t cliff_ms);

/* Mock/override status for deterministic testing (-1 restores real dlopen NDK polling). */
void q4_thermal_guard_set_mock_status(q4_thermal_guard_t *g, int32_t mock_status);

/* Mock/override 10s predictive thermal headroom for deterministic testing.
 * Pass a finite value >= 0.0f to inject mock headroom; pass NAN or a negative value
 * to disable the mock and restore live dlopen NDK polling (or clean NAN fallback). */
void q4_thermal_guard_set_mock_headroom(q4_thermal_guard_t *g, float mock_headroom_10s);

/* Query current thermal status (cached within poll_interval_ms; <20 ns fast path). */
int32_t q4_thermal_guard_status(q4_thermal_guard_t *g);

/* Query 10-second predictive thermal headroom via API 31+ AThermal_getThermalHeadroom(mgr, 10).
 * Cached within headroom_poll_interval_ms (>= 1000 ms for live NDK). Returns a finite value
 * >= 0.0f (where 1.0f indicates forecasted SEVERE throttling within 10 s), or NAN when
 * unavailable, unsupported (API < 31 / non-Android), or rate-limited (clean fallback). */
float q4_thermal_guard_headroom_10s(q4_thermal_guard_t *g);

/* Pure helper: compute recommended proactive cooldown (ms) for a 10s headroom reading
 * against the guard's configured thresholds. Returns 0 when headroom is NAN, negative,
 * or below warn_thresh. */
uint32_t q4_thermal_guard_proactive_cooldown_ms(const q4_thermal_guard_t *g,
                                                float headroom_10s);

/* Pure helper (v4.2.1): evaluate 4-tier decoupled CDSP thermal headroom ladder with
 * 0.04f downward hysteresis and reactive AThermalStatus floors (MODERATE >= T1,
 * SEVERE >= T3). Cleanly degrades to reactive status alone when headroom_10s is NAN. */
q4_thermal_cdsp_tier_t q4_thermal_guard_eval_cdsp_tier(int32_t thermal_status,
                                                       float headroom_10s,
                                                       q4_thermal_cdsp_tier_t prev_tier);

/* Bind optional callback invoked on CDSP thermal-ladder mode transitions (pass NULL to unbind). */
void q4_thermal_guard_set_cdsp_cb(q4_thermal_guard_t *g,
                                  q4_thermal_cdsp_mode_cb_t cb,
                                  void *user);

/* Evaluate live/mock thermal status + 10s headroom and compute the decoupled CDSP
 * Bus-MAX / Core-Stepped plan. Invokes the bound CDSP callback ONLY when the target
 * power_mode changes (zero RPC spam). */
void q4_thermal_guard_plan_cdsp(q4_thermal_guard_t *g,
                                bool is_decode_phase,
                                q4_thermal_cdsp_plan_t *out);

/* Check reactive thermal status AND proactive 10s thermal headroom; returns Q4_THERMAL_OK
 * immediately (0 ms) if status < SEVERE and headroom is unavailable (NaN) or below warn_thresh.
 * Otherwise sleeps max(status_cooldown_ms, proactive_cooldown_ms) in <= 5 ms cancel-interruptible
 * slices checking cancel_flag and cancel_cb; returns Q4_THERMAL_CANCELLED immediately on abort. */
q4_thermal_wait_rc_t q4_thermal_guard_check_and_cooldown(q4_thermal_guard_t *g,
                                                         const _Atomic bool *cancel_flag,
                                                         q4_thermal_cancel_cb_t cancel_cb,
                                                         void *cancel_user,
                                                         uint32_t *out_slept_ms);

void q4_thermal_guard_get_stats(const q4_thermal_guard_t *g,
                                q4_thermal_guard_stats_t *out);

/* Mobiinfer #820/#830: Evaluate whether THERMAL_STATUS_CRITICAL has persisted continuously
 * for >= Q4_THERMAL_CRITICAL_UNLOAD_HYSTERESIS_MS (13,000 ms) before authorizing hard-unload.
 * Returns true immediately for >= EMERGENCY, false for transient CRITICAL < 13 s, and resets
 * cleanly whenever status drops below CRITICAL. Thread-safe; accepts explicit monotonic now_ms. */
bool q4_thermal_guard_should_hard_unload(q4_thermal_guard_t *g,
                                         int32_t thermal_status,
                                         uint64_t now_ms,
                                         uint64_t *out_sustained_ms_opt);

/* Reset sustained CRITICAL hysteresis window (e.g., on model reload/resume). */
void q4_thermal_guard_reset_critical_hysteresis(q4_thermal_guard_t *g);

/* ============================================================================
 * RAM-Tiered ZRAM-Safe Hysteresis Watermarks (/proc/meminfo MemAvailable)
 * ============================================================================ */
#define Q4_MEM_TIER_16GB_MIN_MB        14500.0 /* 16 GB phones report ~14.8-15.6 GiB MemTotal */
#define Q4_MEM_WM_16GB_LOW_MB           1200.0
#define Q4_MEM_WM_16GB_HIGH_MB          1800.0
#define Q4_MEM_WM_12GB_LOW_MB            950.0
#define Q4_MEM_WM_12GB_HIGH_MB          1450.0
#define Q4_MEM_WM_STREAM_KV_LOW_MB      1600.0
#define Q4_MEM_WM_STREAM_KV_HIGH_MB     2400.0

typedef struct q4_mem_watermarks {
    double low_mb;          /* Enter pressure / trim below this MemAvailable */
    double high_mb;         /* Exit pressure / resume caching at or above this MemAvailable */
    bool   is_16gb_plus;    /* True if MemTotal >= 14500 MiB */
    bool   streaming_kv;    /* True if streaming 128K KV floor applied */
} q4_mem_watermarks_t;

void q4_mem_watermarks_for_tier(double mem_total_mb,
                                bool streaming_kv,
                                q4_mem_watermarks_t *out);

bool q4_mem_watermark_eval(double mem_avail_mb,
                           const q4_mem_watermarks_t *wm,
                           bool prev_under_pressure);

/* ============================================================================
 * Exact .q4rm Header + Tensor Directory Dense-Byte Probe (0 heuristics!)
 * ============================================================================ */
typedef struct q4_rm_dense_probe {
    uint64_t exact_resident_dense_bytes; /* Sum of resident dense trunk + lm_head (+ MTP dense) bytes */
    uint64_t trunk_dense_bytes;          /* Resident trunk dense tensors (excl. lm_head/embd/MTP) */
    uint64_t lm_head_bytes;              /* output.weight bytes */
    uint64_t mtp_dense_bytes;            /* blk.40 MTP dense bytes */
    uint64_t odirect_stream_bytes;       /* O_DIRECT streamed tensors (e.g. token_embd -> 0 RAM) */
    uint64_t hdr_dense_data_bytes;       /* Header dense_data_bytes field */
    uint64_t hdr_expert_data_bytes;      /* Header expert_data_bytes field (paged T1/T2/UFS) */
    uint64_t file_total_bytes;           /* Actual file size on disk (for audit comparison only) */
    uint32_t n_resident_tensors;         /* Count of resident dense descriptors summed */
    uint32_t n_streamed_tensors;         /* Count of O_DIRECT streamed descriptors excluded */
    bool     used_tensor_dir;            /* true if summed directly from q4_tensor_desc_t[] */
} q4_rm_dense_probe_t;

/* Reads canonical .q4rm header + tensor directory to compute exact resident dense bytes.
 * Returns 0 on success, -1 on I/O or invalid magic/header. Never uses file-size heuristics! */
int q4_rm_probe_exact_dense_bytes(const char *q4rm_path, q4_rm_dense_probe_t *out);

/* ============================================================================
 * Non-Prime & cpu0-IRQ-Safe Worker Pinning + nice(+4) + KMP_BLOCKTIME=0 Init
 * ============================================================================ */

/* Pure helper: given max_freq_khz[0..n_cpus-1], returns bitmask of non-Prime cores
 * (excluding highest-frequency Prime cores when heterogeneous) AND excludes cpu0
 * (Linux IRQ core) whenever n_cpus >= 4 and >= 2 eligible cores remain. */
uint64_t q4_cpu_build_non_prime_mask(const uint64_t *max_freq_khz, uint32_t n_cpus);

/* Pure helper (#1519): returns IRQ-safe compute bitmask keeping Prime cores eligible
 * while strictly avoiding cpu0 whenever n_cpus >= 4 (graceful fallback on n_cpus < 4). */
uint64_t q4_cpu_build_irq_safe_mask(uint32_t n_cpus);

/* Detects online CPU max frequencies from /sys/devices/system/cpu and returns cached mask. */
uint64_t q4_cpu_detect_non_prime_mask(uint32_t *out_n_cpus);

/* Pins calling thread to non-Prime + cpu0-avoiding cores (when n_cpus >= 4) and sets
 * nice(+4) when is_io_worker is true so background I/O/prefetch avoids UI jank & cpu0 IRQs.
 * Returns 0 on success/no-op, -1 only on unexpected error. */
int q4_thread_pin_non_prime(bool is_io_worker);

/* Pins hot compute/sampler/streamer calling thread off cpu0 when n_cpus >= 4 while keeping
 * all other online cores (including Prime cores) eligible. Graceful no-op on n_cpus < 4. */
int q4_thread_pin_avoid_cpu0(void);

/* Idempotent runtime environment setup: sets KMP_BLOCKTIME=0 (if unset) so OpenMP/libomp
 * threads do not spin-wait on big/Prime cores between decode steps. */
void q4_runtime_init_env(void);

#ifdef __cplusplus
}
#endif

#endif /* Q4_THERMAL_GUARD_H */
