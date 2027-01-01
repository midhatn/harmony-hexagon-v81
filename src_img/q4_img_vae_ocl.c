/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_img_vae_ocl.c — Zero-DT_NEEDED Adreno 840v2/850 OpenCL v10 Texture + Fused
 *                    Up2x + Subgroup GN32 + SFU + Recordable-Queue VAE Decoder
 *
 * Adreno 840 (a8xx_gen2, reg_size_vec4=128) optimizations for WanVAE & Flux2VAE:
 *   - 2x4 image2d_t Direct 3x3 Conv (k_vae_conv3x3_img2d_2x4) + dedicated 1x4
 *     conv_out kernel (k_vae_conv3x3_img2d_1x4): L1 TP texture cache read_imageh
 *     for both activations (2D channel-tiled to stay <=16384x16384) and weights
 *     (64-way wave broadcast, 0 LM, 0 barriers, FP16 inner mad -> FP32 outer acc).
 *   - Fused Nearest-2x Upsample + Conv3x3 via exact 2D 4-tap algebraic collapse
 *     (k_vae_up2x_conv3x3_img2d / _buf): 2.25x fewer MACs (16 vs 36/isub) &
 *     eliminates -416..576 MiB intermediate DRAM traffic.
 *   - Div-free / mask-free Subgroup GroupNorm32 (C%128==0 unmasked + sub_group
 *     reduce + zero-div shift/mul_hi affine) with direct write_imageh output.
 *   - Single-cycle SFU native_exp2 + native_recip for SiLU & mid_attn softmax
 *     (NaN-preserving so host fail-closed audit stays intact).
 *   - cl_qcom_recordable_queues full-graph recording & replay (auto-chunked to
 *     CL_DEVICE_RECORDABLE_QUEUE_MAX_SIZE, fail-closed live fallback).
 *   - Persistent CL_MEM_HOST_NO_ACCESS GPU scratch cache inside
 *     q4_img_vae_ocl_cache_t + zero redundant clFinish before blocking readback.
 *   - clSetPerfHintQCOM(NORMAL) idle step-down after init & after Stage-3 VAE.
 *   - 0 vendor DT_NEEDED via dynamic dlopen("libOpenCL.so").
 */

#define _GNU_SOURCE
#include "q4_img_runtime.h"

#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("no-dotprod,no-i8mm,no-fullfp16"))), apply_to = function)
#elif defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("arch=armv8-a")
#endif

#define Q4_WAN_VAE_SCALING_FACTOR 8.0064f
#define Q4_VAE_OCL_BIN_MAGIC      0x51345643u /* "Q4VC" */
#define Q4_VAE_OCL_BIN_VERSION    10u         /* v10: image2d_t 2x4 + fused up2x + sg GN32 + SFU + rec queues */
#define Q4_OCL_MAX_RECS           16u

/* ---- Minimal self-contained OpenCL 1.2 + QCOM extensions ABI (zero <CL/cl.h> dep) ---- */
typedef int32_t   ocl_int;
typedef uint32_t  ocl_uint;
typedef uint64_t  ocl_ulong;
typedef ocl_ulong ocl_bitfield;
typedef ocl_uint  ocl_bool;
typedef void     *ocl_platform_id;
typedef void     *ocl_device_id;
typedef void     *ocl_context;
typedef void     *ocl_command_queue;
typedef void     *ocl_mem;
typedef void     *ocl_program;
typedef void     *ocl_kernel;
typedef void     *ocl_event;
typedef void     *ocl_recording_qcom;

typedef struct ocl_image_format {
    ocl_uint image_channel_order;
    ocl_uint image_channel_data_type;
} ocl_image_format_t;

typedef struct ocl_image_desc {
    ocl_uint image_type;
    size_t   image_width;
    size_t   image_height;
    size_t   image_depth;
    size_t   image_array_size;
    size_t   image_row_pitch;
    size_t   image_slice_pitch;
    ocl_uint num_mip_levels;
    ocl_uint num_samples;
    ocl_mem  buffer;
} ocl_image_desc_t;

#define OCL_SUCCESS                    0
#define OCL_FALSE                      0u
#define OCL_TRUE                       1u
#define OCL_DEVICE_TYPE_GPU            (1ULL << 2)
#define OCL_DEVICE_MAX_COMPUTE_UNITS   0x1002u
#define OCL_DEVICE_MAX_WORK_GROUP_SIZE 0x1004u
#define OCL_DEVICE_MAX_MEM_ALLOC_SIZE  0x1010u
#define OCL_DEVICE_IMAGE2D_MAX_WIDTH   0x1011u
#define OCL_DEVICE_IMAGE2D_MAX_HEIGHT  0x1012u
#define OCL_DEVICE_IMAGE_SUPPORT       0x1016u
#define OCL_DEVICE_GLOBAL_MEM_SIZE     0x101Fu
#define OCL_DEVICE_NAME                0x102Bu
#define OCL_DEVICE_EXTENSIONS          0x1030u
#define OCL_DEVICE_OPENCL_C_VERSION    0x103Du
#define OCL_PROGRAM_BINARY_SIZES       0x1165u
#define OCL_PROGRAM_BINARIES           0x1166u
#define OCL_PROGRAM_BUILD_LOG          0x1183u
#define OCL_CONTEXT_PLATFORM           0x1084
#define OCL_CONTEXT_PERF_HINT_QCOM     0x40C2
#define OCL_PERF_HINT_HIGH_QCOM        0x40C3u
#define OCL_PERF_HINT_NORMAL_QCOM      0x40C4u
#define OCL_PERF_HINT_LOW_QCOM         0x40C5u
#define OCL_CONTEXT_PRIORITY_HINT_QCOM 0x40C9
#define OCL_PRIORITY_HINT_HIGH_QCOM    0x40CA
#define OCL_QUEUE_RECORDABLE_QCOM      (1ULL << 30)
#define OCL_DEVICE_RECORDABLE_MAX_QCOM 0x41DEu

#define OCL_MEM_READ_WRITE             (1ULL << 0)
#define OCL_MEM_WRITE_ONLY             (1ULL << 1)
#define OCL_MEM_READ_ONLY              (1ULL << 2)
#define OCL_MEM_COPY_HOST_PTR          (1ULL << 5)
#define OCL_MEM_HOST_WRITE_ONLY        (1ULL << 7)
#define OCL_MEM_HOST_READ_ONLY         (1ULL << 8)
#define OCL_MEM_HOST_NO_ACCESS         (1ULL << 9)

#define OCL_RGBA                       0x10B5u
#define OCL_HALF_FLOAT                 0x10DDu
#define OCL_MEM_OBJECT_IMAGE2D         0x10F1u

typedef ocl_int (*fn_clGetPlatformIDs)(ocl_uint, ocl_platform_id *, ocl_uint *);
typedef ocl_int (*fn_clGetDeviceIDs)(ocl_platform_id, ocl_bitfield, ocl_uint, ocl_device_id *, ocl_uint *);
typedef ocl_int (*fn_clGetDeviceInfo)(ocl_device_id, ocl_uint, size_t, void *, size_t *);
typedef ocl_context (*fn_clCreateContext)(const intptr_t *, ocl_uint, const ocl_device_id *,
                                          void (*)(const char *, const void *, size_t, void *),
                                          void *, ocl_int *);
typedef ocl_int (*fn_clReleaseContext)(ocl_context);
typedef ocl_command_queue (*fn_clCreateCommandQueue)(ocl_context, ocl_device_id, ocl_bitfield, ocl_int *);
typedef ocl_int (*fn_clReleaseCommandQueue)(ocl_command_queue);
typedef ocl_mem (*fn_clCreateBuffer)(ocl_context, ocl_bitfield, size_t, void *, ocl_int *);
typedef ocl_mem (*fn_clCreateImage)(ocl_context, ocl_bitfield, const ocl_image_format_t *,
                                    const ocl_image_desc_t *, void *, ocl_int *);
typedef ocl_int (*fn_clReleaseMemObject)(ocl_mem);
typedef ocl_program (*fn_clCreateProgramWithSource)(ocl_context, ocl_uint, const char **, const size_t *, ocl_int *);
typedef ocl_program (*fn_clCreateProgramWithBinary)(ocl_context, ocl_uint, const ocl_device_id *,
                                                    const size_t *, const unsigned char **,
                                                    ocl_int *, ocl_int *);
typedef ocl_int (*fn_clGetProgramInfo)(ocl_program, ocl_uint, size_t, void *, size_t *);
typedef ocl_int (*fn_clBuildProgram)(ocl_program, ocl_uint, const ocl_device_id *, const char *,
                                     void (*)(ocl_program, void *), void *);
typedef ocl_int (*fn_clGetProgramBuildInfo)(ocl_program, ocl_device_id, ocl_uint, size_t, void *, size_t *);
typedef ocl_int (*fn_clReleaseProgram)(ocl_program);
typedef ocl_kernel (*fn_clCreateKernel)(ocl_program, const char *, ocl_int *);
typedef ocl_int (*fn_clReleaseKernel)(ocl_kernel);
typedef ocl_int (*fn_clSetKernelArg)(ocl_kernel, ocl_uint, size_t, const void *);
typedef ocl_int (*fn_clEnqueueReadBuffer)(ocl_command_queue, ocl_mem, ocl_bool, size_t, size_t,
                                          void *, ocl_uint, const ocl_event *, ocl_event *);
typedef ocl_int (*fn_clEnqueueWriteBuffer)(ocl_command_queue, ocl_mem, ocl_bool, size_t, size_t,
                                           const void *, ocl_uint, const ocl_event *, ocl_event *);
typedef ocl_int (*fn_clEnqueueNDRangeKernel)(ocl_command_queue, ocl_kernel, ocl_uint,
                                             const size_t *, const size_t *, const size_t *,
                                             ocl_uint, const ocl_event *, ocl_event *);
typedef ocl_int (*fn_clFlush)(ocl_command_queue);
typedef ocl_int (*fn_clFinish)(ocl_command_queue);
typedef void *(*fn_clGetExtensionFunctionAddressForPlatform)(ocl_platform_id, const char *);
typedef ocl_int (*fn_clSetPerfHintQCOM)(ocl_context, ocl_uint);
typedef ocl_recording_qcom (*fn_clNewRecordingQCOM)(ocl_command_queue, ocl_int *);
typedef ocl_int (*fn_clEndRecordingQCOM)(ocl_recording_qcom);
typedef ocl_int (*fn_clReleaseRecordingQCOM)(ocl_recording_qcom);
typedef ocl_int (*fn_clEnqueueRecordingQCOM)(ocl_command_queue, ocl_recording_qcom,
                                             size_t, const void *,
                                             size_t, const void *,
                                             size_t, const void *,
                                             size_t, const void *,
                                             ocl_uint, const ocl_event *, ocl_event *);

typedef struct ocl_api {
    void                                       *dl;
    fn_clGetPlatformIDs                         GetPlatformIDs;
    fn_clGetDeviceIDs                           GetDeviceIDs;
    fn_clGetDeviceInfo                          GetDeviceInfo;
    fn_clCreateContext                          CreateContext;
    fn_clReleaseContext                         ReleaseContext;
    fn_clCreateCommandQueue                     CreateCommandQueue;
    fn_clReleaseCommandQueue                    ReleaseCommandQueue;
    fn_clCreateBuffer                           CreateBuffer;
    fn_clCreateImage                            CreateImage;
    fn_clReleaseMemObject                       ReleaseMemObject;
    fn_clCreateProgramWithSource                CreateProgramWithSource;
    fn_clCreateProgramWithBinary                CreateProgramWithBinary;
    fn_clGetProgramInfo                         GetProgramInfo;
    fn_clBuildProgram                           BuildProgram;
    fn_clGetProgramBuildInfo                    GetProgramBuildInfo;
    fn_clReleaseProgram                         ReleaseProgram;
    fn_clCreateKernel                           CreateKernel;
    fn_clReleaseKernel                          ReleaseKernel;
    fn_clSetKernelArg                           SetKernelArg;
    fn_clEnqueueReadBuffer                      EnqueueReadBuffer;
    fn_clEnqueueWriteBuffer                     EnqueueWriteBuffer;
    fn_clEnqueueNDRangeKernel                   EnqueueNDRangeKernel;
    fn_clFlush                                  Flush;
    fn_clFinish                                 Finish;
    fn_clGetExtensionFunctionAddressForPlatform GetExtAddr;
    fn_clSetPerfHintQCOM                        SetPerfHintQCOM;
    fn_clNewRecordingQCOM                       NewRecordingQCOM;
    fn_clEndRecordingQCOM                       EndRecordingQCOM;
    fn_clReleaseRecordingQCOM                   ReleaseRecordingQCOM;
    fn_clEnqueueRecordingQCOM                   EnqueueRecordingQCOM;
} ocl_api_t;

static bool ocl_load_api(ocl_api_t *a) {
    memset(a, 0, sizeof(*a));
    static const char *const k_paths[3] = {
        "/vendor/lib64/libOpenCL.so",
        "/system/vendor/lib64/libOpenCL.so",
        "libOpenCL.so"
    };
    for (int i = 0; i < 3 && !a->dl; i++) {
        a->dl = dlopen(k_paths[i], RTLD_NOW | RTLD_LOCAL);
    }
    if (!a->dl) return false;

#define LOAD_SYM(field, name) do {                                        \
    void *sym_ = dlsym(a->dl, name);                                      \
    if (!sym_) { dlclose(a->dl); memset(a, 0, sizeof(*a)); return false; }\
    memcpy(&a->field, &sym_, sizeof(sym_));                               \
} while (0)
#define LOAD_OPT(field, name) do {                                        \
    void *sym_ = dlsym(a->dl, name);                                      \
    if (sym_) memcpy(&a->field, &sym_, sizeof(sym_));                     \
} while (0)

    LOAD_SYM(GetPlatformIDs,          "clGetPlatformIDs");
    LOAD_SYM(GetDeviceIDs,            "clGetDeviceIDs");
    LOAD_SYM(GetDeviceInfo,           "clGetDeviceInfo");
    LOAD_SYM(CreateContext,           "clCreateContext");
    LOAD_SYM(ReleaseContext,          "clReleaseContext");
    LOAD_SYM(CreateCommandQueue,      "clCreateCommandQueue");
    LOAD_SYM(ReleaseCommandQueue,     "clReleaseCommandQueue");
    LOAD_SYM(CreateBuffer,            "clCreateBuffer");
    LOAD_SYM(ReleaseMemObject,        "clReleaseMemObject");
    LOAD_SYM(CreateProgramWithSource, "clCreateProgramWithSource");
    LOAD_SYM(BuildProgram,            "clBuildProgram");
    LOAD_SYM(GetProgramBuildInfo,     "clGetProgramBuildInfo");
    LOAD_SYM(ReleaseProgram,          "clReleaseProgram");
    LOAD_SYM(CreateKernel,            "clCreateKernel");
    LOAD_SYM(ReleaseKernel,           "clReleaseKernel");
    LOAD_SYM(SetKernelArg,            "clSetKernelArg");
    LOAD_SYM(EnqueueReadBuffer,       "clEnqueueReadBuffer");
    LOAD_SYM(EnqueueNDRangeKernel,    "clEnqueueNDRangeKernel");
    LOAD_SYM(Flush,                   "clFlush");
    LOAD_SYM(Finish,                  "clFinish");

    LOAD_OPT(CreateImage,             "clCreateImage");
    LOAD_OPT(EnqueueWriteBuffer,      "clEnqueueWriteBuffer");
    LOAD_OPT(CreateProgramWithBinary, "clCreateProgramWithBinary");
    LOAD_OPT(GetProgramInfo,          "clGetProgramInfo");
    LOAD_OPT(GetExtAddr,              "clGetExtensionFunctionAddressForPlatform");
    LOAD_OPT(SetPerfHintQCOM,         "clSetPerfHintQCOM");
    LOAD_OPT(NewRecordingQCOM,        "clNewRecordingQCOM");
    LOAD_OPT(EndRecordingQCOM,        "clEndRecordingQCOM");
    LOAD_OPT(ReleaseRecordingQCOM,    "clReleaseRecordingQCOM");
    LOAD_OPT(EnqueueRecordingQCOM,    "clEnqueueRecordingQCOM");
#undef LOAD_SYM
#undef LOAD_OPT
    return true;
}

static void ocl_resolve_qcom_ext_fns(ocl_api_t *a, ocl_platform_id plat) {
    if (!a || !a->GetExtAddr || !plat) return;
#define RESOLVE_EXT(field, name) do {                                   \
    if (!a->field) {                                                    \
        void *sym_ = a->GetExtAddr(plat, name);                         \
        if (sym_) memcpy(&a->field, &sym_, sizeof(sym_));               \
    }                                                                   \
} while (0)
    RESOLVE_EXT(SetPerfHintQCOM,      "clSetPerfHintQCOM");
    RESOLVE_EXT(NewRecordingQCOM,     "clNewRecordingQCOM");
    RESOLVE_EXT(EndRecordingQCOM,     "clEndRecordingQCOM");
    RESOLVE_EXT(ReleaseRecordingQCOM, "clReleaseRecordingQCOM");
    RESOLVE_EXT(EnqueueRecordingQCOM, "clEnqueueRecordingQCOM");
#undef RESOLVE_EXT
}

/* Exact host IEEE-754 RNE FP32 -> FP16 (clamped finite +-65504, NaN -> 0) */
static inline uint16_t host_f32_to_fp16(float f) {
    if (!(f == f)) return 0u;
    if (f >  65504.0f) f =  65504.0f;
    if (f < -65504.0f) f = -65504.0f;
    uint32_t u = 0u;
    memcpy(&u, &f, sizeof(u));
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t exp  = (u >> 23) & 0xFFu;
    const uint32_t frac = u & 0x007FFFFFu;
    if (exp == 0u) return (uint16_t)sign;
    int32_t he = (int32_t)exp - 127 + 15;
    if (he <= 0) {
        if (he < -10) return (uint16_t)sign;
        const uint32_t m = frac | 0x00800000u;
        const uint32_t shift = (uint32_t)(14 - he);
        const uint32_t half_b = (1u << (shift - 1u));
        const uint32_t hm = (m + half_b - 1u + ((m >> shift) & 1u)) >> shift;
        return (uint16_t)(sign | hm);
    }
    if (he >= 31) return (uint16_t)(sign | 0x7BFFu);
    const uint32_t round_bit = 0x00001000u;
    uint32_t hf = (frac + round_bit - 1u + ((frac >> 13) & 1u)) >> 13;
    if (hf >= 0x0400u) {
        hf = 0u;
        he++;
        if (he >= 31) return (uint16_t)(sign | 0x7BFFu);
    }
    return (uint16_t)(sign | ((uint32_t)he << 10) | hf);
}

/* Compute power-of-2 channel-columns shift for 2D channel-tiled activation image2d_t:
 * packs up to (1 << sh) channels horizontally so width <= max_img_w for ALL layers! */
static uint32_t ocl_img2d_c4_x_shift(uint32_t c4, uint32_t w, uint32_t max_img_w) {
    if (w == 0u || max_img_w < w) return 0u;
    const uint32_t max_cols = max_img_w / w;
    uint32_t sh = 0u;
    while ((1u << (sh + 1u)) <= max_cols && (1u << sh) < c4 && sh < 15u) {
        sh++;
    }
    return sh;
}

static void ocl_img2d_dims_for_tensor(uint32_t c4, uint32_t h, uint32_t w,
                                      uint32_t max_img_w,
                                      uint32_t *out_iw, uint32_t *out_ih) {
    const uint32_t sh   = ocl_img2d_c4_x_shift(c4, w, max_img_w);
    const uint32_t cols = 1u << sh;
    const uint32_t used_cols = (c4 < cols) ? c4 : cols;
    const uint32_t rows = (c4 + cols - 1u) >> sh;
    *out_iw = used_cols * w;
    *out_ih = rows * h;
}

/* Compute GN32 g_shift for div-free apply kernel:
 *   C=128 (Gc=4)  -> 0  (g = c4)
 *   C=256 (Gc=8)  -> 1  (g = c4 >> 1)
 *   C=512 (Gc=16) -> 2  (g = c4 >> 2)
 *   other pow2>=4 -> log2(Gc/4)
 *   non-pow2      -> 0xFFFFFFFFu (uses mul_hi for C=384 or generic fallback) */
static uint32_t ocl_gn32_g_shift(uint32_t C) {
    const uint32_t gc = C >> 5u;
    if (gc >= 4u && (gc & (gc - 1u)) == 0u) {
        uint32_t gc4 = gc >> 2u;
        uint32_t sh  = 0u;
        while (gc4 > 1u) { gc4 >>= 1u; sh++; }
        return sh;
    }
    return 0xFFFFFFFFu;
}

/* Exact Winograd F(2x2, 3x3) filter transform U = G * g * G^T in FP32 */
void q4_img_wino2x2_filter_transform_f32(const float g[9], float u[16]) {
    float t[12];
    for (int c = 0; c < 3; c++) {
        const float g0 = g[0 * 3 + c];
        const float g1 = g[1 * 3 + c];
        const float g2 = g[2 * 3 + c];
        t[0 * 3 + c] = g0;
        t[1 * 3 + c] = 0.5f * ((g0 + g2) + g1);
        t[2 * 3 + c] = 0.5f * ((g0 + g2) - g1);
        t[3 * 3 + c] = g2;
    }
    for (int r = 0; r < 4; r++) {
        const float t0 = t[r * 3 + 0];
        const float t1 = t[r * 3 + 1];
        const float t2 = t[r * 3 + 2];
        u[r * 4 + 0] = t0;
        u[r * 4 + 1] = 0.5f * ((t0 + t2) + t1);
        u[r * 4 + 2] = 0.5f * ((t0 + t2) - t1);
        u[r * 4 + 3] = t2;
    }
}

/* Adreno CU wave-round LWS/GWS planner */
void q4_img_ocl_plan_lws_cu(uint32_t max_cu,
                            uint32_t max_wg,
                            uint32_t wave_sz,
                            uint32_t total_work,
                            size_t *out_gws,
                            size_t *out_lws) {
    uint32_t wave = (wave_sz == 32u || wave_sz == 64u) ? wave_sz : 64u;
    uint32_t cu   = (max_cu > 0u) ? max_cu : 12u;
    uint32_t cap  = (max_wg >= wave) ? max_wg : wave;
    if (cap > 256u) cap = 256u;

    uint32_t lws = wave;
    while (lws * 2u <= cap) lws *= 2u;

    if (total_work == 0u) {
        if (out_lws) *out_lws = (size_t)wave;
        if (out_gws) *out_gws = (size_t)wave;
        return;
    }

    const uint32_t target_wgs = cu * 2u;
    while (lws > wave) {
        const uint32_t wgs = (total_work + lws - 1u) / lws;
        if (wgs >= target_wgs) break;
        lws >>= 1u;
    }

    const size_t gws = (((size_t)total_work + (size_t)lws - 1u) / (size_t)lws) * (size_t)lws;
    if (out_lws) *out_lws = (size_t)lws;
    if (out_gws) *out_gws = gws;
}

/* Exact C11 reference mirror of the 6-load-for-4-output 3x3 sliding-window OpenCL kernels */
int q4_img_ocl_conv3x3_win6_ref_f32(const float *x_chw,
                                    const float *w_oihw,
                                    const float *bias,
                                    const float *res_chw,
                                    float *y_chw,
                                    uint32_t c_in,
                                    uint32_t c_out,
                                    uint32_t h,
                                    uint32_t w,
                                    bool horizontal_mode) {
    if (!x_chw || !w_oihw || !y_chw || c_in == 0u || c_out == 0u || h == 0u || w == 0u) {
        return Q4_IMG_ERR_ARG;
    }
    const size_t sp = (size_t)h * (size_t)w;
    if (!horizontal_mode) {
        for (uint32_t co = 0u; co < c_out; co++) {
            const float b0 = bias ? bias[co] : 0.0f;
            const float *w_co = w_oihw + (size_t)co * c_in * 9u;
            float *y_co = y_chw + (size_t)co * sp;
            const float *r_co = res_chw ? (res_chw + (size_t)co * sp) : NULL;
            for (uint32_t oy0 = 0u; oy0 < h; oy0 += 4u) {
                for (uint32_t ox = 0u; ox < w; ox++) {
                    float a0 = b0, a1 = b0, a2 = b0, a3 = b0;
                    for (uint32_t kx = 0u; kx < 3u; kx++) {
                        const int ix = (int)ox + (int)kx - 1;
                        if (ix < 0 || ix >= (int)w) continue;
                        for (uint32_t ci = 0u; ci < c_in; ci++) {
                            const float *x_ci = x_chw + (size_t)ci * sp;
                            const float *wc   = w_co + (size_t)ci * 9u;
                            float r[6];
                            for (uint32_t s = 0u; s < 6u; s++) {
                                const int iy = (int)oy0 + (int)s - 1;
                                r[s] = (iy >= 0 && iy < (int)h)
                                     ? x_ci[(size_t)iy * w + (size_t)ix] : 0.0f;
                            }
                            const float w0 = wc[0u * 3u + kx];
                            const float w1 = wc[1u * 3u + kx];
                            const float w2 = wc[2u * 3u + kx];
                            a0 += w0 * r[0] + w1 * r[1] + w2 * r[2];
                            a1 += w0 * r[1] + w1 * r[2] + w2 * r[3];
                            a2 += w0 * r[2] + w1 * r[3] + w2 * r[4];
                            a3 += w0 * r[3] + w1 * r[4] + w2 * r[5];
                        }
                    }
                    const float vals[4] = { a0, a1, a2, a3 };
                    for (uint32_t dy = 0u; dy < 4u && (oy0 + dy) < h; dy++) {
                        const size_t pos = (size_t)(oy0 + dy) * w + ox;
                        y_co[pos] = vals[dy] + (r_co ? r_co[pos] : 0.0f);
                    }
                }
            }
        }
    } else {
        for (uint32_t co = 0u; co < c_out; co++) {
            const float b0 = bias ? bias[co] : 0.0f;
            const float *w_co = w_oihw + (size_t)co * c_in * 9u;
            float *y_co = y_chw + (size_t)co * sp;
            const float *r_co = res_chw ? (res_chw + (size_t)co * sp) : NULL;
            for (uint32_t oy = 0u; oy < h; oy++) {
                for (uint32_t ox0 = 0u; ox0 < w; ox0 += 4u) {
                    float a0 = b0, a1 = b0, a2 = b0, a3 = b0;
                    for (uint32_t ky = 0u; ky < 3u; ky++) {
                        const int iy = (int)oy + (int)ky - 1;
                        if (iy < 0 || iy >= (int)h) continue;
                        for (uint32_t ci = 0u; ci < c_in; ci++) {
                            const float *x_row = x_chw + (size_t)ci * sp + (size_t)iy * w;
                            const float *wc    = w_co + (size_t)ci * 9u + (size_t)ky * 3u;
                            float r[6];
                            for (uint32_t s = 0u; s < 6u; s++) {
                                const int ix = (int)ox0 + (int)s - 1;
                                r[s] = (ix >= 0 && ix < (int)w) ? x_row[(size_t)ix] : 0.0f;
                            }
                            const float w0 = wc[0];
                            const float w1 = wc[1];
                            const float w2 = wc[2];
                            a0 += w0 * r[0] + w1 * r[1] + w2 * r[2];
                            a1 += w0 * r[1] + w1 * r[2] + w2 * r[3];
                            a2 += w0 * r[2] + w1 * r[3] + w2 * r[4];
                            a3 += w0 * r[3] + w1 * r[4] + w2 * r[5];
                        }
                    }
                    const float vals[4] = { a0, a1, a2, a3 };
                    for (uint32_t dx = 0u; dx < 4u && (ox0 + dx) < w; dx++) {
                        const size_t pos = (size_t)oy * w + (size_t)(ox0 + dx);
                        y_co[pos] = vals[dx] + (r_co ? r_co[pos] : 0.0f);
                    }
                }
            }
        }
    }
    return Q4_IMG_OK;
}

/* Exact C11 reference mirror of k_vae_conv3x3_img2d_2x4 / _1x4:
 * exercises 2D channel-tiled image2d_t coordinate mapping (c4_x_shift/mask),
 * branchless -1 out-of-bounds zero clamp, packed weight texture layout
 * ((ci4*9 + ky*3 + kx)*4 + isub, co4), and 2x4 / 1x4 tile accumulation. */
int q4_img_ocl_conv3x3_img2d_2x4_ref_f32(const float *x_chw,
                                         const float *w_oihw,
                                         const float *bias,
                                         const float *res_chw,
                                         float *y_chw,
                                         uint32_t c_in,
                                         uint32_t c_out,
                                         uint32_t h,
                                         uint32_t w) {
    if (!x_chw || !w_oihw || !y_chw ||
        c_in == 0u || c_out == 0u || h == 0u || w == 0u ||
        c_in > 16384u || c_out > 16384u || h > 8192u || w > 8192u) {
        return Q4_IMG_ERR_ARG;
    }
    const uint32_t c_in4  = (c_in  + 3u) >> 2u;
    const uint32_t c_out4 = (c_out + 3u) >> 2u;
    const size_t   sp     = (size_t)h * (size_t)w;

    /* Force 2D channel-tiling wrap in small tests too by choosing tight synthetic cap when C_in4 > 2 */
    const uint32_t max_iw = (c_in4 > 2u) ? (2u * w) : (16384u);
    const uint32_t sh     = ocl_img2d_c4_x_shift(c_in4, w, max_iw);
    const uint32_t mask   = (1u << sh) - 1u;
    uint32_t img_w = 0u, img_h = 0u;
    ocl_img2d_dims_for_tensor(c_in4, h, w, max_iw, &img_w, &img_h);
    if (img_w == 0u || img_h == 0u) return Q4_IMG_ERR_ARG;

    /* Deliberately oversize allocated image height by +2 rows to test strict iy clamp! */
    const size_t alloc_h     = (size_t)img_h + 2u;
    const size_t x_img_elems = (size_t)img_w * alloc_h * 4u;
    float *x_img = (float *)malloc(x_img_elems * sizeof(float));
    const size_t w_img_w = (size_t)c_in4 * 36u;
    const size_t w_img_elems = w_img_w * (size_t)c_out4 * 4u;
    float *w_img = (float *)calloc(w_img_elems, sizeof(float));
    if (!x_img || !w_img) {
        free(x_img);
        free(w_img);
        return Q4_IMG_ERR_OOM;
    }
    /* Fill poison sentinel in unused image rows to verify clamp prevents bleed */
    for (size_t i = 0u; i < x_img_elems; i++) x_img[i] = 9999.0f;

    for (uint32_t ci4 = 0u; ci4 < c_in4; ci4++) {
        const size_t cx_off = (size_t)(ci4 & mask) * (size_t)w;
        const size_t cy_off = (size_t)(ci4 >> sh) * (size_t)h;
        for (uint32_t iy = 0u; iy < h; iy++) {
            for (uint32_t ix = 0u; ix < w; ix++) {
                const size_t dst_off = ((cy_off + (size_t)iy) * (size_t)img_w + (cx_off + (size_t)ix)) * 4u;
                if (dst_off + 4u > x_img_elems) {
                    free(x_img);
                    free(w_img);
                    return Q4_IMG_ERR_ARG;
                }
                float *dst = x_img + dst_off;
                for (uint32_t k = 0u; k < 4u; k++) {
                    const uint32_t ci = ci4 * 4u + k;
                    dst[k] = (ci < c_in) ? x_chw[(size_t)ci * sp + (size_t)iy * w + ix] : 0.0f;
                }
            }
        }
    }

    for (uint32_t co4 = 0u; co4 < c_out4; co4++) {
        for (uint32_t ci4 = 0u; ci4 < c_in4; ci4++) {
            for (uint32_t tap = 0u; tap < 9u; tap++) {
                for (uint32_t isub = 0u; isub < 4u; isub++) {
                    const uint32_t ci = ci4 * 4u + isub;
                    const size_t x_tex = ((size_t)ci4 * 9u + tap) * 4u + isub;
                    float *dst = w_img + ((size_t)co4 * w_img_w + x_tex) * 4u;
                    if (ci >= c_in) continue;
                    for (uint32_t osub = 0u; osub < 4u; osub++) {
                        const uint32_t co = co4 * 4u + osub;
                        if (co < c_out) {
                            dst[osub] = w_oihw[((size_t)co * c_in + ci) * 9u + tap];
                        }
                    }
                }
            }
        }
    }

    const uint32_t step_co4 = (c_out4 == 1u) ? 1u : 2u;
    for (uint32_t co4_0 = 0u; co4_0 < c_out4; co4_0 += step_co4) {
        const uint32_t co4_1 = co4_0 + 1u;
        const bool has_c1 = (step_co4 == 2u && co4_1 < c_out4);
        for (uint32_t oy = 0u; oy < h; oy++) {
            for (uint32_t ox0 = 0u; ox0 < w; ox0 += 4u) {
                float a0[4][4], a1[4][4];
                for (uint32_t dx = 0u; dx < 4u; dx++) {
                    for (uint32_t k = 0u; k < 4u; k++) {
                        const uint32_t c0 = co4_0 * 4u + k;
                        const uint32_t c1 = co4_1 * 4u + k;
                        a0[dx][k] = (bias && c0 < c_out) ? bias[c0] : 0.0f;
                        a1[dx][k] = (has_c1 && bias && c1 < c_out) ? bias[c1] : 0.0f;
                    }
                }
                const int ix0 = (int)ox0 - 1;
                for (uint32_t ci4 = 0u; ci4 < c_in4; ci4++) {
                    const uint32_t cx_off = (ci4 & mask) * w;
                    const uint32_t cy_off = (ci4 >> sh) * h;
                    int tx[6];
                    for (uint32_t s = 0u; s < 6u; s++) {
                        tx[s] = ((uint32_t)(ix0 + (int)s) < w) ? (int)(cx_off + (uint32_t)(ix0 + (int)s)) : -1;
                    }
                    for (uint32_t ky = 0u; ky < 3u; ky++) {
                        const int iy = (int)oy + (int)ky - 1;
                        if ((uint32_t)iy >= h) continue;
                        const uint32_t ty = cy_off + (uint32_t)iy;
                        float xv[6][4];
                        for (uint32_t s = 0u; s < 6u; s++) {
                            if (tx[s] >= 0) {
                                const size_t src_off = ((size_t)ty * (size_t)img_w + (size_t)tx[s]) * 4u;
                                if (src_off + 4u <= x_img_elems) {
                                    const float *src = x_img + src_off;
                                    for (uint32_t k = 0u; k < 4u; k++) xv[s][k] = src[k];
                                } else {
                                    for (uint32_t k = 0u; k < 4u; k++) xv[s][k] = 0.0f;
                                }
                            } else {
                                for (uint32_t k = 0u; k < 4u; k++) xv[s][k] = 0.0f;
                            }
                        }
                        for (uint32_t kx = 0u; kx < 3u; kx++) {
                            const size_t wx0 = ((size_t)ci4 * 9u + ky * 3u + kx) * 4u;
                            for (uint32_t isub = 0u; isub < 4u; isub++) {
                                const float *wa = w_img + ((size_t)co4_0 * w_img_w + wx0 + isub) * 4u;
                                const float *wb = has_c1
                                                ? (w_img + ((size_t)co4_1 * w_img_w + wx0 + isub) * 4u)
                                                : NULL;
                                for (uint32_t dx = 0u; dx < 4u; dx++) {
                                    const float xval = xv[kx + dx][isub];
                                    for (uint32_t k = 0u; k < 4u; k++) {
                                        a0[dx][k] += wa[k] * xval;
                                        if (wb) a1[dx][k] += wb[k] * xval;
                                    }
                                }
                            }
                        }
                    }
                }
                for (uint32_t dx = 0u; dx < 4u && (ox0 + dx) < w; dx++) {
                    const size_t pos = (size_t)oy * w + (size_t)(ox0 + dx);
                    for (uint32_t k = 0u; k < 4u; k++) {
                        const uint32_t c0 = co4_0 * 4u + k;
                        if (c0 < c_out) {
                            y_chw[(size_t)c0 * sp + pos] = a0[dx][k] + (res_chw ? res_chw[(size_t)c0 * sp + pos] : 0.0f);
                        }
                        if (has_c1) {
                            const uint32_t c1 = co4_1 * 4u + k;
                            if (c1 < c_out) {
                                y_chw[(size_t)c1 * sp + pos] = a1[dx][k] + (res_chw ? res_chw[(size_t)c1 * sp + pos] : 0.0f);
                            }
                        }
                    }
                }
            }
        }
    }

    free(x_img);
    free(w_img);
    return Q4_IMG_OK;
}

/* Exact C11 reference mirror of fused Nearest-2x Upsample + 3x3 pad=1 Conv
 * using exact 2D 4-tap algebraic collapse (16 MACs/isub vs 36 naive). */
int q4_img_ocl_up2x_conv3x3_ref_f32(const float *x_chw,
                                    const float *w_oihw,
                                    const float *bias,
                                    float *y_chw,
                                    uint32_t c_in,
                                    uint32_t c_out,
                                    uint32_t h,
                                    uint32_t w) {
    if (!x_chw || !w_oihw || !y_chw || c_in == 0u || c_out == 0u || h == 0u || w == 0u) {
        return Q4_IMG_ERR_ARG;
    }
    const size_t   sp  = (size_t)h * (size_t)w;
    const uint32_t h2  = h * 2u;
    const uint32_t w2  = w * 2u;
    const size_t   sp2 = (size_t)h2 * (size_t)w2;

    for (uint32_t co = 0u; co < c_out; co++) {
        const float b0 = bias ? bias[co] : 0.0f;
        const float *w_co = w_oihw + (size_t)co * c_in * 9u;
        float *y_co = y_chw + (size_t)co * sp2;
        for (uint32_t iy = 0u; iy < h; iy++) {
            for (uint32_t ix = 0u; ix < w; ix++) {
                float a00 = b0, a01 = b0, a10 = b0, a11 = b0;
                for (uint32_t ci = 0u; ci < c_in; ci++) {
                    const float *x_ci = x_chw + (size_t)ci * sp;
                    const float *wc   = w_co + (size_t)ci * 9u;
                    const float w00 = wc[0], w01 = wc[1], w02 = wc[2];
                    const float w10 = wc[3], w11 = wc[4], w12 = wc[5];
                    const float w20 = wc[6], w21 = wc[7], w22 = wc[8];

                    const float tL = (iy > 0u && ix > 0u)          ? x_ci[(size_t)(iy - 1u) * w + (ix - 1u)] : 0.0f;
                    const float tC = (iy > 0u)                     ? x_ci[(size_t)(iy - 1u) * w + ix]        : 0.0f;
                    const float tR = (iy > 0u && ix + 1u < w)      ? x_ci[(size_t)(iy - 1u) * w + (ix + 1u)] : 0.0f;
                    const float mL = (ix > 0u)                     ? x_ci[(size_t)iy * w + (ix - 1u)]        : 0.0f;
                    const float mC =                                 x_ci[(size_t)iy * w + ix];
                    const float mR = (ix + 1u < w)                 ? x_ci[(size_t)iy * w + (ix + 1u)]        : 0.0f;
                    const float bL = (iy + 1u < h && ix > 0u)      ? x_ci[(size_t)(iy + 1u) * w + (ix - 1u)] : 0.0f;
                    const float bC = (iy + 1u < h)                 ? x_ci[(size_t)(iy + 1u) * w + ix]        : 0.0f;
                    const float bR = (iy + 1u < h && ix + 1u < w)  ? x_ci[(size_t)(iy + 1u) * w + (ix + 1u)] : 0.0f;

                    const float r0_01 = w00 + w01, r0_12 = w01 + w02;
                    const float r1_01 = w10 + w11, r1_12 = w11 + w12;
                    const float r2_01 = w20 + w21, r2_12 = w21 + w22;

                    a00 += w00 * tL + r0_12 * tC + (w10 + w20) * mL + (r1_12 + r2_12) * mC;
                    a01 += r0_01 * tC + w02 * tR + (r1_01 + r2_01) * mC + (w12 + w22) * mR;
                    a10 += (w00 + w10) * mL + (r0_12 + r1_12) * mC + w20 * bL + r2_12 * bC;
                    a11 += (r0_01 + r1_01) * mC + (w02 + w12) * mR + r2_01 * bC + w22 * bR;
                }
                const size_t row0 = (size_t)(iy * 2u) * w2 + (size_t)(ix * 2u);
                y_co[row0 + 0u]      = a00;
                y_co[row0 + 1u]      = a01;
                y_co[row0 + w2 + 0u] = a10;
                y_co[row0 + w2 + 1u] = a11;
            }
        }
    }
    return Q4_IMG_OK;
}

/* ---- Embedded OpenCL C v10 Kernels (Split cleanly into 3 source units) ---- */
static const char k_vae_ocl_src_part1[] =
"#pragma OPENCL EXTENSION cl_khr_fp16 : enable\n"
"#ifdef Q4_USE_QCOM_SG64\n"
"#pragma OPENCL EXTENSION cl_qcom_reqd_sub_group_size : enable\n"
"#define Q4_SG64 __attribute__((qcom_reqd_sub_group_size(\"half\")))\n"
"#else\n"
"#define Q4_SG64\n"
"#endif\n"
"#ifdef Q4_USE_SG64_REDUCE\n"
"#pragma OPENCL EXTENSION cl_khr_subgroups : enable\n"
"#endif\n"
"\n"
"static inline half4 f4_to_h4(float4 v) {\n"
"    float4 c = fmin(fmax(v, (float4)(-65000.0f)), (float4)(65000.0f));\n"
"    v = select(c, v, isnan(v));\n"
"    return (half4)((half)v.s0, (half)v.s1, (half)v.s2, (half)v.s3);\n"
"}\n"
"\n"
"/* Fast SFU SiLU (native_exp2 + native_recip, NaN-preserving, finite-safe clamp <=88) */\n"
"static inline float4 silu4(float4 v) {\n"
"    float4 e_arg = v * (float4)(-1.4426950408889634f);\n"
"    e_arg = select(fmin(e_arg, (float4)(88.0f)), e_arg, isnan(v));\n"
"    return v * native_recip((float4)(1.0f) + native_exp2(e_arg));\n"
"}\n"
"\n"
"/* Input latent NCHW FP32 [C4*4, H, W] -> NC4HW4 half4 [C4, H, W] */\n"
"Q4_SG64 __kernel void k_vae_nchw_to_nc4hw4_f16(\n"
"    __global const float *x_nchw,\n"
"    __global half4       *y_nc4,\n"
"    const uint C4,\n"
"    const uint sp,\n"
"    const float scale)\n"
"{\n"
"    const uint p  = get_global_id(0);\n"
"    const uint c4 = get_global_id(1);\n"
"    if (p >= sp || c4 >= C4) return;\n"
"    const uint c0 = c4 * 4u;\n"
"    float4 v = (float4)(\n"
"        x_nchw[(c0 + 0u) * sp + p],\n"
"        x_nchw[(c0 + 1u) * sp + p],\n"
"        x_nchw[(c0 + 2u) * sp + p],\n"
"        x_nchw[(c0 + 3u) * sp + p]) * scale;\n"
"    y_nc4[c4 * sp + p] = f4_to_h4(v);\n"
"}\n"
"\n"
"/* Coalesced FP32 NC4HW4 -> half4 NC4HW4 */\n"
"Q4_SG64 __kernel void k_vae_f32_to_f16(\n"
"    __global const float4 *x,\n"
"    __global half4        *y,\n"
"    const uint n4)\n"
"{\n"
"    const uint i = get_global_id(0);\n"
"    if (i >= n4) return;\n"
"    y[i] = f4_to_h4(x[i]);\n"
"}\n"
"\n"
"#ifdef Q4_USE_IMG2D\n"
"/* Input latent NCHW FP32 -> 2D channel-tiled image2d_t half4 (zero intermediate copy!) */\n"
"Q4_SG64 __kernel void k_vae_nchw_to_img2d_f16(\n"
"    __global const float    *x_nchw,\n"
"    __write_only image2d_t   y_img,\n"
"    const uint C4,\n"
"    const uint H,\n"
"    const uint W,\n"
"    const uint c4_x_shift,\n"
"    const uint c4_x_mask,\n"
"    const float scale)\n"
"{\n"
"    const uint ox = get_global_id(0);\n"
"    const uint oy = get_global_id(1);\n"
"    const uint c4 = get_global_id(2);\n"
"    if (ox >= W || oy >= H || c4 >= C4) return;\n"
"    const uint sp = H * W;\n"
"    const uint p  = oy * W + ox;\n"
"    const uint c0 = c4 * 4u;\n"
"    float4 v = (float4)(\n"
"        x_nchw[(c0 + 0u) * sp + p],\n"
"        x_nchw[(c0 + 1u) * sp + p],\n"
"        x_nchw[(c0 + 2u) * sp + p],\n"
"        x_nchw[(c0 + 3u) * sp + p]) * scale;\n"
"    const int tx = (int)((c4 & c4_x_mask) * W + ox);\n"
"    const int ty = (int)((c4 >> c4_x_shift) * H + oy);\n"
"    write_imageh(y_img, (int2)(tx, ty), f4_to_h4(v));\n"
"}\n"
"\n"
"/* Coalesced FP32 NC4HW4 -> 2D channel-tiled image2d_t half4 */\n"
"Q4_SG64 __kernel void k_vae_f32_to_img2d(\n"
"    __global const float4   *x,\n"
"    __write_only image2d_t   y_img,\n"
"    const uint C4,\n"
"    const uint H,\n"
"    const uint W,\n"
"    const uint c4_x_shift,\n"
"    const uint c4_x_mask)\n"
"{\n"
"    const uint ox = get_global_id(0);\n"
"    const uint oy = get_global_id(1);\n"
"    const uint c4 = get_global_id(2);\n"
"    if (ox >= W || oy >= H || c4 >= C4) return;\n"
"    const uint p  = oy * W + ox;\n"
"    const int  tx = (int)((c4 & c4_x_mask) * W + ox);\n"
"    const int  ty = (int)((c4 >> c4_x_shift) * H + oy);\n"
"    write_imageh(y_img, (int2)(tx, ty), f4_to_h4(x[c4 * (H * W) + p]));\n"
"}\n"
"#endif\n"
"\n"
"/* 2D LM Cooperative WanRMS_norm + optional SFU SiLU (buffer output) */\n"
"Q4_SG64 __kernel void k_wan_rmsnorm_silu_nc4hw4(\n"
"    __global const float4 *x,\n"
"    __global const float4 *gamma4,\n"
"    __global half4        *y_f16,\n"
"    const uint C4,\n"
"    const uint sp,\n"
"    const int  do_silu)\n"
"{\n"
"    const uint lx   = get_local_id(0);\n"
"    const uint ly   = get_local_id(1);\n"
"    const uint p    = get_group_id(0) * 32u + lx;\n"
"    const int  in_p = (p < sp);\n"
"    __local float sm_sq[4][32];\n"
"\n"
"    if (C4 <= 24u) {\n"
"        float4 r0 = (float4)(0.0f), r1 = r0, r2 = r0, r3 = r0, r4 = r0, r5 = r0;\n"
"        float sq = 0.0f;\n"
"        if (in_p) {\n"
"            if (ly +  0u < C4) { r0 = x[(ly +  0u) * sp + p]; sq += dot(r0, r0); }\n"
"            if (ly +  4u < C4) { r1 = x[(ly +  4u) * sp + p]; sq += dot(r1, r1); }\n"
"            if (ly +  8u < C4) { r2 = x[(ly +  8u) * sp + p]; sq += dot(r2, r2); }\n"
"            if (ly + 12u < C4) { r3 = x[(ly + 12u) * sp + p]; sq += dot(r3, r3); }\n"
"            if (ly + 16u < C4) { r4 = x[(ly + 16u) * sp + p]; sq += dot(r4, r4); }\n"
"            if (ly + 20u < C4) { r5 = x[(ly + 20u) * sp + p]; sq += dot(r5, r5); }\n"
"        }\n"
"        sm_sq[ly][lx] = sq;\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"        if (in_p) {\n"
"            const float sum_sq = (sm_sq[0][lx] + sm_sq[1][lx]) + (sm_sq[2][lx] + sm_sq[3][lx]);\n"
"            const float sc = sqrt((float)(C4 * 4u)) * native_recip(fmax(sqrt(sum_sq), 1.0e-12f));\n"
"            if (ly +  0u < C4) { float4 v = r0 * (sc * gamma4[ly +  0u]); if (do_silu) v = silu4(v); y_f16[(ly +  0u) * sp + p] = f4_to_h4(v); }\n"
"            if (ly +  4u < C4) { float4 v = r1 * (sc * gamma4[ly +  4u]); if (do_silu) v = silu4(v); y_f16[(ly +  4u) * sp + p] = f4_to_h4(v); }\n"
"            if (ly +  8u < C4) { float4 v = r2 * (sc * gamma4[ly +  8u]); if (do_silu) v = silu4(v); y_f16[(ly +  8u) * sp + p] = f4_to_h4(v); }\n"
"            if (ly + 12u < C4) { float4 v = r3 * (sc * gamma4[ly + 12u]); if (do_silu) v = silu4(v); y_f16[(ly + 12u) * sp + p] = f4_to_h4(v); }\n"
"            if (ly + 16u < C4) { float4 v = r4 * (sc * gamma4[ly + 16u]); if (do_silu) v = silu4(v); y_f16[(ly + 16u) * sp + p] = f4_to_h4(v); }\n"
"            if (ly + 20u < C4) { float4 v = r5 * (sc * gamma4[ly + 20u]); if (do_silu) v = silu4(v); y_f16[(ly + 20u) * sp + p] = f4_to_h4(v); }\n"
"        }\n"
"    } else {\n"
"        float sq = 0.0f;\n"
"        if (in_p) {\n"
"            for (uint c4 = ly; c4 < C4; c4 += 4u) {\n"
"                float4 v = x[c4 * sp + p];\n"
"                sq += dot(v, v);\n"
"            }\n"
"        }\n"
"        sm_sq[ly][lx] = sq;\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"        if (in_p) {\n"
"            const float sum_sq = (sm_sq[0][lx] + sm_sq[1][lx]) + (sm_sq[2][lx] + sm_sq[3][lx]);\n"
"            const float sc = sqrt((float)(C4 * 4u)) * native_recip(fmax(sqrt(sum_sq), 1.0e-12f));\n"
"            for (uint c4 = ly; c4 < C4; c4 += 4u) {\n"
"                float4 v = x[c4 * sp + p] * (sc * gamma4[c4]);\n"
"                if (do_silu) v = silu4(v);\n"
"                y_f16[c4 * sp + p] = f4_to_h4(v);\n"
"            }\n"
"        }\n"
"    }\n"
"}\n"
"\n"
"#ifdef Q4_USE_IMG2D\n"
"/* 2D LM Cooperative WanRMS_norm + optional SFU SiLU directly -> image2d_t */\n"
"Q4_SG64 __kernel void k_wan_rmsnorm_silu_img2d(\n"
"    __global const float4   *x,\n"
"    __global const float4   *gamma4,\n"
"    __write_only image2d_t   y_img,\n"
"    const uint C4,\n"
"    const uint H,\n"
"    const uint W,\n"
"    const uint c4_x_shift,\n"
"    const uint c4_x_mask,\n"
"    const int  do_silu)\n"
"{\n"
"    const uint lx   = get_local_id(0);\n"
"    const uint ly   = get_local_id(1);\n"
"    const uint ox   = get_group_id(0) * 32u + lx;\n"
"    const uint oy   = get_group_id(1);\n"
"    const int  in_p = (ox < W && oy < H);\n"
"    const uint sp   = H * W;\n"
"    const uint p    = oy * W + ox;\n"
"    __local float sm_sq[4][32];\n"
"\n"
"    if (C4 <= 24u) {\n"
"        float4 r0 = (float4)(0.0f), r1 = r0, r2 = r0, r3 = r0, r4 = r0, r5 = r0;\n"
"        float sq = 0.0f;\n"
"        if (in_p) {\n"
"            if (ly +  0u < C4) { r0 = x[(ly +  0u) * sp + p]; sq += dot(r0, r0); }\n"
"            if (ly +  4u < C4) { r1 = x[(ly +  4u) * sp + p]; sq += dot(r1, r1); }\n"
"            if (ly +  8u < C4) { r2 = x[(ly +  8u) * sp + p]; sq += dot(r2, r2); }\n"
"            if (ly + 12u < C4) { r3 = x[(ly + 12u) * sp + p]; sq += dot(r3, r3); }\n"
"            if (ly + 16u < C4) { r4 = x[(ly + 16u) * sp + p]; sq += dot(r4, r4); }\n"
"            if (ly + 20u < C4) { r5 = x[(ly + 20u) * sp + p]; sq += dot(r5, r5); }\n"
"        }\n"
"        sm_sq[ly][lx] = sq;\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"        if (in_p) {\n"
"            const float sum_sq = (sm_sq[0][lx] + sm_sq[1][lx]) + (sm_sq[2][lx] + sm_sq[3][lx]);\n"
"            const float sc = sqrt((float)(C4 * 4u)) * native_recip(fmax(sqrt(sum_sq), 1.0e-12f));\n"
"#define WR_RMS_IMG(OFF, REG) do { \\\n"
"    const uint c4_ = ly + (OFF); \\\n"
"    if (c4_ < C4) { \\\n"
"        float4 v_ = (REG) * (sc * gamma4[c4_]); \\\n"
"        if (do_silu) v_ = silu4(v_); \\\n"
"        write_imageh(y_img, (int2)((int)((c4_ & c4_x_mask) * W + ox), (int)((c4_ >> c4_x_shift) * H + oy)), f4_to_h4(v_)); \\\n"
"    } \\\n"
"} while (0)\n"
"            WR_RMS_IMG( 0u, r0); WR_RMS_IMG( 4u, r1); WR_RMS_IMG( 8u, r2);\n"
"            WR_RMS_IMG(12u, r3); WR_RMS_IMG(16u, r4); WR_RMS_IMG(20u, r5);\n"
"#undef WR_RMS_IMG\n"
"        }\n"
"    } else {\n"
"        float sq = 0.0f;\n"
"        if (in_p) {\n"
"            for (uint c4 = ly; c4 < C4; c4 += 4u) {\n"
"                float4 v = x[c4 * sp + p];\n"
"                sq += dot(v, v);\n"
"            }\n"
"        }\n"
"        sm_sq[ly][lx] = sq;\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"        if (in_p) {\n"
"            const float sum_sq = (sm_sq[0][lx] + sm_sq[1][lx]) + (sm_sq[2][lx] + sm_sq[3][lx]);\n"
"            const float sc = sqrt((float)(C4 * 4u)) * native_recip(fmax(sqrt(sum_sq), 1.0e-12f));\n"
"            for (uint c4 = ly; c4 < C4; c4 += 4u) {\n"
"                float4 v = x[c4 * sp + p] * (sc * gamma4[c4]);\n"
"                if (do_silu) v = silu4(v);\n"
"                write_imageh(y_img, (int2)((int)((c4 & c4_x_mask) * W + ox), (int)((c4 >> c4_x_shift) * H + oy)), f4_to_h4(v));\n"
"            }\n"
"        }\n"
"    }\n"
"}\n"
"#endif\n"
"\n"
"/* Mask-free Subgroup FLUX.2 GroupNorm(32, eps=1e-6) Stage 1: 512 WGs (32x16), 1-pass shifted stats */\n"
"Q4_SG64 __kernel void k_flux2_gn32_part_nc4hw4(\n"
"    __global const float4 *x,\n"
"    __global float4       *part_512,\n"
"    const uint C,\n"
"    const uint sp)\n"
"{\n"
"    const uint s   = get_group_id(0);\n"
"    const uint g   = get_group_id(1);\n"
"    const uint lid = get_local_id(0);\n"
"    const uint p0  = (s * sp) >> 4u;\n"
"    const uint p1  = ((s + 1u) * sp) >> 4u;\n"
"    if (p0 >= p1) {\n"
"        if (lid == 0u) part_512[g * 16u + s] = (float4)(0.0f);\n"
"        return;\n"
"    }\n"
"    const uint Gc  = C >> 5u;\n"
"    const uint cs  = g * Gc;\n"
"    const uint ce  = cs + Gc;\n"
"    const uint c4s = cs >> 2u;\n"
"    const float4 xv0 = x[c4s * sp + p0];\n"
"    const uint   cl  = cs & 3u;\n"
"    const float  x0  = (cl == 0u) ? xv0.s0 : ((cl == 1u) ? xv0.s1 : ((cl == 2u) ? xv0.s2 : xv0.s3));\n"
"\n"
"    float sum_d = 0.0f, sum_q = 0.0f;\n"
"    if ((Gc & 3u) == 0u) {\n"
"        /* Fast unmasked path (C % 128 == 0 -> C = 128, 256, 384, 512): 0 lane masks! */\n"
"        const uint c4_end = c4s + (Gc >> 2u);\n"
"        const float4 vx0 = (float4)(x0);\n"
"        for (uint c4 = c4s; c4 < c4_end; c4++) {\n"
"            const uint base = c4 * sp;\n"
"            for (uint p = p0 + lid; p < p1; p += 256u) {\n"
"                float4 d = x[base + p] - vx0;\n"
"                sum_d += (d.s0 + d.s1) + (d.s2 + d.s3);\n"
"                sum_q += dot(d, d);\n"
"            }\n"
"        }\n"
"    } else {\n"
"        const uint c4e = (ce - 1u) >> 2u;\n"
"        for (uint c4 = c4s; c4 <= c4e; c4++) {\n"
"            const uint  b  = c4 * 4u;\n"
"            const float m0 = (b + 0u >= cs && b + 0u < ce) ? 1.0f : 0.0f;\n"
"            const float m1 = (b + 1u >= cs && b + 1u < ce) ? 1.0f : 0.0f;\n"
"            const float m2 = (b + 2u >= cs && b + 2u < ce) ? 1.0f : 0.0f;\n"
"            const float m3 = (b + 3u >= cs && b + 3u < ce) ? 1.0f : 0.0f;\n"
"            const uint base = c4 * sp;\n"
"            for (uint p = p0 + lid; p < p1; p += 256u) {\n"
"                float4 d = x[base + p] - (float4)(x0);\n"
"                sum_d = mad(m3, d.s3, mad(m2, d.s2, mad(m1, d.s1, mad(m0, d.s0, sum_d))));\n"
"                sum_q = mad(m3, d.s3 * d.s3, mad(m2, d.s2 * d.s2, mad(m1, d.s1 * d.s1, mad(m0, d.s0 * d.s0, sum_q))));\n"
"            }\n"
"        }\n"
"    }\n"
"#ifdef Q4_USE_SG64_REDUCE\n"
"    __local float sm_s[64];\n"
"    __local float sm_q[64];\n"
"    sum_d = sub_group_reduce_add(sum_d);\n"
"    sum_q = sub_group_reduce_add(sum_q);\n"
"    const uint nsg = get_num_sub_groups();\n"
"    if (nsg > 1u && nsg <= 64u) {\n"
"        if (get_sub_group_local_id() == 0u) {\n"
"            sm_s[get_sub_group_id()] = sum_d;\n"
"            sm_q[get_sub_group_id()] = sum_q;\n"
"        }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"        if (lid == 0u) {\n"
"            float sd = 0.0f, sq = 0.0f;\n"
"            for (uint sg = 0u; sg < nsg; sg++) { sd += sm_s[sg]; sq += sm_q[sg]; }\n"
"            part_512[g * 16u + s] = (float4)(sd, sq, x0, (float)((p1 - p0) * Gc));\n"
"        }\n"
"    } else if (lid == 0u) {\n"
"        part_512[g * 16u + s] = (float4)(sum_d, sum_q, x0, (float)((p1 - p0) * Gc));\n"
"    }\n"
"#else\n"
"    __local float sm_s[256];\n"
"    __local float sm_q[256];\n"
"    sm_s[lid] = sum_d;\n"
"    sm_q[lid] = sum_q;\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    for (uint st = 128u; st > 0u; st >>= 1u) {\n"
"        if (lid < st) {\n"
"            sm_s[lid] += sm_s[lid + st];\n"
"            sm_q[lid] += sm_q[lid + st];\n"
"        }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"    }\n"
"    if (lid == 0u) {\n"
"        part_512[g * 16u + s] = (float4)(sm_s[0], sm_q[0], x0, (float)((p1 - p0) * Gc));\n"
"    }\n"
"#endif\n"
"}\n"
"\n"
"/* FLUX.2 GroupNorm(32) Stage 2: 1-WG (32 fibers) base_x0-shifted Chan merge */\n"
"Q4_SG64 __kernel void k_flux2_gn32_merge_nc4hw4(\n"
"    __global const float4 *part_512,\n"
"    __global float2       *stats_32)\n"
"{\n"
"    const uint g = get_global_id(0);\n"
"    if (g >= 32u) return;\n"
"    float n_tot = 0.0f, base_x0 = 0.0f, mu_rel = 0.0f, m2_tot = 0.0f;\n"
"    for (uint s = 0u; s < 16u; s++) {\n"
"        float4 pt = part_512[g * 16u + s];\n"
"        float ns  = pt.s3;\n"
"        if (ns <= 0.0f) continue;\n"
"        float inv_ns = 1.0f / ns;\n"
"        float m2_s   = fmax(pt.s1 - (pt.s0 * pt.s0) * inv_ns, 0.0f);\n"
"        if (n_tot <= 0.0f) {\n"
"            n_tot   = ns;\n"
"            base_x0 = pt.s2;\n"
"            mu_rel  = pt.s0 * inv_ns;\n"
"            m2_tot  = m2_s;\n"
"        } else {\n"
"            float mu_s_rel = (pt.s2 - base_x0) + pt.s0 * inv_ns;\n"
"            float n_new    = n_tot + ns;\n"
"            float delta    = mu_s_rel - mu_rel;\n"
"            mu_rel = mu_rel + delta * (ns / n_new);\n"
"            m2_tot = m2_tot + m2_s + delta * delta * (n_tot * ns / n_new);\n"
"            n_tot  = n_new;\n"
"        }\n"
"    }\n"
"    float var = (n_tot > 0.0f) ? fmax(m2_tot / n_tot, 0.0f) : 0.0f;\n"
"    stats_32[g] = (float2)(base_x0 + mu_rel, rsqrt(var + 1.0e-6f));\n"
"}\n"
"\n"
"/* Div-free FLUX.2 GroupNorm(32) Pass 2 -> half4 buffer */\n"
"Q4_SG64 __kernel void k_flux2_gn32_apply_nc4hw4(\n"
"    __global const float4 *x,\n"
"    __global const float2 *stats_32,\n"
"    __global const float4 *gamma4,\n"
"    __global const float4 *beta4,\n"
"    __global half4        *y_f16,\n"
"    const uint C,\n"
"    const uint sp,\n"
"    const uint g_shift,\n"
"    const int  do_silu)\n"
"{\n"
"    const uint p  = get_global_id(0);\n"
"    const uint c4 = get_global_id(1);\n"
"    const uint C4 = C >> 2u;\n"
"    if (p >= sp || c4 >= C4) return;\n"
"    float4 mean4, istd4;\n"
"    if (g_shift != 0xFFFFFFFFu) {\n"
"        float2 st = stats_32[c4 >> g_shift];\n"
"        mean4 = (float4)(st.x); istd4 = (float4)(st.y);\n"
"    } else {\n"
"        const uint Gc = C >> 5u;\n"
"        if (Gc == 12u) {\n"
"            float2 st = stats_32[mul_hi(c4, 0x55555556u)];\n"
"            mean4 = (float4)(st.x); istd4 = (float4)(st.y);\n"
"        } else {\n"
"            const uint b = c4 * 4u;\n"
"            float2 s0 = stats_32[(b + 0u) / Gc];\n"
"            float2 s1 = stats_32[(b + 1u) / Gc];\n"
"            float2 s2 = stats_32[(b + 2u) / Gc];\n"
"            float2 s3 = stats_32[(b + 3u) / Gc];\n"
"            mean4 = (float4)(s0.x, s1.x, s2.x, s3.x);\n"
"            istd4 = (float4)(s0.y, s1.y, s2.y, s3.y);\n"
"        }\n"
"    }\n"
"    float4 v = (x[c4 * sp + p] - mean4) * istd4 * gamma4[c4] + beta4[c4];\n"
"    if (do_silu) v = silu4(v);\n"
"    y_f16[c4 * sp + p] = f4_to_h4(v);\n"
"}\n"
"\n"
"#ifdef Q4_USE_IMG2D\n"
"/* Div-free FLUX.2 GroupNorm(32) Pass 2 directly -> 2D channel-tiled image2d_t */\n"
"Q4_SG64 __kernel void k_flux2_gn32_apply_img2d(\n"
"    __global const float4   *x,\n"
"    __global const float2   *stats_32,\n"
"    __global const float4   *gamma4,\n"
"    __global const float4   *beta4,\n"
"    __write_only image2d_t   y_img,\n"
"    const uint C,\n"
"    const uint H,\n"
"    const uint W,\n"
"    const uint c4_x_shift,\n"
"    const uint c4_x_mask,\n"
"    const uint g_shift,\n"
"    const int  do_silu)\n"
"{\n"
"    const uint ox = get_global_id(0);\n"
"    const uint oy = get_global_id(1);\n"
"    const uint c4 = get_global_id(2);\n"
"    const uint C4 = C >> 2u;\n"
"    if (ox >= W || oy >= H || c4 >= C4) return;\n"
"    float4 mean4, istd4;\n"
"    if (g_shift != 0xFFFFFFFFu) {\n"
"        float2 st = stats_32[c4 >> g_shift];\n"
"        mean4 = (float4)(st.x); istd4 = (float4)(st.y);\n"
"    } else {\n"
"        const uint Gc = C >> 5u;\n"
"        if (Gc == 12u) {\n"
"            float2 st = stats_32[mul_hi(c4, 0x55555556u)];\n"
"            mean4 = (float4)(st.x); istd4 = (float4)(st.y);\n"
"        } else {\n"
"            const uint b = c4 * 4u;\n"
"            float2 s0 = stats_32[(b + 0u) / Gc];\n"
"            float2 s1 = stats_32[(b + 1u) / Gc];\n"
"            float2 s2 = stats_32[(b + 2u) / Gc];\n"
"            float2 s3 = stats_32[(b + 3u) / Gc];\n"
"            mean4 = (float4)(s0.x, s1.x, s2.x, s3.x);\n"
"            istd4 = (float4)(s0.y, s1.y, s2.y, s3.y);\n"
"        }\n"
"    }\n"
"    const uint p  = oy * W + ox;\n"
"    float4 v = (x[c4 * (H * W) + p] - mean4) * istd4 * gamma4[c4] + beta4[c4];\n"
"    if (do_silu) v = silu4(v);\n"
"    const int tx = (int)((c4 & c4_x_mask) * W + ox);\n"
"    const int ty = (int)((c4 >> c4_x_shift) * H + oy);\n"
"    write_imageh(y_img, (int2)(tx, ty), f4_to_h4(v));\n"
"}\n"
"#endif\n";

static const char k_vae_ocl_src_part2[] =
"#ifdef Q4_USE_IMG2D\n"
"/* Adreno 840 L1 TP 2x4 Direct 3x3 Conv (image2d_t X + image2d_t W, 0 LM, 0 barriers):\n"
" *   local={16,4,1} = 1 full wave-64; ALL 64 fibers share (co4_0, co4_1) -> 64-way TP\n"
" *   L1 weight broadcast! 6-load-for-4-out horizontal sliding window with branchless\n"
" *   -1 CL_RGBA clamp (0 cross-channel bleed along X or Y, safe on oversized tmp_img!). */\n"
"Q4_SG64 __kernel void k_vae_conv3x3_img2d_2x4(\n"
"    __read_only image2d_t  x_img,\n"
"    __read_only image2d_t  w_img,\n"
"    __global const float4 *bias4,\n"
"    __global const float4 *res4,\n"
"    __global float4       *y4,\n"
"    const uint C_in4,\n"
"    const uint C_out4,\n"
"    const uint H,\n"
"    const uint W,\n"
"    const uint c4_x_shift,\n"
"    const uint c4_x_mask,\n"
"    const int  has_res)\n"
"{\n"
"    const uint ox0   = get_global_id(0) * 4u;\n"
"    const uint oy    = get_global_id(1);\n"
"    const uint co4_0 = get_global_id(2) * 2u;\n"
"    const uint co4_1 = co4_0 + 1u;\n"
"    if (ox0 >= W || oy >= H || co4_0 >= C_out4) return;\n"
"    const sampler_t smp = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP | CLK_FILTER_NEAREST;\n"
"    const int has_c1 = (co4_1 < C_out4);\n"
"\n"
"    float4 a00 = bias4[co4_0], a01 = a00, a02 = a00, a03 = a00;\n"
"    float4 a10 = has_c1 ? bias4[co4_1] : (float4)(0.0f), a11 = a10, a12 = a10, a13 = a10;\n"
"    const int ix0 = (int)ox0 - 1;\n"
"\n"
"#define Q4_C2X4_ISUB(WX, COMP, A, B, C, D) do { \\\n"
"    const half4 wa_ = read_imageh(w_img, smp, (int2)((WX), (int)co4_0)); \\\n"
"    const half4 wb_ = read_imageh(w_img, smp, (int2)((WX), (int)co4_1)); \\\n"
"    h00 = mad(wa_, (half4)((A).COMP), h00); h01 = mad(wa_, (half4)((B).COMP), h01); \\\n"
"    h02 = mad(wa_, (half4)((C).COMP), h02); h03 = mad(wa_, (half4)((D).COMP), h03); \\\n"
"    h10 = mad(wb_, (half4)((A).COMP), h10); h11 = mad(wb_, (half4)((B).COMP), h11); \\\n"
"    h12 = mad(wb_, (half4)((C).COMP), h12); h13 = mad(wb_, (half4)((D).COMP), h13); \\\n"
"} while (0)\n"
"#define Q4_C2X4_TAP(WX0, A, B, C, D) do { \\\n"
"    Q4_C2X4_ISUB((WX0) + 0, s0, A, B, C, D); \\\n"
"    Q4_C2X4_ISUB((WX0) + 1, s1, A, B, C, D); \\\n"
"    Q4_C2X4_ISUB((WX0) + 2, s2, A, B, C, D); \\\n"
"    Q4_C2X4_ISUB((WX0) + 3, s3, A, B, C, D); \\\n"
"} while (0)\n"
"\n"
"    for (uint ci4 = 0u; ci4 < C_in4; ci4++) {\n"
"        const uint cx_off = (ci4 & c4_x_mask) * W;\n"
"        const uint cy_off = (ci4 >> c4_x_shift) * H;\n"
"        const int tx0 = ((uint)(ix0 + 0) < W) ? (int)(cx_off + (uint)(ix0 + 0)) : -1;\n"
"        const int tx1 = ((uint)(ix0 + 1) < W) ? (int)(cx_off + (uint)(ix0 + 1)) : -1;\n"
"        const int tx2 = ((uint)(ix0 + 2) < W) ? (int)(cx_off + (uint)(ix0 + 2)) : -1;\n"
"        const int tx3 = ((uint)(ix0 + 3) < W) ? (int)(cx_off + (uint)(ix0 + 3)) : -1;\n"
"        const int tx4 = ((uint)(ix0 + 4) < W) ? (int)(cx_off + (uint)(ix0 + 4)) : -1;\n"
"        const int tx5 = ((uint)(ix0 + 5) < W) ? (int)(cx_off + (uint)(ix0 + 5)) : -1;\n"
"        half4 h00 = (half4)(0.0h), h01 = h00, h02 = h00, h03 = h00;\n"
"        half4 h10 = (half4)(0.0h), h11 = h10, h12 = h10, h13 = h10;\n"
"        #pragma unroll\n"
"        for (uint ky = 0u; ky < 3u; ky++) {\n"
"            const int iy = (int)oy + (int)ky - 1;\n"
"            if ((uint)iy >= H) continue;\n"
"            const int ty  = (int)(cy_off + (uint)iy);\n"
"            const int wx0 = (int)((ci4 * 9u + ky * 3u) * 4u);\n"
"            half4 x0 = read_imageh(x_img, smp, (int2)(tx0, ty));\n"
"            half4 x1 = read_imageh(x_img, smp, (int2)(tx1, ty));\n"
"            half4 x2 = read_imageh(x_img, smp, (int2)(tx2, ty));\n"
"            half4 x3 = read_imageh(x_img, smp, (int2)(tx3, ty));\n"
"            Q4_C2X4_TAP(wx0 + 0, x0, x1, x2, x3);\n"
"            x0 = read_imageh(x_img, smp, (int2)(tx4, ty));\n"
"            Q4_C2X4_TAP(wx0 + 4, x1, x2, x3, x0);\n"
"            x1 = read_imageh(x_img, smp, (int2)(tx5, ty));\n"
"            Q4_C2X4_TAP(wx0 + 8, x2, x3, x0, x1);\n"
"        }\n"
"        a00 += convert_float4(h00); a01 += convert_float4(h01);\n"
"        a02 += convert_float4(h02); a03 += convert_float4(h03);\n"
"        a10 += convert_float4(h10); a11 += convert_float4(h11);\n"
"        a12 += convert_float4(h12); a13 += convert_float4(h13);\n"
"    }\n"
"#undef Q4_C2X4_TAP\n"
"#undef Q4_C2X4_ISUB\n"
"\n"
"    const uint sp = H * W;\n"
"    const uint b0 = co4_0 * sp + oy * W + ox0;\n"
"    if (has_res) {\n"
"        if (ox0 + 0u < W) y4[b0 + 0u] = a00 + res4[b0 + 0u];\n"
"        if (ox0 + 1u < W) y4[b0 + 1u] = a01 + res4[b0 + 1u];\n"
"        if (ox0 + 2u < W) y4[b0 + 2u] = a02 + res4[b0 + 2u];\n"
"        if (ox0 + 3u < W) y4[b0 + 3u] = a03 + res4[b0 + 3u];\n"
"        if (has_c1) {\n"
"            const uint b1 = co4_1 * sp + oy * W + ox0;\n"
"            if (ox0 + 0u < W) y4[b1 + 0u] = a10 + res4[b1 + 0u];\n"
"            if (ox0 + 1u < W) y4[b1 + 1u] = a11 + res4[b1 + 1u];\n"
"            if (ox0 + 2u < W) y4[b1 + 2u] = a12 + res4[b1 + 2u];\n"
"            if (ox0 + 3u < W) y4[b1 + 3u] = a13 + res4[b1 + 3u];\n"
"        }\n"
"    } else {\n"
"        if (ox0 + 0u < W) y4[b0 + 0u] = a00;\n"
"        if (ox0 + 1u < W) y4[b0 + 1u] = a01;\n"
"        if (ox0 + 2u < W) y4[b0 + 2u] = a02;\n"
"        if (ox0 + 3u < W) y4[b0 + 3u] = a03;\n"
"        if (has_c1) {\n"
"            const uint b1 = co4_1 * sp + oy * W + ox0;\n"
"            if (ox0 + 0u < W) y4[b1 + 0u] = a10;\n"
"            if (ox0 + 1u < W) y4[b1 + 1u] = a11;\n"
"            if (ox0 + 2u < W) y4[b1 + 2u] = a12;\n"
"            if (ox0 + 3u < W) y4[b1 + 3u] = a13;\n"
"        }\n"
"    }\n"
"}\n"
"\n"
"/* Dedicated 1x4 image2d_t 3x3 Conv for C_out4 == 1 (conv_out): max wave occupancy, 0 idle ALU! */\n"
"Q4_SG64 __kernel void k_vae_conv3x3_img2d_1x4(\n"
"    __read_only image2d_t  x_img,\n"
"    __read_only image2d_t  w_img,\n"
"    __global const float4 *bias4,\n"
"    __global const float4 *res4,\n"
"    __global float4       *y4,\n"
"    const uint C_in4,\n"
"    const uint C_out4,\n"
"    const uint H,\n"
"    const uint W,\n"
"    const uint c4_x_shift,\n"
"    const uint c4_x_mask,\n"
"    const int  has_res)\n"
"{\n"
"    const uint ox0 = get_global_id(0) * 4u;\n"
"    const uint oy  = get_global_id(1);\n"
"    const uint co4 = get_global_id(2);\n"
"    if (ox0 >= W || oy >= H || co4 >= C_out4) return;\n"
"    const sampler_t smp = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP | CLK_FILTER_NEAREST;\n"
"\n"
"    float4 a0 = bias4[co4], a1 = a0, a2 = a0, a3 = a0;\n"
"    const int ix0 = (int)ox0 - 1;\n"
"\n"
"#define Q4_C1X4_ISUB(WX, COMP, A, B, C, D) do { \\\n"
"    const half4 wa_ = read_imageh(w_img, smp, (int2)((WX), (int)co4)); \\\n"
"    h0 = mad(wa_, (half4)((A).COMP), h0); h1 = mad(wa_, (half4)((B).COMP), h1); \\\n"
"    h2 = mad(wa_, (half4)((C).COMP), h2); h3 = mad(wa_, (half4)((D).COMP), h3); \\\n"
"} while (0)\n"
"#define Q4_C1X4_TAP(WX0, A, B, C, D) do { \\\n"
"    Q4_C1X4_ISUB((WX0) + 0, s0, A, B, C, D); \\\n"
"    Q4_C1X4_ISUB((WX0) + 1, s1, A, B, C, D); \\\n"
"    Q4_C1X4_ISUB((WX0) + 2, s2, A, B, C, D); \\\n"
"    Q4_C1X4_ISUB((WX0) + 3, s3, A, B, C, D); \\\n"
"} while (0)\n"
"\n"
"    for (uint ci4 = 0u; ci4 < C_in4; ci4++) {\n"
"        const uint cx_off = (ci4 & c4_x_mask) * W;\n"
"        const uint cy_off = (ci4 >> c4_x_shift) * H;\n"
"        const int tx0 = ((uint)(ix0 + 0) < W) ? (int)(cx_off + (uint)(ix0 + 0)) : -1;\n"
"        const int tx1 = ((uint)(ix0 + 1) < W) ? (int)(cx_off + (uint)(ix0 + 1)) : -1;\n"
"        const int tx2 = ((uint)(ix0 + 2) < W) ? (int)(cx_off + (uint)(ix0 + 2)) : -1;\n"
"        const int tx3 = ((uint)(ix0 + 3) < W) ? (int)(cx_off + (uint)(ix0 + 3)) : -1;\n"
"        const int tx4 = ((uint)(ix0 + 4) < W) ? (int)(cx_off + (uint)(ix0 + 4)) : -1;\n"
"        const int tx5 = ((uint)(ix0 + 5) < W) ? (int)(cx_off + (uint)(ix0 + 5)) : -1;\n"
"        half4 h0 = (half4)(0.0h), h1 = h0, h2 = h0, h3 = h0;\n"
"        #pragma unroll\n"
"        for (uint ky = 0u; ky < 3u; ky++) {\n"
"            const int iy = (int)oy + (int)ky - 1;\n"
"            if ((uint)iy >= H) continue;\n"
"            const int ty  = (int)(cy_off + (uint)iy);\n"
"            const int wx0 = (int)((ci4 * 9u + ky * 3u) * 4u);\n"
"            half4 x0 = read_imageh(x_img, smp, (int2)(tx0, ty));\n"
"            half4 x1 = read_imageh(x_img, smp, (int2)(tx1, ty));\n"
"            half4 x2 = read_imageh(x_img, smp, (int2)(tx2, ty));\n"
"            half4 x3 = read_imageh(x_img, smp, (int2)(tx3, ty));\n"
"            Q4_C1X4_TAP(wx0 + 0, x0, x1, x2, x3);\n"
"            x0 = read_imageh(x_img, smp, (int2)(tx4, ty));\n"
"            Q4_C1X4_TAP(wx0 + 4, x1, x2, x3, x0);\n"
"            x1 = read_imageh(x_img, smp, (int2)(tx5, ty));\n"
"            Q4_C1X4_TAP(wx0 + 8, x2, x3, x0, x1);\n"
"        }\n"
"        a0 += convert_float4(h0); a1 += convert_float4(h1);\n"
"        a2 += convert_float4(h2); a3 += convert_float4(h3);\n"
"    }\n"
"#undef Q4_C1X4_TAP\n"
"#undef Q4_C1X4_ISUB\n"
"\n"
"    const uint base = co4 * (H * W) + oy * W + ox0;\n"
"    if (has_res) {\n"
"        if (ox0 + 0u < W) y4[base + 0u] = a0 + res4[base + 0u];\n"
"        if (ox0 + 1u < W) y4[base + 1u] = a1 + res4[base + 1u];\n"
"        if (ox0 + 2u < W) y4[base + 2u] = a2 + res4[base + 2u];\n"
"        if (ox0 + 3u < W) y4[base + 3u] = a3 + res4[base + 3u];\n"
"    } else {\n"
"        if (ox0 + 0u < W) y4[base + 0u] = a0;\n"
"        if (ox0 + 1u < W) y4[base + 1u] = a1;\n"
"        if (ox0 + 2u < W) y4[base + 2u] = a2;\n"
"        if (ox0 + 3u < W) y4[base + 3u] = a3;\n"
"    }\n"
"}\n"
"\n"
"/* Buffer-X + image2d_t W 2x4 Direct 3x3 Conv (zero weight duplication when tmp_img exceeds limits!) */\n"
"Q4_SG64 __kernel void k_vae_conv3x3_bufx_wimg_2x4(\n"
"    __global const half4  *x_f16,\n"
"    __read_only image2d_t  w_img,\n"
"    __global const float4 *bias4,\n"
"    __global const float4 *res4,\n"
"    __global float4       *y4,\n"
"    const uint C_in4,\n"
"    const uint C_out4,\n"
"    const uint H,\n"
"    const uint W,\n"
"    const int  has_res)\n"
"{\n"
"    const uint ox0   = get_global_id(0) * 4u;\n"
"    const uint oy    = get_global_id(1);\n"
"    const uint co4_0 = get_global_id(2) * 2u;\n"
"    const uint co4_1 = co4_0 + 1u;\n"
"    if (ox0 >= W || oy >= H || co4_0 >= C_out4) return;\n"
"    const sampler_t smp = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP | CLK_FILTER_NEAREST;\n"
"    const int has_c1 = (co4_1 < C_out4);\n"
"    const uint sp = H * W;\n"
"\n"
"    float4 a00 = bias4[co4_0], a01 = a00, a02 = a00, a03 = a00;\n"
"    float4 a10 = has_c1 ? bias4[co4_1] : (float4)(0.0f), a11 = a10, a12 = a10, a13 = a10;\n"
"    const int ix0 = (int)ox0 - 1;\n"
"\n"
"#define Q4_B2X4_ISUB(WX, COMP, A, B, C, D) do { \\\n"
"    const half4 wa_ = read_imageh(w_img, smp, (int2)((WX), (int)co4_0)); \\\n"
"    const half4 wb_ = read_imageh(w_img, smp, (int2)((WX), (int)co4_1)); \\\n"
"    h00 = mad(wa_, (half4)((A).COMP), h00); h01 = mad(wa_, (half4)((B).COMP), h01); \\\n"
"    h02 = mad(wa_, (half4)((C).COMP), h02); h03 = mad(wa_, (half4)((D).COMP), h03); \\\n"
"    h10 = mad(wb_, (half4)((A).COMP), h10); h11 = mad(wb_, (half4)((B).COMP), h11); \\\n"
"    h12 = mad(wb_, (half4)((C).COMP), h12); h13 = mad(wb_, (half4)((D).COMP), h13); \\\n"
"} while (0)\n"
"#define Q4_B2X4_TAP(WX0, A, B, C, D) do { \\\n"
"    Q4_B2X4_ISUB((WX0) + 0, s0, A, B, C, D); \\\n"
"    Q4_B2X4_ISUB((WX0) + 1, s1, A, B, C, D); \\\n"
"    Q4_B2X4_ISUB((WX0) + 2, s2, A, B, C, D); \\\n"
"    Q4_B2X4_ISUB((WX0) + 3, s3, A, B, C, D); \\\n"
"} while (0)\n"
"\n"
"    for (uint ci4 = 0u; ci4 < C_in4; ci4++) {\n"
"        half4 h00 = (half4)(0.0h), h01 = h00, h02 = h00, h03 = h00;\n"
"        half4 h10 = (half4)(0.0h), h11 = h10, h12 = h10, h13 = h10;\n"
"        const uint cbase = ci4 * sp;\n"
"        #pragma unroll\n"
"        for (uint ky = 0u; ky < 3u; ky++) {\n"
"            const int iy = (int)oy + (int)ky - 1;\n"
"            if ((uint)iy >= H) continue;\n"
"            const uint rbase = cbase + (uint)iy * W;\n"
"            const int  wx0   = (int)((ci4 * 9u + ky * 3u) * 4u);\n"
"            half4 x0 = ((uint)(ix0 + 0) < W) ? x_f16[rbase + (uint)(ix0 + 0)] : (half4)(0.0h);\n"
"            half4 x1 = ((uint)(ix0 + 1) < W) ? x_f16[rbase + (uint)(ix0 + 1)] : (half4)(0.0h);\n"
"            half4 x2 = ((uint)(ix0 + 2) < W) ? x_f16[rbase + (uint)(ix0 + 2)] : (half4)(0.0h);\n"
"            half4 x3 = ((uint)(ix0 + 3) < W) ? x_f16[rbase + (uint)(ix0 + 3)] : (half4)(0.0h);\n"
"            Q4_B2X4_TAP(wx0 + 0, x0, x1, x2, x3);\n"
"            x0 = ((uint)(ix0 + 4) < W) ? x_f16[rbase + (uint)(ix0 + 4)] : (half4)(0.0h);\n"
"            Q4_B2X4_TAP(wx0 + 4, x1, x2, x3, x0);\n"
"            x1 = ((uint)(ix0 + 5) < W) ? x_f16[rbase + (uint)(ix0 + 5)] : (half4)(0.0h);\n"
"            Q4_B2X4_TAP(wx0 + 8, x2, x3, x0, x1);\n"
"        }\n"
"        a00 += convert_float4(h00); a01 += convert_float4(h01);\n"
"        a02 += convert_float4(h02); a03 += convert_float4(h03);\n"
"        a10 += convert_float4(h10); a11 += convert_float4(h11);\n"
"        a12 += convert_float4(h12); a13 += convert_float4(h13);\n"
"    }\n"
"#undef Q4_B2X4_TAP\n"
"#undef Q4_B2X4_ISUB\n"
"\n"
"    const uint b0 = co4_0 * sp + oy * W + ox0;\n"
"    if (has_res) {\n"
"        if (ox0 + 0u < W) y4[b0 + 0u] = a00 + res4[b0 + 0u];\n"
"        if (ox0 + 1u < W) y4[b0 + 1u] = a01 + res4[b0 + 1u];\n"
"        if (ox0 + 2u < W) y4[b0 + 2u] = a02 + res4[b0 + 2u];\n"
"        if (ox0 + 3u < W) y4[b0 + 3u] = a03 + res4[b0 + 3u];\n"
"        if (has_c1) {\n"
"            const uint b1 = co4_1 * sp + oy * W + ox0;\n"
"            if (ox0 + 0u < W) y4[b1 + 0u] = a10 + res4[b1 + 0u];\n"
"            if (ox0 + 1u < W) y4[b1 + 1u] = a11 + res4[b1 + 1u];\n"
"            if (ox0 + 2u < W) y4[b1 + 2u] = a12 + res4[b1 + 2u];\n"
"            if (ox0 + 3u < W) y4[b1 + 3u] = a13 + res4[b1 + 3u];\n"
"        }\n"
"    } else {\n"
"        if (ox0 + 0u < W) y4[b0 + 0u] = a00;\n"
"        if (ox0 + 1u < W) y4[b0 + 1u] = a01;\n"
"        if (ox0 + 2u < W) y4[b0 + 2u] = a02;\n"
"        if (ox0 + 3u < W) y4[b0 + 3u] = a03;\n"
"        if (has_c1) {\n"
"            const uint b1 = co4_1 * sp + oy * W + ox0;\n"
"            if (ox0 + 0u < W) y4[b1 + 0u] = a10;\n"
"            if (ox0 + 1u < W) y4[b1 + 1u] = a11;\n"
"            if (ox0 + 2u < W) y4[b1 + 2u] = a12;\n"
"            if (ox0 + 3u < W) y4[b1 + 3u] = a13;\n"
"        }\n"
"    }\n"
"}\n"
"\n"
"/* Fused Nearest-2x Upsample + 3x3 pad=1 Conv (image2d_t W, exact 2D 4-tap collapse):\n"
" *   local={16,4,1} = 1 full wave-64 (64-way TP L1 W broadcast, 864 B LM halo);\n"
" *   reads 4x smaller x4[H,W] directly -> 16 MACs/isub (2.25x fewer MACs, -416..576 MiB DRAM!). */\n"
"Q4_SG64 __kernel void k_vae_up2x_conv3x3_img2d(\n"
"    __global const float4 *x4,\n"
"    __read_only image2d_t  w_img,\n"
"    __global const float4 *bias4,\n"
"    __global float4       *y4,\n"
"    const uint C_in4,\n"
"    const uint C_out4,\n"
"    const uint H,\n"
"    const uint W)\n"
"{\n"
"    const uint lx  = get_local_id(0);\n"
"    const uint ly  = get_local_id(1);\n"
"    const uint lid = ly * 16u + lx;\n"
"    const uint ix0 = get_group_id(0) * 16u;\n"
"    const uint iy0 = get_group_id(1) * 4u;\n"
"    const uint ix  = ix0 + lx;\n"
"    const uint iy  = iy0 + ly;\n"
"    const uint co4 = get_group_id(2);\n"
"    const uint sp  = H * W;\n"
"    const sampler_t smp = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP | CLK_FILTER_NEAREST;\n"
"\n"
"    __local half4 smX[6][18];\n"
"\n"
"    /* Precompute halo loader coordinates ONCE (0 divisions inside ci4 loop!) */\n"
"    const uint sy0  = lid / 18u;\n"
"    const uint sx0  = lid - sy0 * 18u;\n"
"    const int  iya  = (int)iy0 + (int)sy0 - 1;\n"
"    const int  ixa  = (int)ix0 + (int)sx0 - 1;\n"
"    const int  ok_a = ((uint)iya < H && (uint)ixa < W);\n"
"    const uint offa = ok_a ? ((uint)iya * W + (uint)ixa) : 0u;\n"
"\n"
"    const uint id1  = lid + 64u;\n"
"    const uint sy1  = (lid < 44u) ? (id1 / 18u) : 0u;\n"
"    const uint sx1  = (lid < 44u) ? (id1 - sy1 * 18u) : 0u;\n"
"    const int  iyb  = (int)iy0 + (int)sy1 - 1;\n"
"    const int  ixb  = (int)ix0 + (int)sx1 - 1;\n"
"    const int  ok_b = (lid < 44u && (uint)iyb < H && (uint)ixb < W);\n"
"    const uint offb = ok_b ? ((uint)iyb * W + (uint)ixb) : 0u;\n"
"\n"
"    float4 a00 = (co4 < C_out4) ? bias4[co4] : (float4)(0.0f);\n"
"    float4 a01 = a00, a10 = a00, a11 = a00;\n"
"\n"
"#define Q4_UP2X_IMG_STEP(COMP, ISUB) do { \\\n"
"    const int wb_ = (int)(ci4 * 36u + (ISUB)); \\\n"
"    const half4 w00 = read_imageh(w_img, smp, (int2)(wb_ +  0, (int)co4)); \\\n"
"    const half4 w01 = read_imageh(w_img, smp, (int2)(wb_ +  4, (int)co4)); \\\n"
"    const half4 w02 = read_imageh(w_img, smp, (int2)(wb_ +  8, (int)co4)); \\\n"
"    const half4 w10 = read_imageh(w_img, smp, (int2)(wb_ + 12, (int)co4)); \\\n"
"    const half4 w11 = read_imageh(w_img, smp, (int2)(wb_ + 16, (int)co4)); \\\n"
"    const half4 w12 = read_imageh(w_img, smp, (int2)(wb_ + 20, (int)co4)); \\\n"
"    const half4 w20 = read_imageh(w_img, smp, (int2)(wb_ + 24, (int)co4)); \\\n"
"    const half4 w21 = read_imageh(w_img, smp, (int2)(wb_ + 28, (int)co4)); \\\n"
"    const half4 w22 = read_imageh(w_img, smp, (int2)(wb_ + 32, (int)co4)); \\\n"
"    const half4 r0_01 = w00 + w01, r0_12 = w01 + w02; \\\n"
"    const half4 r1_01 = w10 + w11, r1_12 = w11 + w12; \\\n"
"    const half4 r2_01 = w20 + w21, r2_12 = w21 + w22; \\\n"
"    h00 = mad(w00, (half4)(tL.COMP), mad(r0_12, (half4)(tC.COMP), mad(w10 + w20, (half4)(mL.COMP), mad(r1_12 + r2_12, (half4)(mC.COMP), h00)))); \\\n"
"    h01 = mad(r0_01, (half4)(tC.COMP), mad(w02, (half4)(tR.COMP), mad(r1_01 + r2_01, (half4)(mC.COMP), mad(w12 + w22, (half4)(mR.COMP), h01)))); \\\n"
"    h10 = mad(w00 + w10, (half4)(mL.COMP), mad(r0_12 + r1_12, (half4)(mC.COMP), mad(w20, (half4)(bL.COMP), mad(r2_12, (half4)(bC.COMP), h10)))); \\\n"
"    h11 = mad(r0_01 + r1_01, (half4)(mC.COMP), mad(w02 + w12, (half4)(mR.COMP), mad(r2_01, (half4)(bC.COMP), mad(w22, (half4)(bR.COMP), h11)))); \\\n"
"} while (0)\n"
"\n"
"    for (uint ci4 = 0u; ci4 < C_in4; ci4++) {\n"
"        const uint xbase = ci4 * sp;\n"
"        smX[sy0][sx0] = ok_a ? f4_to_h4(x4[xbase + offa]) : (half4)(0.0h);\n"
"        if (lid < 44u) smX[sy1][sx1] = ok_b ? f4_to_h4(x4[xbase + offb]) : (half4)(0.0h);\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"\n"
"        const half4 tL = smX[ly + 0u][lx + 0u], tC = smX[ly + 0u][lx + 1u], tR = smX[ly + 0u][lx + 2u];\n"
"        const half4 mL = smX[ly + 1u][lx + 0u], mC = smX[ly + 1u][lx + 1u], mR = smX[ly + 1u][lx + 2u];\n"
"        const half4 bL = smX[ly + 2u][lx + 0u], bC = smX[ly + 2u][lx + 1u], bR = smX[ly + 2u][lx + 2u];\n"
"        half4 h00 = (half4)(0.0h), h01 = h00, h10 = h00, h11 = h00;\n"
"        Q4_UP2X_IMG_STEP(s0, 0u);\n"
"        Q4_UP2X_IMG_STEP(s1, 1u);\n"
"        Q4_UP2X_IMG_STEP(s2, 2u);\n"
"        Q4_UP2X_IMG_STEP(s3, 3u);\n"
"        a00 += convert_float4(h00); a01 += convert_float4(h01);\n"
"        a10 += convert_float4(h10); a11 += convert_float4(h11);\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"    }\n"
"#undef Q4_UP2X_IMG_STEP\n"
"\n"
"    if (ix < W && iy < H && co4 < C_out4) {\n"
"        const uint H2 = H * 2u, W2 = W * 2u;\n"
"        const uint row0 = co4 * (H2 * W2) + (iy * 2u) * W2 + ix * 2u;\n"
"        y4[row0 + 0u]      = a00;\n"
"        y4[row0 + 1u]      = a01;\n"
"        y4[row0 + W2 + 0u] = a10;\n"
"        y4[row0 + W2 + 1u] = a11;\n"
"    }\n"
"}\n"
"#endif\n"
"\n"
"/* Fused Nearest-2x Upsample + 3x3 pad=1 Conv (BN=32 buffer-weight fallback when !has_img2d) */\n"
"Q4_SG64 __kernel void k_vae_up2x_conv3x3_buf(\n"
"    __global const float4 *x4,\n"
"    __global const half4  *w_f16,\n"
"    __global const float4 *bias4,\n"
"    __global float4       *y4,\n"
"    const uint C_in4,\n"
"    const uint C_out4,\n"
"    const uint H,\n"
"    const uint W)\n"
"{\n"
"    const uint lx   = get_local_id(0);\n"
"    const uint ly   = get_local_id(1);\n"
"    const uint lid  = ly * 16u + lx;\n"
"    const uint ix0  = get_group_id(0) * 16u;\n"
"    const uint iy0  = get_group_id(1) * 4u;\n"
"    const uint ix   = ix0 + lx;\n"
"    const uint iy   = iy0 + ly;\n"
"    const uint co4  = get_group_id(2);\n"
"    const uint sp   = H * W;\n"
"    const uint n_kb = (C_in4 + 3u) >> 2u;\n"
"    const uint cb   = co4 >> 3u;\n"
"    const uint ly_w = co4 & 7u;\n"
"\n"
"    __local half4 smX[6][18];\n"
"\n"
"    const uint sy0  = lid / 18u;\n"
"    const uint sx0  = lid - sy0 * 18u;\n"
"    const int  iya  = (int)iy0 + (int)sy0 - 1;\n"
"    const int  ixa  = (int)ix0 + (int)sx0 - 1;\n"
"    const int  ok_a = ((uint)iya < H && (uint)ixa < W);\n"
"    const uint offa = ok_a ? ((uint)iya * W + (uint)ixa) : 0u;\n"
"\n"
"    const uint id1  = lid + 64u;\n"
"    const uint sy1  = (lid < 44u) ? (id1 / 18u) : 0u;\n"
"    const uint sx1  = (lid < 44u) ? (id1 - sy1 * 18u) : 0u;\n"
"    const int  iyb  = (int)iy0 + (int)sy1 - 1;\n"
"    const int  ixb  = (int)ix0 + (int)sx1 - 1;\n"
"    const int  ok_b = (lid < 44u && (uint)iyb < H && (uint)ixb < W);\n"
"    const uint offb = ok_b ? ((uint)iyb * W + (uint)ixb) : 0u;\n"
"\n"
"    float4 a00 = (co4 < C_out4) ? bias4[co4] : (float4)(0.0f);\n"
"    float4 a01 = a00, a10 = a00, a11 = a00;\n"
"\n"
"#define Q4_UP2X_BUF_STEP(COMP, ISUB) do { \\\n"
"    const uint wb_ = w_ci_base + (ISUB); \\\n"
"    const half4 w00 = w_f16[wb_ + 0u * 128u]; const half4 w01 = w_f16[wb_ + 1u * 128u]; const half4 w02 = w_f16[wb_ + 2u * 128u]; \\\n"
"    const half4 w10 = w_f16[wb_ + 3u * 128u]; const half4 w11 = w_f16[wb_ + 4u * 128u]; const half4 w12 = w_f16[wb_ + 5u * 128u]; \\\n"
"    const half4 w20 = w_f16[wb_ + 6u * 128u]; const half4 w21 = w_f16[wb_ + 7u * 128u]; const half4 w22 = w_f16[wb_ + 8u * 128u]; \\\n"
"    const half4 r0_01 = w00 + w01, r0_12 = w01 + w02; \\\n"
"    const half4 r1_01 = w10 + w11, r1_12 = w11 + w12; \\\n"
"    const half4 r2_01 = w20 + w21, r2_12 = w21 + w22; \\\n"
"    h00 = mad(w00, (half4)(tL.COMP), mad(r0_12, (half4)(tC.COMP), mad(w10 + w20, (half4)(mL.COMP), mad(r1_12 + r2_12, (half4)(mC.COMP), h00)))); \\\n"
"    h01 = mad(r0_01, (half4)(tC.COMP), mad(w02, (half4)(tR.COMP), mad(r1_01 + r2_01, (half4)(mC.COMP), mad(w12 + w22, (half4)(mR.COMP), h01)))); \\\n"
"    h10 = mad(w00 + w10, (half4)(mL.COMP), mad(r0_12 + r1_12, (half4)(mC.COMP), mad(w20, (half4)(bL.COMP), mad(r2_12, (half4)(bC.COMP), h10)))); \\\n"
"    h11 = mad(r0_01 + r1_01, (half4)(mC.COMP), mad(w02 + w12, (half4)(mR.COMP), mad(r2_01, (half4)(bC.COMP), mad(w22, (half4)(bR.COMP), h11)))); \\\n"
"} while (0)\n"
"\n"
"    for (uint ci4 = 0u; ci4 < C_in4; ci4++) {\n"
"        const uint xbase = ci4 * sp;\n"
"        smX[sy0][sx0] = ok_a ? f4_to_h4(x4[xbase + offa]) : (half4)(0.0h);\n"
"        if (lid < 44u) smX[sy1][sx1] = ok_b ? f4_to_h4(x4[xbase + offb]) : (half4)(0.0h);\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"\n"
"        const half4 tL = smX[ly + 0u][lx + 0u], tC = smX[ly + 0u][lx + 1u], tR = smX[ly + 0u][lx + 2u];\n"
"        const half4 mL = smX[ly + 1u][lx + 0u], mC = smX[ly + 1u][lx + 1u], mR = smX[ly + 1u][lx + 2u];\n"
"        const half4 bL = smX[ly + 2u][lx + 0u], bC = smX[ly + 2u][lx + 1u], bR = smX[ly + 2u][lx + 2u];\n"
"        const uint kb = ci4 >> 2u;\n"
"        const uint ki = ci4 & 3u;\n"
"        const uint w_ci_base = (cb * n_kb + kb) * (9u * 128u) + ki * 32u + ly_w * 4u;\n"
"        half4 h00 = (half4)(0.0h), h01 = h00, h10 = h00, h11 = h00;\n"
"        Q4_UP2X_BUF_STEP(s0, 0u);\n"
"        Q4_UP2X_BUF_STEP(s1, 1u);\n"
"        Q4_UP2X_BUF_STEP(s2, 2u);\n"
"        Q4_UP2X_BUF_STEP(s3, 3u);\n"
"        a00 += convert_float4(h00); a01 += convert_float4(h01);\n"
"        a10 += convert_float4(h10); a11 += convert_float4(h11);\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"    }\n"
"#undef Q4_UP2X_BUF_STEP\n"
"\n"
"    if (ix < W && iy < H && co4 < C_out4) {\n"
"        const uint H2 = H * 2u, W2 = W * 2u;\n"
"        const uint row0 = co4 * (H2 * W2) + (iy * 2u) * W2 + ix * 2u;\n"
"        y4[row0 + 0u]      = a00;\n"
"        y4[row0 + 1u]      = a01;\n"
"        y4[row0 + W2 + 0u] = a10;\n"
"        y4[row0 + W2 + 1u] = a11;\n"
"    }\n"
"}\n";

static const char k_vae_ocl_src_part3[] =
"/* Buffer-path BN=32 Halo-LM Direct 3x3 Conv (fallback when !has_img2d) */\n"
"Q4_SG64 __kernel void k_vae_conv3x3_nc4hw4(\n"
"    __global const half4  *x_f16,\n"
"    __global const half4  *w_f16,\n"
"    __global const float4 *bias4,\n"
"    __global const float4 *res4,\n"
"    __global float4       *y4,\n"
"    const uint C_in4,\n"
"    const uint C_out4,\n"
"    const uint H,\n"
"    const uint W,\n"
"    const int  has_res)\n"
"{\n"
"    const uint lx   = get_local_id(0);\n"
"    const uint ly   = get_local_id(1);\n"
"    const uint ox0  = get_group_id(0) * 16u;\n"
"    const uint oy0  = get_group_id(1) * 4u;\n"
"    const uint cb   = get_group_id(2);\n"
"    const uint co4  = cb * 8u + ly;\n"
"    const uint n_kb = (C_in4 + 3u) >> 2u;\n"
"    const uint sp   = H * W;\n"
"\n"
"    __local half4 smX[4][6][18];\n"
"\n"
"    float4 a0 = (co4 < C_out4) ? bias4[co4] : (float4)(0.0f);\n"
"    float4 a1 = a0, a2 = a0, a3 = a0;\n"
"\n"
"    const uint h_ki  = ly >> 1u;\n"
"    const uint h_sy0 = (ly & 1u) * 3u;\n"
"    const uint h_ox  = ox0 + lx;\n"
"    const int  b_ok  = (ly < 4u && lx < 12u);\n"
"    const uint b_sy  = lx >> 1u;\n"
"    const uint b_sx  = (lx & 1u) ? 17u : 0u;\n"
"    const int  b_ix  = (int)ox0 + ((lx & 1u) ? 16 : -1);\n"
"    const int  b_iy  = (int)oy0 + (int)b_sy - 1;\n"
"\n"
"    for (uint kb = 0u; kb < n_kb; kb++) {\n"
"        const uint ci4_i = kb * 4u + h_ki;\n"
"        const int  in_cx = (ci4_i < C_in4 && h_ox < W);\n"
"        const uint xbase = ci4_i * sp;\n"
"        #pragma unroll\n"
"        for (uint r = 0u; r < 3u; r++) {\n"
"            const uint sy = h_sy0 + r;\n"
"            const int  iy = (int)oy0 + (int)sy - 1;\n"
"            smX[h_ki][sy][lx + 1u] = (in_cx && iy >= 0 && iy < (int)H)\n"
"                                   ? x_f16[xbase + (uint)iy * W + h_ox] : (half4)(0.0h);\n"
"        }\n"
"        if (b_ok) {\n"
"            const uint ci4_b = kb * 4u + ly;\n"
"            smX[ly][b_sy][b_sx] = (ci4_b < C_in4 && b_iy >= 0 && b_iy < (int)H && b_ix >= 0 && b_ix < (int)W)\n"
"                                ? x_f16[ci4_b * sp + (uint)b_iy * W + (uint)b_ix] : (half4)(0.0h);\n"
"        }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"\n"
"        const uint w_kb_base = (cb * n_kb + kb) * (9u * 128u) + ly * 4u;\n"
"        for (uint kx = 0u; kx < 3u; kx++) {\n"
"            const uint sx    = lx + kx;\n"
"            const uint w_kx0 = w_kb_base + (0u * 3u + kx) * 128u;\n"
"            const uint w_kx1 = w_kb_base + (1u * 3u + kx) * 128u;\n"
"            const uint w_kx2 = w_kb_base + (2u * 3u + kx) * 128u;\n"
"            half4 h0 = (half4)(0.0h), h1 = h0, h2 = h0, h3 = h0;\n"
"            #pragma unroll\n"
"            for (uint ki = 0u; ki < 4u; ki++) {\n"
"                const uint kio = ki * 32u;\n"
"                half4 r0 = smX[ki][0u][sx];\n"
"                half4 r1 = smX[ki][1u][sx];\n"
"                half4 r2 = smX[ki][2u][sx];\n"
"                half4 r3 = smX[ki][3u][sx];\n"
"                {\n"
"                    const uint  wb = w_kx0 + kio;\n"
"                    const half4 w0 = w_f16[wb + 0u], w1 = w_f16[wb + 1u];\n"
"                    const half4 w2 = w_f16[wb + 2u], w3 = w_f16[wb + 3u];\n"
"                    h0 = mad(w3, (half4)(r0.s3), mad(w2, (half4)(r0.s2), mad(w1, (half4)(r0.s1), mad(w0, (half4)(r0.s0), h0))));\n"
"                    h1 = mad(w3, (half4)(r1.s3), mad(w2, (half4)(r1.s2), mad(w1, (half4)(r1.s1), mad(w0, (half4)(r1.s0), h1))));\n"
"                    h2 = mad(w3, (half4)(r2.s3), mad(w2, (half4)(r2.s2), mad(w1, (half4)(r2.s1), mad(w0, (half4)(r2.s0), h2))));\n"
"                    h3 = mad(w3, (half4)(r3.s3), mad(w2, (half4)(r3.s2), mad(w1, (half4)(r3.s1), mad(w0, (half4)(r3.s0), h3))));\n"
"                }\n"
"                r0 = smX[ki][4u][sx];\n"
"                {\n"
"                    const uint  wb = w_kx1 + kio;\n"
"                    const half4 w0 = w_f16[wb + 0u], w1 = w_f16[wb + 1u];\n"
"                    const half4 w2 = w_f16[wb + 2u], w3 = w_f16[wb + 3u];\n"
"                    h0 = mad(w3, (half4)(r1.s3), mad(w2, (half4)(r1.s2), mad(w1, (half4)(r1.s1), mad(w0, (half4)(r1.s0), h0))));\n"
"                    h1 = mad(w3, (half4)(r2.s3), mad(w2, (half4)(r2.s2), mad(w1, (half4)(r2.s1), mad(w0, (half4)(r2.s0), h1))));\n"
"                    h2 = mad(w3, (half4)(r3.s3), mad(w2, (half4)(r3.s2), mad(w1, (half4)(r3.s1), mad(w0, (half4)(r3.s0), h2))));\n"
"                    h3 = mad(w3, (half4)(r0.s3), mad(w2, (half4)(r0.s2), mad(w1, (half4)(r0.s1), mad(w0, (half4)(r0.s0), h3))));\n"
"                }\n"
"                r1 = smX[ki][5u][sx];\n"
"                {\n"
"                    const uint  wb = w_kx2 + kio;\n"
"                    const half4 w0 = w_f16[wb + 0u], w1 = w_f16[wb + 1u];\n"
"                    const half4 w2 = w_f16[wb + 2u], w3 = w_f16[wb + 3u];\n"
"                    h0 = mad(w3, (half4)(r2.s3), mad(w2, (half4)(r2.s2), mad(w1, (half4)(r2.s1), mad(w0, (half4)(r2.s0), h0))));\n"
"                    h1 = mad(w3, (half4)(r3.s3), mad(w2, (half4)(r3.s2), mad(w1, (half4)(r3.s1), mad(w0, (half4)(r3.s0), h1))));\n"
"                    h2 = mad(w3, (half4)(r0.s3), mad(w2, (half4)(r0.s2), mad(w1, (half4)(r0.s1), mad(w0, (half4)(r0.s0), h2))));\n"
"                    h3 = mad(w3, (half4)(r1.s3), mad(w2, (half4)(r1.s2), mad(w1, (half4)(r1.s1), mad(w0, (half4)(r1.s0), h3))));\n"
"                }\n"
"            }\n"
"            a0 += convert_float4(h0);\n"
"            a1 += convert_float4(h1);\n"
"            a2 += convert_float4(h2);\n"
"            a3 += convert_float4(h3);\n"
"        }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"    }\n"
"\n"
"    const uint ox = ox0 + lx;\n"
"    if (ox < W && co4 < C_out4) {\n"
"        const uint base = co4 * sp + oy0 * W + ox;\n"
"        if (has_res) {\n"
"            if (oy0 + 0u < H) y4[base + 0u * W] = a0 + res4[base + 0u * W];\n"
"            if (oy0 + 1u < H) y4[base + 1u * W] = a1 + res4[base + 1u * W];\n"
"            if (oy0 + 2u < H) y4[base + 2u * W] = a2 + res4[base + 2u * W];\n"
"            if (oy0 + 3u < H) y4[base + 3u * W] = a3 + res4[base + 3u * W];\n"
"        } else {\n"
"            if (oy0 + 0u < H) y4[base + 0u * W] = a0;\n"
"            if (oy0 + 1u < H) y4[base + 1u * W] = a1;\n"
"            if (oy0 + 2u < H) y4[base + 2u * W] = a2;\n"
"            if (oy0 + 3u < H) y4[base + 3u * W] = a3;\n"
"        }\n"
"    }\n"
"}\n"
"\n"
"/* Buffer-path W >= 32, C_out4 == 1 Direct 3x3 6-load-4-out Horizontal Window */\n"
"Q4_SG64 __kernel void k_vae_conv3x3_nc4hw4_win6_w32(\n"
"    __global const half4  *x_f16,\n"
"    __global const half4  *w_f16,\n"
"    __global const float4 *bias4,\n"
"    __global const float4 *res4,\n"
"    __global float4       *y4,\n"
"    const uint C_in4,\n"
"    const uint C_out4,\n"
"    const uint H,\n"
"    const uint W,\n"
"    const int  has_res)\n"
"{\n"
"    const uint ox0 = get_global_id(0) * 4u;\n"
"    const uint oy  = get_global_id(1);\n"
"    if (ox0 >= W || oy >= H || C_out4 == 0u) return;\n"
"    const uint sp   = H * W;\n"
"    const uint n_kb = (C_in4 + 3u) >> 2u;\n"
"\n"
"    float4 a0 = bias4[0], a1 = a0, a2 = a0, a3 = a0;\n"
"    const int ix0 = (int)ox0 - 1;\n"
"\n"
"    for (uint kb = 0u; kb < n_kb; kb++) {\n"
"        for (uint ky = 0u; ky < 3u; ky++) {\n"
"            const int iy = (int)oy + (int)ky - 1;\n"
"            if (iy < 0 || iy >= (int)H) continue;\n"
"            const uint y_row     = (uint)iy * W;\n"
"            const uint w_ky_base = (kb * 9u + ky * 3u) * 128u;\n"
"            half4 h0 = (half4)(0.0h), h1 = h0, h2 = h0, h3 = h0;\n"
"            #pragma unroll\n"
"            for (uint ki = 0u; ki < 4u; ki++) {\n"
"                const uint ci4 = kb * 4u + ki;\n"
"                if (ci4 >= C_in4) break;\n"
"                const uint rbase = ci4 * sp + y_row;\n"
"                const half4 x0 = (ix0 + 0 >= 0 && ix0 + 0 < (int)W) ? x_f16[rbase + (uint)(ix0 + 0)] : (half4)(0.0h);\n"
"                const half4 x1 = (ix0 + 1 >= 0 && ix0 + 1 < (int)W) ? x_f16[rbase + (uint)(ix0 + 1)] : (half4)(0.0h);\n"
"                const half4 x2 = (ix0 + 2 >= 0 && ix0 + 2 < (int)W) ? x_f16[rbase + (uint)(ix0 + 2)] : (half4)(0.0h);\n"
"                const half4 x3 = (ix0 + 3 >= 0 && ix0 + 3 < (int)W) ? x_f16[rbase + (uint)(ix0 + 3)] : (half4)(0.0h);\n"
"                const half4 x4 = (ix0 + 4 >= 0 && ix0 + 4 < (int)W) ? x_f16[rbase + (uint)(ix0 + 4)] : (half4)(0.0h);\n"
"                const half4 x5 = (ix0 + 5 >= 0 && ix0 + 5 < (int)W) ? x_f16[rbase + (uint)(ix0 + 5)] : (half4)(0.0h);\n"
"                const uint kio = ki * 32u;\n"
"                {\n"
"                    const uint  wb = w_ky_base + 0u * 128u + kio;\n"
"                    const half4 w0 = w_f16[wb + 0u], w1 = w_f16[wb + 1u];\n"
"                    const half4 w2 = w_f16[wb + 2u], w3 = w_f16[wb + 3u];\n"
"                    h0 = mad(w3, (half4)(x0.s3), mad(w2, (half4)(x0.s2), mad(w1, (half4)(x0.s1), mad(w0, (half4)(x0.s0), h0))));\n"
"                    h1 = mad(w3, (half4)(x1.s3), mad(w2, (half4)(x1.s2), mad(w1, (half4)(x1.s1), mad(w0, (half4)(x1.s0), h1))));\n"
"                    h2 = mad(w3, (half4)(x2.s3), mad(w2, (half4)(x2.s2), mad(w1, (half4)(x2.s1), mad(w0, (half4)(x2.s0), h2))));\n"
"                    h3 = mad(w3, (half4)(x3.s3), mad(w2, (half4)(x3.s2), mad(w1, (half4)(x3.s1), mad(w0, (half4)(x3.s0), h3))));\n"
"                }\n"
"                {\n"
"                    const uint  wb = w_ky_base + 1u * 128u + kio;\n"
"                    const half4 w0 = w_f16[wb + 0u], w1 = w_f16[wb + 1u];\n"
"                    const half4 w2 = w_f16[wb + 2u], w3 = w_f16[wb + 3u];\n"
"                    h0 = mad(w3, (half4)(x1.s3), mad(w2, (half4)(x1.s2), mad(w1, (half4)(x1.s1), mad(w0, (half4)(x1.s0), h0))));\n"
"                    h1 = mad(w3, (half4)(x2.s3), mad(w2, (half4)(x2.s2), mad(w1, (half4)(x2.s1), mad(w0, (half4)(x2.s0), h1))));\n"
"                    h2 = mad(w3, (half4)(x3.s3), mad(w2, (half4)(x3.s2), mad(w1, (half4)(x3.s1), mad(w0, (half4)(x3.s0), h2))));\n"
"                    h3 = mad(w3, (half4)(x4.s3), mad(w2, (half4)(x4.s2), mad(w1, (half4)(x4.s1), mad(w0, (half4)(x4.s0), h3))));\n"
"                }\n"
"                {\n"
"                    const uint  wb = w_ky_base + 2u * 128u + kio;\n"
"                    const half4 w0 = w_f16[wb + 0u], w1 = w_f16[wb + 1u];\n"
"                    const half4 w2 = w_f16[wb + 2u], w3 = w_f16[wb + 3u];\n"
"                    h0 = mad(w3, (half4)(x2.s3), mad(w2, (half4)(x2.s2), mad(w1, (half4)(x2.s1), mad(w0, (half4)(x2.s0), h0))));\n"
"                    h1 = mad(w3, (half4)(x3.s3), mad(w2, (half4)(x3.s2), mad(w1, (half4)(x3.s1), mad(w0, (half4)(x3.s0), h1))));\n"
"                    h2 = mad(w3, (half4)(x4.s3), mad(w2, (half4)(x4.s2), mad(w1, (half4)(x4.s1), mad(w0, (half4)(x4.s0), h2))));\n"
"                    h3 = mad(w3, (half4)(x5.s3), mad(w2, (half4)(x5.s2), mad(w1, (half4)(x5.s1), mad(w0, (half4)(x5.s0), h3))));\n"
"                }\n"
"            }\n"
"            a0 += convert_float4(h0);\n"
"            a1 += convert_float4(h1);\n"
"            a2 += convert_float4(h2);\n"
"            a3 += convert_float4(h3);\n"
"        }\n"
"    }\n"
"\n"
"    const uint base = oy * W + ox0;\n"
"    if (has_res) {\n"
"        if (ox0 + 0u < W) y4[base + 0u] = a0 + res4[base + 0u];\n"
"        if (ox0 + 1u < W) y4[base + 1u] = a1 + res4[base + 1u];\n"
"        if (ox0 + 2u < W) y4[base + 2u] = a2 + res4[base + 2u];\n"
"        if (ox0 + 3u < W) y4[base + 3u] = a3 + res4[base + 3u];\n"
"    } else {\n"
"        if (ox0 + 0u < W) y4[base + 0u] = a0;\n"
"        if (ox0 + 1u < W) y4[base + 1u] = a1;\n"
"        if (ox0 + 2u < W) y4[base + 2u] = a2;\n"
"        if (ox0 + 3u < W) y4[base + 3u] = a3;\n"
"    }\n"
"}\n"
"\n"
"/* NC4HW4 LM-Tiled 1x1 Conv: local={16,8,1}, BM=64 px, BN=32, BK=16, mad(half4) */\n"
"Q4_SG64 __kernel void k_vae_conv1x1_nc4hw4(\n"
"    __global const half4  *x_f16,\n"
"    __global const half4  *w_f16,\n"
"    __global const float4 *bias4,\n"
"    __global const float4 *res4,\n"
"    __global float4       *y4,\n"
"    const uint C_in4,\n"
"    const uint C_out4,\n"
"    const uint sp,\n"
"    const int  has_res)\n"
"{\n"
"    const uint lx   = get_local_id(0);\n"
"    const uint ly   = get_local_id(1);\n"
"    const uint lid  = ly * 16u + lx;\n"
"    const uint p0   = get_group_id(0) * 64u;\n"
"    const uint cb   = get_group_id(1);\n"
"    const uint co4  = cb * 8u + ly;\n"
"    const uint n_kb = (C_in4 + 3u) >> 2u;\n"
"\n"
"    __local half4 smX[4][64];\n"
"\n"
"    float4 a0 = (co4 < C_out4) ? bias4[co4] : (float4)(0.0f);\n"
"    float4 a1 = a0, a2 = a0, a3 = a0;\n"
"\n"
"    for (uint kb = 0u; kb < n_kb; kb++) {\n"
"        for (uint idx = lid; idx < 256u; idx += 128u) {\n"
"            const uint ki  = idx >> 6u;\n"
"            const uint pm  = idx & 63u;\n"
"            const uint ci4 = kb * 4u + ki;\n"
"            const uint gp  = p0 + pm;\n"
"            smX[ki][pm] = (ci4 < C_in4 && gp < sp) ? x_f16[ci4 * sp + gp] : (half4)(0.0h);\n"
"        }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"\n"
"        const uint w_kb = (cb * n_kb + kb) * 128u + ly * 4u;\n"
"        half4 h0 = (half4)(0.0h), h1 = h0, h2 = h0, h3 = h0;\n"
"        #pragma unroll\n"
"        for (uint ki = 0u; ki < 4u; ki++) {\n"
"            const half4 x0 = smX[ki][lx +  0u];\n"
"            const half4 x1 = smX[ki][lx + 16u];\n"
"            const half4 x2 = smX[ki][lx + 32u];\n"
"            const half4 x3 = smX[ki][lx + 48u];\n"
"            const uint  wb = w_kb + ki * 32u;\n"
"            const half4 w0 = w_f16[wb + 0u], w1 = w_f16[wb + 1u];\n"
"            const half4 w2 = w_f16[wb + 2u], w3 = w_f16[wb + 3u];\n"
"            h0 = mad(w3, (half4)(x0.s3), mad(w2, (half4)(x0.s2), mad(w1, (half4)(x0.s1), mad(w0, (half4)(x0.s0), h0))));\n"
"            h1 = mad(w3, (half4)(x1.s3), mad(w2, (half4)(x1.s2), mad(w1, (half4)(x1.s1), mad(w0, (half4)(x1.s0), h1))));\n"
"            h2 = mad(w3, (half4)(x2.s3), mad(w2, (half4)(x2.s2), mad(w1, (half4)(x2.s1), mad(w0, (half4)(x2.s0), h2))));\n"
"            h3 = mad(w3, (half4)(x3.s3), mad(w2, (half4)(x3.s2), mad(w1, (half4)(x3.s1), mad(w0, (half4)(x3.s0), h3))));\n"
"        }\n"
"        a0 += convert_float4(h0);\n"
"        a1 += convert_float4(h1);\n"
"        a2 += convert_float4(h2);\n"
"        a3 += convert_float4(h3);\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"    }\n"
"\n"
"    if (co4 < C_out4) {\n"
"        const uint base = co4 * sp + p0 + lx;\n"
"        if (has_res) {\n"
"            if (p0 + lx +  0u < sp) y4[base +  0u] = a0 + res4[base +  0u];\n"
"            if (p0 + lx + 16u < sp) y4[base + 16u] = a1 + res4[base + 16u];\n"
"            if (p0 + lx + 32u < sp) y4[base + 32u] = a2 + res4[base + 32u];\n"
"            if (p0 + lx + 48u < sp) y4[base + 48u] = a3 + res4[base + 48u];\n"
"        } else {\n"
"            if (p0 + lx +  0u < sp) y4[base +  0u] = a0;\n"
"            if (p0 + lx + 16u < sp) y4[base + 16u] = a1;\n"
"            if (p0 + lx + 32u < sp) y4[base + 32u] = a2;\n"
"            if (p0 + lx + 48u < sp) y4[base + 48u] = a3;\n"
"        }\n"
"    }\n"
"}\n"
"\n"
"/* Coalesced NC4HW4 2x nearest upsample + FP32 -> half4 (fallback when fused up2x disabled) */\n"
"Q4_SG64 __kernel void k_vae_upsample2x_nc4hw4(\n"
"    __global const float4 *x4,\n"
"    __global half4        *y_f16,\n"
"    const uint C4,\n"
"    const uint H,\n"
"    const uint W)\n"
"{\n"
"    const uint ox = get_global_id(0);\n"
"    const uint oy = get_global_id(1);\n"
"    const uint c4 = get_global_id(2);\n"
"    const uint H2 = H * 2u, W2 = W * 2u;\n"
"    if (ox >= W2 || oy >= H2 || c4 >= C4) return;\n"
"    const uint src = (c4 * H + (oy >> 1u)) * W + (ox >> 1u);\n"
"    const uint dst = (c4 * H2 + oy) * W2 + ox;\n"
"    y_f16[dst] = f4_to_h4(x4[src]);\n"
"}\n"
"\n"
"/* Transpose QKV NC4HW4 [3*C4, S] -> row-major [S, 3*C4] for 100% coalesced mid_attn */\n"
"Q4_SG64 __kernel void k_vae_qkv_nc4_to_row(\n"
"    __global const float4 *src_nc4,\n"
"    __global float4       *dst_row,\n"
"    const uint N_c4,\n"
"    const uint S)\n"
"{\n"
"    const uint p  = get_global_id(0);\n"
"    const uint c4 = get_global_id(1);\n"
"    if (p >= S || c4 >= N_c4) return;\n"
"    dst_row[p * N_c4 + c4] = src_nc4[c4 * S + p];\n"
"}\n"
"\n"
"/* Fast 2-query/WG coalesced online FlashAttention with folded log2(e) native_exp2 SFU */\n"
"Q4_SG64 __kernel void k_vae_mid_attn_nc4hw4(\n"
"    __global const float4 *qkv_row,\n"
"    __global half4        *out_nc4_f16,\n"
"    const uint S,\n"
"    const uint C4,\n"
"    const float scale)\n"
"{\n"
"    const uint qi0   = get_group_id(0) * 2u;\n"
"    const uint qi1   = (qi0 + 1u < S) ? (qi0 + 1u) : qi0;\n"
"    const int  has_1 = (qi0 + 1u < S);\n"
"    const uint lid   = get_local_id(0);\n"
"    const uint c4_a  = lid;\n"
"    const uint c4_b  = lid + 64u;\n"
"    const int  has_a = (c4_a < C4);\n"
"    const int  has_b = (c4_b < C4);\n"
"    const uint rstr  = 3u * C4;\n"
"    const float scale_l2 = scale * 1.4426950408889634f;\n"
"\n"
"    __local float sm0[64];\n"
"    __local float sm1[64];\n"
"\n"
"    float4 q0a = has_a ? qkv_row[qi0 * rstr + c4_a] : (float4)(0.0f);\n"
"    float4 q0b = has_b ? qkv_row[qi0 * rstr + c4_b] : (float4)(0.0f);\n"
"    float4 q1a = has_a ? qkv_row[qi1 * rstr + c4_a] : (float4)(0.0f);\n"
"    float4 q1b = has_b ? qkv_row[qi1 * rstr + c4_b] : (float4)(0.0f);\n"
"    float4 o0a = (float4)(0.0f), o0b = o0a, o1a = o0a, o1b = o0a;\n"
"    float m0 = -1.0e30f, l0 = 0.0f;\n"
"    float m1 = -1.0e30f, l1 = 0.0f;\n"
"\n"
"    for (uint ki = 0u; ki < S; ki++) {\n"
"        const uint kb = ki * rstr + C4;\n"
"        float4 ka  = has_a ? qkv_row[kb + c4_a] : (float4)(0.0f);\n"
"        float4 kbv = has_b ? qkv_row[kb + c4_b] : (float4)(0.0f);\n"
"        float d0 = dot(q0a, ka) + dot(q0b, kbv);\n"
"        float d1 = dot(q1a, ka) + dot(q1b, kbv);\n"
"#ifdef Q4_USE_SG64_REDUCE\n"
"        float s0 = sub_group_reduce_add(d0);\n"
"        float s1 = sub_group_reduce_add(d1);\n"
"        const uint nsg = get_num_sub_groups();\n"
"        if (nsg > 1u) {\n"
"            if (get_sub_group_local_id() == 0u) {\n"
"                sm0[get_sub_group_id()] = s0;\n"
"                sm1[get_sub_group_id()] = s1;\n"
"            }\n"
"            barrier(CLK_LOCAL_MEM_FENCE);\n"
"            s0 = 0.0f; s1 = 0.0f;\n"
"            for (uint sg = 0u; sg < nsg; sg++) { s0 += sm0[sg]; s1 += sm1[sg]; }\n"
"            barrier(CLK_LOCAL_MEM_FENCE);\n"
"        }\n"
"        float sc0 = s0 * scale_l2;\n"
"        float sc1 = s1 * scale_l2;\n"
"#else\n"
"        sm0[lid] = d0; sm1[lid] = d1;\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"        for (uint st = 32u; st > 0u; st >>= 1u) {\n"
"            if (lid < st) { sm0[lid] += sm0[lid + st]; sm1[lid] += sm1[lid + st]; }\n"
"            barrier(CLK_LOCAL_MEM_FENCE);\n"
"        }\n"
"        float sc0 = sm0[0] * scale_l2;\n"
"        float sc1 = sm1[0] * scale_l2;\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"#endif\n"
"        float m0n = (ki == 0u) ? sc0 : fmax(m0, sc0);\n"
"        float a0  = (ki == 0u) ? 0.0f : native_exp2(m0 - m0n);\n"
"        float p0  = native_exp2(sc0 - m0n);\n"
"        l0 = mad(l0, a0, p0); m0 = m0n;\n"
"\n"
"        float m1n = (ki == 0u) ? sc1 : fmax(m1, sc1);\n"
"        float a1  = (ki == 0u) ? 0.0f : native_exp2(m1 - m1n);\n"
"        float p1  = native_exp2(sc1 - m1n);\n"
"        l1 = mad(l1, a1, p1); m1 = m1n;\n"
"\n"
"        const uint vb = ki * rstr + 2u * C4;\n"
"        float4 va  = has_a ? qkv_row[vb + c4_a] : (float4)(0.0f);\n"
"        float4 vbv = has_b ? qkv_row[vb + c4_b] : (float4)(0.0f);\n"
"        o0a = mad(o0a, (float4)(a0), va  * (float4)(p0));\n"
"        o0b = mad(o0b, (float4)(a0), vbv * (float4)(p0));\n"
"        o1a = mad(o1a, (float4)(a1), va  * (float4)(p1));\n"
"        o1b = mad(o1b, (float4)(a1), vbv * (float4)(p1));\n"
"    }\n"
"    const float il0 = (l0 > 1.0e-30f) ? native_recip(l0) : 0.0f;\n"
"    const float il1 = (l1 > 1.0e-30f) ? native_recip(l1) : 0.0f;\n"
"    if (has_a) out_nc4_f16[c4_a * S + qi0] = f4_to_h4(o0a * (float4)(il0));\n"
"    if (has_b) out_nc4_f16[c4_b * S + qi0] = f4_to_h4(o0b * (float4)(il0));\n"
"    if (has_1) {\n"
"        if (has_a) out_nc4_f16[c4_a * S + qi1] = f4_to_h4(o1a * (float4)(il1));\n"
"        if (has_b) out_nc4_f16[c4_b * S + qi1] = f4_to_h4(o1b * (float4)(il1));\n"
"    }\n"
"}\n"
"\n"
"/* Final NC4HW4 float4 [1, H, W] -> NCHW FP32 [out_ch (3 or 4), H, W] (NaN-preserving!) */\n"
"Q4_SG64 __kernel void k_vae_nc4hw4_to_nchw_out(\n"
"    __global const float4 *x4,\n"
"    __global float        *y_nchw,\n"
"    const uint sp,\n"
"    const uint out_ch,\n"
"    const int  do_clamp)\n"
"{\n"
"    const uint p = get_global_id(0);\n"
"    if (p >= sp) return;\n"
"    float4 v = x4[p];\n"
"    if (do_clamp) {\n"
"        if (!isnan(v.s0)) v.s0 = fmin(fmax(v.s0, -1.0f), 1.0f);\n"
"        if (!isnan(v.s1)) v.s1 = fmin(fmax(v.s1, -1.0f), 1.0f);\n"
"        if (!isnan(v.s2)) v.s2 = fmin(fmax(v.s2, -1.0f), 1.0f);\n"
"        if (!isnan(v.s3)) v.s3 = fmin(fmax(v.s3, -1.0f), 1.0f);\n"
"    }\n"
"    y_nchw[0u * sp + p] = v.s0;\n"
"    y_nchw[1u * sp + p] = v.s1;\n"
"    y_nchw[2u * sp + p] = v.s2;\n"
"    if (out_ch >= 4u) y_nchw[3u * sp + p] = v.s3;\n"
"}\n";

typedef struct ocl_vae_ctx {
    ocl_api_t         cl;
    ocl_context       ctx;
    ocl_command_queue q;
    ocl_command_queue q_rec;
    ocl_program       prog;
    ocl_kernel        k_in_pack;
    ocl_kernel        k_in_pack_img2d;
    ocl_kernel        k_f32_to_f16;
    ocl_kernel        k_f32_to_img2d;
    ocl_kernel        k_wan_rms;
    ocl_kernel        k_wan_rms_img2d;
    ocl_kernel        k_gn32_part;
    ocl_kernel        k_gn32_merge;
    ocl_kernel        k_gn32_apply;
    ocl_kernel        k_gn32_apply_img2d;
    ocl_kernel        k_conv1x1;
    ocl_kernel        k_conv3x3;
    ocl_kernel        k_conv3x3_w32_co1;
    ocl_kernel        k_conv3x3_img2d_2x4;
    ocl_kernel        k_conv3x3_img2d_1x4;
    ocl_kernel        k_conv3x3_bufx_wimg_2x4;
    ocl_kernel        k_up2x;
    ocl_kernel        k_up2x_conv3x3_img2d;
    ocl_kernel        k_up2x_conv3x3_buf;
    ocl_kernel        k_qkv_row;
    ocl_kernel        k_mid_attn;
    ocl_kernel        k_out_nchw;
    uint32_t          max_cu;
    uint32_t          max_wg;
    uint32_t          wave_sz;
    uint32_t          max_img2d_w;
    uint32_t          max_img2d_h;
    uint32_t          rec_max_size;
    uint64_t          max_mem_alloc_bytes;
    uint64_t          global_mem_bytes;
    bool              has_img2d;
    bool              has_fused_up2x;
    bool              has_recordable;
    bool              has_qperf_fn;
    bool              cache_hit;
    bool              prof_on;
} ocl_vae_ctx_t;

bool q4_img_ocl_alloc_within_limits(uint64_t single_buf_bytes,
                                    uint64_t total_buf_bytes,
                                    uint64_t max_mem_alloc_bytes,
                                    uint64_t global_mem_bytes) {
    if (single_buf_bytes == 0ULL || total_buf_bytes == 0ULL) return false;
    if (max_mem_alloc_bytes > 0ULL && single_buf_bytes > max_mem_alloc_bytes) {
        return false;
    }
    if (global_mem_bytes > 0ULL) {
        const uint64_t usable_global = global_mem_bytes - (global_mem_bytes / 8ULL);
        if (total_buf_bytes > usable_global) return false;
    }
    return true;
}

static void ocl_set_perf_hint(ocl_vae_ctx_t *o, ocl_uint hint) {
    if (o && o->has_qperf_fn && o->cl.SetPerfHintQCOM && o->ctx) {
        (void)o->cl.SetPerfHintQCOM(o->ctx, hint);
    }
}

static ocl_mem ocl_create_buf_opt(ocl_vae_ctx_t *o, ocl_bitfield flags,
                                  size_t bytes, void *host_ptr, ocl_int *out_err) {
    ocl_int err = OCL_SUCCESS;
    ocl_mem m = o->cl.CreateBuffer(o->ctx, flags, bytes, host_ptr, &err);
    if ((!m || err != OCL_SUCCESS) &&
        (flags & (OCL_MEM_HOST_NO_ACCESS | OCL_MEM_HOST_WRITE_ONLY | OCL_MEM_HOST_READ_ONLY)) != 0ULL) {
        const ocl_bitfield base_flags = flags & ~(OCL_MEM_HOST_NO_ACCESS |
                                                  OCL_MEM_HOST_WRITE_ONLY |
                                                  OCL_MEM_HOST_READ_ONLY);
        m = o->cl.CreateBuffer(o->ctx, base_flags, bytes, host_ptr, &err);
    }
    if (out_err) *out_err = err;
    return m;
}

static ocl_mem ocl_create_img2d_opt(ocl_vae_ctx_t *o, ocl_bitfield flags,
                                    size_t w, size_t h, void *host_ptr, ocl_int *out_err) {
    if (!o->cl.CreateImage || w == 0u || h == 0u) {
        if (out_err) *out_err = -1;
        return NULL;
    }
    ocl_image_format_t fmt = { OCL_RGBA, OCL_HALF_FLOAT };
    ocl_image_desc_t   desc;
    memset(&desc, 0, sizeof(desc));
    desc.image_type   = OCL_MEM_OBJECT_IMAGE2D;
    desc.image_width  = w;
    desc.image_height = h;
    ocl_int err = OCL_SUCCESS;
    ocl_mem m = o->cl.CreateImage(o->ctx, flags, &fmt, &desc, host_ptr, &err);
    if ((!m || err != OCL_SUCCESS) && (flags & OCL_MEM_HOST_NO_ACCESS) != 0ULL) {
        m = o->cl.CreateImage(o->ctx, flags & ~OCL_MEM_HOST_NO_ACCESS, &fmt, &desc, host_ptr, &err);
    }
    if (out_err) *out_err = err;
    return m;
}

static void ocl_ctx_destroy(ocl_vae_ctx_t *o) {
    if (!o) return;
    if (o->cl.dl) {
        if (o->k_in_pack)               o->cl.ReleaseKernel(o->k_in_pack);
        if (o->k_in_pack_img2d)         o->cl.ReleaseKernel(o->k_in_pack_img2d);
        if (o->k_f32_to_f16)            o->cl.ReleaseKernel(o->k_f32_to_f16);
        if (o->k_f32_to_img2d)          o->cl.ReleaseKernel(o->k_f32_to_img2d);
        if (o->k_wan_rms)               o->cl.ReleaseKernel(o->k_wan_rms);
        if (o->k_wan_rms_img2d)         o->cl.ReleaseKernel(o->k_wan_rms_img2d);
        if (o->k_gn32_part)             o->cl.ReleaseKernel(o->k_gn32_part);
        if (o->k_gn32_merge)            o->cl.ReleaseKernel(o->k_gn32_merge);
        if (o->k_gn32_apply)            o->cl.ReleaseKernel(o->k_gn32_apply);
        if (o->k_gn32_apply_img2d)      o->cl.ReleaseKernel(o->k_gn32_apply_img2d);
        if (o->k_conv1x1)               o->cl.ReleaseKernel(o->k_conv1x1);
        if (o->k_conv3x3)               o->cl.ReleaseKernel(o->k_conv3x3);
        if (o->k_conv3x3_w32_co1)       o->cl.ReleaseKernel(o->k_conv3x3_w32_co1);
        if (o->k_conv3x3_img2d_2x4)     o->cl.ReleaseKernel(o->k_conv3x3_img2d_2x4);
        if (o->k_conv3x3_img2d_1x4)     o->cl.ReleaseKernel(o->k_conv3x3_img2d_1x4);
        if (o->k_conv3x3_bufx_wimg_2x4) o->cl.ReleaseKernel(o->k_conv3x3_bufx_wimg_2x4);
        if (o->k_up2x)                  o->cl.ReleaseKernel(o->k_up2x);
        if (o->k_up2x_conv3x3_img2d)    o->cl.ReleaseKernel(o->k_up2x_conv3x3_img2d);
        if (o->k_up2x_conv3x3_buf)      o->cl.ReleaseKernel(o->k_up2x_conv3x3_buf);
        if (o->k_qkv_row)               o->cl.ReleaseKernel(o->k_qkv_row);
        if (o->k_mid_attn)              o->cl.ReleaseKernel(o->k_mid_attn);
        if (o->k_out_nchw)              o->cl.ReleaseKernel(o->k_out_nchw);
        if (o->prog)                    o->cl.ReleaseProgram(o->prog);
        if (o->q_rec)                   o->cl.ReleaseCommandQueue(o->q_rec);
        if (o->q)                       o->cl.ReleaseCommandQueue(o->q);
        if (o->ctx)                     o->cl.ReleaseContext(o->ctx);
        dlclose(o->cl.dl);
    }
    memset(o, 0, sizeof(*o));
}

typedef struct ocl_bin_hdr {
    uint32_t magic;
    uint32_t version;
    uint32_t bin_bytes;
    uint32_t reserved;
    uint8_t  meta_sha256[32];
    uint8_t  bin_sha256[32];
} ocl_bin_hdr_t;

static _Atomic uint32_t g_ocl_tmp_seq = 0u;

static bool ocl_path_has_prefix3(const char *path,
                                 const char *a, const char *b, const char *c) {
    if (!path || path[0] != '/') return false;
    const size_t la = strlen(a), lb = strlen(b), lc = strlen(c);
    const size_t need = 1u + la + 1u + lb + 1u + lc;
    const size_t plen = strlen(path);
    if (plen < need) return false;
    const char *p = path + 1;
    if (memcmp(p, a, la) != 0 || p[la] != '/') return false;
    p += la + 1u;
    if (memcmp(p, b, lb) != 0 || p[lb] != '/') return false;
    p += lb + 1u;
    return (memcmp(p, c, lc) == 0 && (plen == need || p[lc] == '/'));
}

static bool ocl_path_is_forbidden_tmp(const char *path) {
    if (!path || !path[0]) return true;
    static const char *const k_bad[] = { "/tmp", "/var/tmp" };
    for (size_t i = 0u; i < sizeof(k_bad) / sizeof(k_bad[0]); i++) {
        const size_t n = strlen(k_bad[i]);
        if (strncmp(path, k_bad[i], n) == 0 && (path[n] == '\0' || path[n] == '/')) {
            return true;
        }
    }
    if (ocl_path_has_prefix3(path, "data", "local", "tmp")) return true;
    if (strstr(path, "/../") != NULL || strcmp(path, "..") == 0) return true;
    const size_t plen = strlen(path);
    if (plen >= 3u && strcmp(path + plen - 3u, "/..") == 0) return true;
    if (plen >= 3u && strncmp(path, "../", 3u) == 0) return true;
    return false;
}

static bool ocl_dir_is_private(const char *dir, bool create_if_missing) {
    if (ocl_path_is_forbidden_tmp(dir)) return false;
    if (create_if_missing) {
        if (mkdir(dir, 0700) != 0 && errno != EEXIST) {
            return false;
        }
    }
    struct stat st;
    if (lstat(dir, &st) != 0) return false;
    if (!S_ISDIR(st.st_mode)) return false;
    if (st.st_uid != getuid()) return false;
    if ((st.st_mode & 0022) != 0) return false;
    if (access(dir, R_OK | W_OK | X_OK) != 0) return false;
    return true;
}

bool q4_img_ocl_resolve_cache_dir_for_file(const char *pack_path,
                                           char *out_dir,
                                           size_t out_cap,
                                           bool create_if_missing) {
    if (!out_dir || out_cap < 8u) return false;
    out_dir[0] = '\0';

    const char *env_dir = getenv("HARMONY_OCL_CACHE_DIR");
    if (env_dir && env_dir[0]) {
        if (!ocl_dir_is_private(env_dir, create_if_missing)) return false;
        int n = snprintf(out_dir, out_cap, "%s", env_dir);
        return (n > 0 && (size_t)n < out_cap);
    }

    const char *td = getenv("TMPDIR");
    if (td && td[0] && ocl_dir_is_private(td, false)) {
        int n = snprintf(out_dir, out_cap, "%s", td);
        return (n > 0 && (size_t)n < out_cap);
    }

    if (pack_path && pack_path[0]) {
        const char *slash = strrchr(pack_path, '/');
        if (slash && slash > pack_path) {
            const size_t plen = (size_t)(slash - pack_path);
            if (plen < 448u) {
                char parent[448];
                memcpy(parent, pack_path, plen);
                parent[plen] = '\0';
                if (ocl_dir_is_private(parent, false)) {
                    char cand[512];
                    int n = snprintf(cand, sizeof(cand), "%s/.q4img_ocl_cache", parent);
                    if (n > 0 && (size_t)n < sizeof(cand) &&
                        ocl_dir_is_private(cand, create_if_missing)) {
                        int m = snprintf(out_dir, out_cap, "%s", cand);
                        return (m > 0 && (size_t)m < out_cap);
                    }
                }
            }
        }
    }
    return false;
}

bool q4_img_ocl_resolve_cache_dir(char *out_dir, size_t out_cap) {
    return q4_img_ocl_resolve_cache_dir_for_file(NULL, out_dir, out_cap, false);
}

static void ocl_compute_meta_sha256(const char *const *srcs, const size_t *lens, uint32_t n_srcs,
                                    const char *dev_name, const char *build_opts,
                                    uint8_t out_sha[32]) {
    static const uint8_t sep = 0u;
    q4_img_sha256_ctx_t ctx;
    q4_img_sha256_init(&ctx);
    for (uint32_t i = 0u; i < n_srcs; i++) {
        q4_img_sha256_update(&ctx, srcs[i], lens[i]);
    }
    q4_img_sha256_update(&ctx, &sep, 1u);
    q4_img_sha256_update(&ctx, dev_name, strlen(dev_name));
    q4_img_sha256_update(&ctx, &sep, 1u);
    q4_img_sha256_update(&ctx, build_opts, strlen(build_opts));
    q4_img_sha256_final(&ctx, out_sha);
}

static bool ocl_build_cache_path(const char *pack_path, const uint8_t meta_sha[32],
                                 bool create_dir, char *out, size_t cap) {
    if (!out || cap < 64u) return false;
    out[0] = '\0';
    char dir[400];
    if (!q4_img_ocl_resolve_cache_dir_for_file(pack_path, dir, sizeof(dir), create_dir)) return false;
    static const char k_hex[] = "0123456789abcdef";
    char hex[33];
    for (size_t i = 0u; i < 16u; i++) {
        hex[i * 2u + 0u] = k_hex[(meta_sha[i] >> 4) & 0x0Fu];
        hex[i * 2u + 1u] = k_hex[meta_sha[i] & 0x0Fu];
    }
    hex[32] = '\0';
    int n = snprintf(out, cap, "%s/q4_vae_ocl_v%u_%s.bin",
                     dir, Q4_VAE_OCL_BIN_VERSION, hex);
    return (n > 0 && (size_t)n < cap);
}

static ocl_program ocl_try_load_cached_prog(const ocl_api_t *cl, ocl_context ctx,
                                            ocl_device_id dev, const char *path,
                                            const uint8_t meta_sha[32],
                                            const char *build_opts) {
    if (!cl->CreateProgramWithBinary || !path || !path[0]) return NULL;
    int fd = open(path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) return NULL;
    struct stat st;
    if (fstat(fd, &st) != 0 ||
        !S_ISREG(st.st_mode) ||
        st.st_uid != getuid() ||
        (st.st_mode & 0022) != 0 ||
        st.st_size < (off_t)sizeof(ocl_bin_hdr_t)) {
        close(fd);
        return NULL;
    }
    FILE *fp = fdopen(fd, "rb");
    if (!fp) { close(fd); return NULL; }
    ocl_bin_hdr_t hdr;
    if (fread(&hdr, 1u, sizeof(hdr), fp) != sizeof(hdr) ||
        hdr.magic != Q4_VAE_OCL_BIN_MAGIC ||
        hdr.version != Q4_VAE_OCL_BIN_VERSION ||
        hdr.bin_bytes == 0u || hdr.bin_bytes > 16u * 1024u * 1024u ||
        (uint64_t)st.st_size != (uint64_t)sizeof(hdr) + (uint64_t)hdr.bin_bytes) {
        fclose(fp);
        return NULL;
    }
    uint8_t meta_diff = 0u;
    for (size_t i = 0u; i < 32u; i++) {
        meta_diff |= (uint8_t)(hdr.meta_sha256[i] ^ meta_sha[i]);
    }
    if (meta_diff != 0u) {
        fclose(fp);
        return NULL;
    }
    unsigned char *bin = (unsigned char *)malloc(hdr.bin_bytes);
    if (!bin) { fclose(fp); return NULL; }
    bool rd_ok = (fread(bin, 1u, hdr.bin_bytes, fp) == hdr.bin_bytes);
    fclose(fp);
    if (!rd_ok) { free(bin); return NULL; }

    uint8_t got_bin_sha[32];
    q4_img_sha256_buf(bin, hdr.bin_bytes, got_bin_sha);
    uint8_t bin_diff = 0u;
    for (size_t i = 0u; i < 32u; i++) {
        bin_diff |= (uint8_t)(got_bin_sha[i] ^ hdr.bin_sha256[i]);
    }
    if (bin_diff != 0u) {
        free(bin);
        return NULL;
    }

    size_t bsz = hdr.bin_bytes;
    const unsigned char *bptr = bin;
    ocl_int bstat = 0, err = 0;
    ocl_program prog = cl->CreateProgramWithBinary(ctx, 1u, &dev, &bsz, &bptr, &bstat, &err);
    free(bin);
    if (!prog || err != OCL_SUCCESS || bstat != OCL_SUCCESS) {
        if (prog) cl->ReleaseProgram(prog);
        return NULL;
    }
    if (cl->BuildProgram(prog, 1u, &dev, NULL, NULL, NULL) != OCL_SUCCESS &&
        cl->BuildProgram(prog, 1u, &dev, build_opts, NULL, NULL) != OCL_SUCCESS) {
        cl->ReleaseProgram(prog);
        return NULL;
    }
    return prog;
}

static void ocl_try_save_cached_prog(const ocl_api_t *cl, ocl_program prog,
                                     const char *path, const uint8_t meta_sha[32]) {
    if (!cl->GetProgramInfo || !path || !path[0]) return;
    size_t bsz = 0u;
    if (cl->GetProgramInfo(prog, OCL_PROGRAM_BINARY_SIZES, sizeof(bsz), &bsz, NULL) != OCL_SUCCESS ||
        bsz == 0u || bsz > 16u * 1024u * 1024u) {
        return;
    }
    unsigned char *bin = (unsigned char *)malloc(bsz);
    if (!bin) return;
    unsigned char *bptr = bin;
    if (cl->GetProgramInfo(prog, OCL_PROGRAM_BINARIES, sizeof(bptr), &bptr, NULL) == OCL_SUCCESS) {
        const uint32_t seq = atomic_fetch_add_explicit(&g_ocl_tmp_seq, 1u, memory_order_relaxed);
        char tmp_path[640];
        int tn = snprintf(tmp_path, sizeof(tmp_path), "%s.tmp.%ld.%u", path, (long)getpid(), seq);
        if (tn > 0 && (size_t)tn < sizeof(tmp_path)) {
            int fd = open(tmp_path, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
            if (fd >= 0) {
                (void)fchmod(fd, 0600);
                FILE *fp = fdopen(fd, "wb");
                if (fp) {
                    ocl_bin_hdr_t hdr;
                    memset(&hdr, 0, sizeof(hdr));
                    hdr.magic     = Q4_VAE_OCL_BIN_MAGIC;
                    hdr.version   = Q4_VAE_OCL_BIN_VERSION;
                    hdr.bin_bytes = (uint32_t)bsz;
                    memcpy(hdr.meta_sha256, meta_sha, 32u);
                    q4_img_sha256_buf(bin, bsz, hdr.bin_sha256);
                    bool ok = (fwrite(&hdr, 1u, sizeof(hdr), fp) == sizeof(hdr) &&
                               fwrite(bin, 1u, bsz, fp) == bsz &&
                               fflush(fp) == 0);
                    if (fclose(fp) != 0) ok = false;
                    if (ok) (void)rename(tmp_path, path);
                    else    (void)unlink(tmp_path);
                } else {
                    close(fd);
                    (void)unlink(tmp_path);
                }
            }
        }
    }
    free(bin);
}

static bool ocl_ctx_init(ocl_vae_ctx_t *o, const char *pack_path) {
    memset(o, 0, sizeof(*o));
    const char *pf      = getenv("Q4_OCL_PROF");
    const char *no_img  = getenv("Q4_OCL_NO_IMG2D");
    const char *no_up2x = getenv("Q4_OCL_NO_FUSED_UP2X");
    const char *no_rec  = getenv("Q4_OCL_NO_RECORDABLE");
    o->prof_on          = (pf && pf[0] == '1');
    const bool env_no_img  = (no_img  && no_img[0]  == '1');
    const bool env_no_up2x = (no_up2x && no_up2x[0] == '1');
    const bool env_no_rec  = (no_rec  && no_rec[0]  == '1');

    if (!ocl_load_api(&o->cl)) return false;

    ocl_platform_id plats[4];
    ocl_uint n_plat = 0u;
    if (o->cl.GetPlatformIDs(4u, plats, &n_plat) != OCL_SUCCESS || n_plat == 0u) {
        ocl_ctx_destroy(o);
        return false;
    }

    ocl_platform_id chosen_plat = NULL;
    ocl_device_id   dev = NULL;
    for (ocl_uint p = 0u; p < n_plat && !dev; p++) {
        ocl_uint nd = 0u;
        if (o->cl.GetDeviceIDs(plats[p], OCL_DEVICE_TYPE_GPU, 1u, &dev, &nd) == OCL_SUCCESS && nd > 0u) {
            chosen_plat = plats[p];
        }
    }
    if (!dev) { ocl_ctx_destroy(o); return false; }
    ocl_resolve_qcom_ext_fns(&o->cl, chosen_plat);

    char ext_buf[4096], dev_name[256], cl_c_ver[128];
    memset(ext_buf, 0, sizeof(ext_buf));
    memset(dev_name, 0, sizeof(dev_name));
    memset(cl_c_ver, 0, sizeof(cl_c_ver));
    (void)o->cl.GetDeviceInfo(dev, OCL_DEVICE_EXTENSIONS, sizeof(ext_buf) - 1u, ext_buf, NULL);
    (void)o->cl.GetDeviceInfo(dev, OCL_DEVICE_NAME, sizeof(dev_name) - 1u, dev_name, NULL);
    (void)o->cl.GetDeviceInfo(dev, OCL_DEVICE_OPENCL_C_VERSION, sizeof(cl_c_ver) - 1u, cl_c_ver, NULL);
    if (!strstr(ext_buf, "cl_khr_fp16")) {
        ocl_ctx_destroy(o);
        return false;
    }
    const bool has_qcom_sg = (strstr(ext_buf, "cl_qcom_reqd_sub_group_size") != NULL);
    const bool has_cl2     = (strstr(cl_c_ver, "OpenCL C 2.") != NULL ||
                              strstr(cl_c_ver, "OpenCL C 3.") != NULL);
    const bool has_subgrp  = (has_cl2 && strstr(ext_buf, "cl_khr_subgroups") != NULL);
    const bool has_qperf   = (strstr(ext_buf, "cl_qcom_perf_hint") != NULL);
    const bool has_qrec    = (strstr(ext_buf, "cl_qcom_recordable_queues") != NULL);

    ocl_uint  max_cu    = 0u;
    size_t    max_wg    = 0u;
    ocl_ulong max_alloc = 0ULL;
    ocl_ulong glob_mem  = 0ULL;
    ocl_bool  img_sup   = 0u;
    size_t    img_mw    = 0u;
    size_t    img_mh    = 0u;
    ocl_uint  rec_max   = 0u;
    (void)o->cl.GetDeviceInfo(dev, OCL_DEVICE_MAX_COMPUTE_UNITS, sizeof(max_cu), &max_cu, NULL);
    (void)o->cl.GetDeviceInfo(dev, OCL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof(max_wg), &max_wg, NULL);
    (void)o->cl.GetDeviceInfo(dev, OCL_DEVICE_MAX_MEM_ALLOC_SIZE, sizeof(max_alloc), &max_alloc, NULL);
    (void)o->cl.GetDeviceInfo(dev, OCL_DEVICE_GLOBAL_MEM_SIZE, sizeof(glob_mem), &glob_mem, NULL);
    (void)o->cl.GetDeviceInfo(dev, OCL_DEVICE_IMAGE_SUPPORT, sizeof(img_sup), &img_sup, NULL);
    (void)o->cl.GetDeviceInfo(dev, OCL_DEVICE_IMAGE2D_MAX_WIDTH, sizeof(img_mw), &img_mw, NULL);
    (void)o->cl.GetDeviceInfo(dev, OCL_DEVICE_IMAGE2D_MAX_HEIGHT, sizeof(img_mh), &img_mh, NULL);
    if (has_qrec) {
        (void)o->cl.GetDeviceInfo(dev, OCL_DEVICE_RECORDABLE_MAX_QCOM, sizeof(rec_max), &rec_max, NULL);
    }

    o->max_cu              = (max_cu > 0u) ? max_cu : 12u;
    o->max_wg              = (max_wg >= 64u && max_wg <= 4096u) ? (uint32_t)max_wg : 256u;
    o->wave_sz             = has_qcom_sg ? 64u : 32u;
    o->max_mem_alloc_bytes = (uint64_t)max_alloc;
    o->global_mem_bytes    = (uint64_t)glob_mem;
    o->max_img2d_w         = (img_mw > 0u && img_mw <= 65536u) ? (uint32_t)img_mw : 16384u;
    o->max_img2d_h         = (img_mh > 0u && img_mh <= 65536u) ? (uint32_t)img_mh : 16384u;
    o->has_img2d           = (!env_no_img && img_sup != 0u && o->cl.CreateImage != NULL &&
                              o->max_img2d_w >= 4608u && o->max_img2d_h >= 1024u);
    o->has_fused_up2x      = !env_no_up2x;
    o->has_qperf_fn        = (has_qperf && o->cl.SetPerfHintQCOM != NULL);
    o->rec_max_size        = (rec_max > 0u) ? rec_max : 64u;

    intptr_t props[8];
    int pi = 0;
    props[pi++] = OCL_CONTEXT_PLATFORM;
    props[pi++] = (intptr_t)chosen_plat;
    if (has_qperf) {
        props[pi++] = OCL_CONTEXT_PERF_HINT_QCOM;
        props[pi++] = (intptr_t)OCL_PERF_HINT_HIGH_QCOM;
        props[pi++] = OCL_CONTEXT_PRIORITY_HINT_QCOM;
        props[pi++] = (intptr_t)OCL_PRIORITY_HINT_HIGH_QCOM;
    }
    props[pi++] = 0;

    ocl_int err = OCL_SUCCESS;
    o->ctx = o->cl.CreateContext(props, 1u, &dev, NULL, NULL, &err);
    if (!o->ctx || err != OCL_SUCCESS) {
        o->ctx = o->cl.CreateContext(NULL, 1u, &dev, NULL, NULL, &err);
    }
    if (!o->ctx || err != OCL_SUCCESS) { ocl_ctx_destroy(o); return false; }

    o->q = o->cl.CreateCommandQueue(o->ctx, dev, 0ULL, &err);
    if (!o->q || err != OCL_SUCCESS) { ocl_ctx_destroy(o); return false; }

    if (!env_no_rec && has_qrec &&
        o->cl.NewRecordingQCOM && o->cl.EndRecordingQCOM &&
        o->cl.ReleaseRecordingQCOM && o->cl.EnqueueRecordingQCOM &&
        o->cl.EnqueueWriteBuffer) {
        ocl_int rerr = OCL_SUCCESS;
        o->q_rec = o->cl.CreateCommandQueue(o->ctx, dev, OCL_QUEUE_RECORDABLE_QCOM, &rerr);
        if (o->q_rec && rerr == OCL_SUCCESS) {
            o->has_recordable = true;
        } else {
            if (o->q_rec) o->cl.ReleaseCommandQueue(o->q_rec);
            o->q_rec = NULL;
        }
    }

    const char *srcs[3] = { k_vae_ocl_src_part1, k_vae_ocl_src_part2, k_vae_ocl_src_part3 };
    const size_t lens[3] = { strlen(srcs[0]), strlen(srcs[1]), strlen(srcs[2]) };

    char build_opts[256];
    const bool try_sg_reduce = (has_qcom_sg && has_subgrp);
    snprintf(build_opts, sizeof(build_opts),
             "%s-cl-mad-enable -cl-unsafe-math-optimizations -cl-no-signed-zeros%s%s%s",
             try_sg_reduce ? "-cl-std=CL2.0 " : "",
             has_qcom_sg ? " -DQ4_USE_QCOM_SG64" : "",
             try_sg_reduce ? " -DQ4_USE_SG64_REDUCE" : "",
             o->has_img2d ? " -DQ4_USE_IMG2D" : "");

    uint8_t meta_sha[32];
    ocl_compute_meta_sha256(srcs, lens, 3u, dev_name, build_opts, meta_sha);
    char cache_path[512];
    bool has_cache_path = ocl_build_cache_path(pack_path, meta_sha, true, cache_path, sizeof(cache_path));

    o->prog = has_cache_path
            ? ocl_try_load_cached_prog(&o->cl, o->ctx, dev, cache_path, meta_sha, build_opts)
            : NULL;
    if (o->prog) {
        o->cache_hit = true;
    } else {
        o->prog = o->cl.CreateProgramWithSource(o->ctx, 3u, srcs, lens, &err);
        if (!o->prog || err != OCL_SUCCESS) { ocl_ctx_destroy(o); return false; }
        err = o->cl.BuildProgram(o->prog, 1u, &dev, build_opts, NULL, NULL);
        if (err != OCL_SUCCESS && try_sg_reduce) {
            o->cl.ReleaseProgram(o->prog);
            o->prog = NULL;
            snprintf(build_opts, sizeof(build_opts),
                     "-cl-mad-enable -cl-unsafe-math-optimizations -cl-no-signed-zeros%s%s",
                     has_qcom_sg ? " -DQ4_USE_QCOM_SG64" : "",
                     o->has_img2d ? " -DQ4_USE_IMG2D" : "");
            ocl_compute_meta_sha256(srcs, lens, 3u, dev_name, build_opts, meta_sha);
            has_cache_path = ocl_build_cache_path(pack_path, meta_sha, true, cache_path, sizeof(cache_path));
            o->prog = has_cache_path
                    ? ocl_try_load_cached_prog(&o->cl, o->ctx, dev, cache_path, meta_sha, build_opts)
                    : NULL;
            if (o->prog) {
                o->cache_hit = true;
                err = OCL_SUCCESS;
            } else {
                o->prog = o->cl.CreateProgramWithSource(o->ctx, 3u, srcs, lens, &err);
                if (!o->prog || err != OCL_SUCCESS) { ocl_ctx_destroy(o); return false; }
                err = o->cl.BuildProgram(o->prog, 1u, &dev, build_opts, NULL, NULL);
            }
        }
        if (err != OCL_SUCCESS && o->has_img2d) {
            /* Graceful fallback: retry without image2d_t if driver rejects read_imageh/write_imageh */
            o->cl.ReleaseProgram(o->prog);
            o->prog = NULL;
            o->has_img2d = false;
            snprintf(build_opts, sizeof(build_opts),
                     "-cl-mad-enable -cl-unsafe-math-optimizations -cl-no-signed-zeros%s",
                     has_qcom_sg ? " -DQ4_USE_QCOM_SG64" : "");
            ocl_compute_meta_sha256(srcs, lens, 3u, dev_name, build_opts, meta_sha);
            has_cache_path = ocl_build_cache_path(pack_path, meta_sha, true, cache_path, sizeof(cache_path));
            o->prog = o->cl.CreateProgramWithSource(o->ctx, 3u, srcs, lens, &err);
            if (!o->prog || err != OCL_SUCCESS) { ocl_ctx_destroy(o); return false; }
            err = o->cl.BuildProgram(o->prog, 1u, &dev, build_opts, NULL, NULL);
        }
        if (err != OCL_SUCCESS) {
            char blog[2048];
            memset(blog, 0, sizeof(blog));
            (void)o->cl.GetProgramBuildInfo(o->prog, dev, OCL_PROGRAM_BUILD_LOG, sizeof(blog) - 1u, blog, NULL);
            fprintf(stderr, "[q4-img] OpenCL v10 VAE build failed (err=%d): %.512s\n", err, blog);
            ocl_ctx_destroy(o);
            return false;
        }
        if (has_cache_path && !o->cache_hit) {
            ocl_try_save_cached_prog(&o->cl, o->prog, cache_path, meta_sha);
        }
    }

#define MK_K(field, name) do {                                   \
    o->field = o->cl.CreateKernel(o->prog, name, &err);          \
    if (!o->field || err != OCL_SUCCESS) { ocl_ctx_destroy(o); return false; } \
} while (0)
    MK_K(k_in_pack,            "k_vae_nchw_to_nc4hw4_f16");
    MK_K(k_f32_to_f16,         "k_vae_f32_to_f16");
    MK_K(k_wan_rms,            "k_wan_rmsnorm_silu_nc4hw4");
    MK_K(k_gn32_part,          "k_flux2_gn32_part_nc4hw4");
    MK_K(k_gn32_merge,         "k_flux2_gn32_merge_nc4hw4");
    MK_K(k_gn32_apply,         "k_flux2_gn32_apply_nc4hw4");
    MK_K(k_conv1x1,            "k_vae_conv1x1_nc4hw4");
    MK_K(k_conv3x3,            "k_vae_conv3x3_nc4hw4");
    MK_K(k_conv3x3_w32_co1,    "k_vae_conv3x3_nc4hw4_win6_w32");
    MK_K(k_up2x,               "k_vae_upsample2x_nc4hw4");
    MK_K(k_up2x_conv3x3_buf,   "k_vae_up2x_conv3x3_buf");
    MK_K(k_qkv_row,            "k_vae_qkv_nc4_to_row");
    MK_K(k_mid_attn,           "k_vae_mid_attn_nc4hw4");
    MK_K(k_out_nchw,           "k_vae_nc4hw4_to_nchw_out");
    if (o->has_img2d) {
        MK_K(k_in_pack_img2d,         "k_vae_nchw_to_img2d_f16");
        MK_K(k_f32_to_img2d,          "k_vae_f32_to_img2d");
        MK_K(k_wan_rms_img2d,         "k_wan_rmsnorm_silu_img2d");
        MK_K(k_gn32_apply_img2d,      "k_flux2_gn32_apply_img2d");
        MK_K(k_conv3x3_img2d_2x4,     "k_vae_conv3x3_img2d_2x4");
        MK_K(k_conv3x3_img2d_1x4,     "k_vae_conv3x3_img2d_1x4");
        MK_K(k_conv3x3_bufx_wimg_2x4, "k_vae_conv3x3_bufx_wimg_2x4");
        MK_K(k_up2x_conv3x3_img2d,    "k_vae_up2x_conv3x3_img2d");
    }
#undef MK_K

    /* Step GPU down to NORMAL perf hint while idle between generations */
    ocl_set_perf_hint(o, OCL_PERF_HINT_NORMAL_QCOM);
    return true;
}

/* ---- 8-Thread Parallel Weight Packing (image2d_t for 3x3, BN=32 buf for 1x1 / fallback) ---- */
typedef struct ocl_conv_w {
    ocl_mem  w_f16;     /* Non-NULL for 1x1 or !has_img2d 3x3 */
    ocl_mem  w_img;     /* Non-NULL image2d_t for 3x3 when has_img2d */
    ocl_mem  b_f32;
    uint32_t c_out;
    uint32_t c_out4;
    uint32_t c_in4;
    uint32_t k_h;
} ocl_conv_w_t;

static void ocl_free_conv(ocl_vae_ctx_t *o, ocl_conv_w_t *cw) {
    if (!cw) return;
    if (cw->w_f16) o->cl.ReleaseMemObject(cw->w_f16);
    if (cw->w_img) o->cl.ReleaseMemObject(cw->w_img);
    if (cw->b_f32) o->cl.ReleaseMemObject(cw->b_f32);
    memset(cw, 0, sizeof(*cw));
}

static ocl_mem ocl_upload_vec_bf16_as_f32_pad(ocl_vae_ctx_t *o, const q4_img_file_t *f,
                                              uint32_t idx, uint32_t len, uint32_t pad_len) {
    if (idx >= f->tensor_count) return NULL;
    const q4_img_tensor_desc_t *td = &f->tensors[idx];
    if (td->qtype != (uint16_t)Q4_QT_BF16 || td->dims[0] != len ||
        td->byte_size != (uint64_t)len * sizeof(uint16_t)) {
        return NULL;
    }
    if (pad_len < len) pad_len = len;
    uint16_t *raw = (uint16_t *)malloc((size_t)len * sizeof(uint16_t));
    float    *f32 = (float *)calloc((size_t)pad_len, sizeof(float));
    if (!raw || !f32) { free(raw); free(f32); return NULL; }
    if (q4_img_file_read_exact(f, td->file_offset, raw, (size_t)len * sizeof(uint16_t)) != Q4_IMG_OK) {
        free(raw); free(f32); return NULL;
    }
    for (uint32_t i = 0u; i < len; i++) f32[i] = q4_img_bf16_to_f32(raw[i]);
    free(raw);
    ocl_int err = OCL_SUCCESS;
    ocl_mem m = ocl_create_buf_opt(o, OCL_MEM_READ_ONLY | OCL_MEM_COPY_HOST_PTR | OCL_MEM_HOST_NO_ACCESS,
                                   (size_t)pad_len * sizeof(float), f32, &err);
    free(f32);
    return (err == OCL_SUCCESS) ? m : NULL;
}

typedef struct ocl_pack_w_job {
    const uint16_t *raw;
    uint16_t       *wpk;
    uint32_t        c_out;
    uint32_t        c_in;
    uint32_t        k_t;
    uint32_t        n_taps;
    uint32_t        n_cb;
    uint32_t        n_kb;
} ocl_pack_w_job_t;

static void ocl_pack_w_worker(void *arg, uint32_t tid, uint32_t nt) {
    const ocl_pack_w_job_t *j = (const ocl_pack_w_job_t *)arg;
    const uint32_t cb0 = (j->n_cb * tid) / nt;
    const uint32_t cb1 = (j->n_cb * (tid + 1u)) / nt;
    const size_t kt_taps = (size_t)j->k_t * (size_t)j->n_taps;
    const size_t last_t  = (size_t)(j->k_t - 1u) * (size_t)j->n_taps;

    for (uint32_t cb = cb0; cb < cb1; cb++) {
        for (uint32_t kb = 0u; kb < j->n_kb; kb++) {
            for (uint32_t tap = 0u; tap < j->n_taps; tap++) {
                const size_t blk_base = (((size_t)cb * j->n_kb + kb) * j->n_taps + tap) * 128u * 4u;
                for (uint32_t ki = 0u; ki < 4u; ki++) {
                    const uint32_t ci4 = kb * 4u + ki;
                    for (uint32_t ly = 0u; ly < 8u; ly++) {
                        const uint32_t co4 = cb * 8u + ly;
                        for (uint32_t isub = 0u; isub < 4u; isub++) {
                            const uint32_t ci = ci4 * 4u + isub;
                            uint16_t *dst = j->wpk + blk_base + ((size_t)(ki * 8u + ly) * 4u + isub) * 4u;
                            if (ci >= j->c_in) continue;
                            for (uint32_t osub = 0u; osub < 4u; osub++) {
                                const uint32_t co = co4 * 4u + osub;
                                if (co < j->c_out) {
                                    const size_t sidx = ((size_t)co * j->c_in + ci) * kt_taps + last_t + tap;
                                    dst[osub] = host_f32_to_fp16(q4_img_bf16_to_f32(j->raw[sidx]));
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

typedef struct ocl_pack_wimg_job {
    const uint16_t *raw;
    uint16_t       *wpk;
    uint32_t        c_out;
    uint32_t        c_in;
    uint32_t        c_out4;
    uint32_t        c_in4;
    uint32_t        k_t;
    uint32_t        img_w;
} ocl_pack_wimg_job_t;

/* Pack 3x3 BF16 weights -> image2d_t [width = c_in4 * 36, height = c_out4] RGBA FP16 */
static void ocl_pack_wimg_worker(void *arg, uint32_t tid, uint32_t nt) {
    const ocl_pack_wimg_job_t *j = (const ocl_pack_wimg_job_t *)arg;
    const uint32_t r0 = (j->c_out4 * tid) / nt;
    const uint32_t r1 = (j->c_out4 * (tid + 1u)) / nt;
    const size_t kt_taps = (size_t)j->k_t * 9u;
    const size_t last_t  = (size_t)(j->k_t - 1u) * 9u;

    for (uint32_t co4 = r0; co4 < r1; co4++) {
        for (uint32_t ci4 = 0u; ci4 < j->c_in4; ci4++) {
            for (uint32_t tap = 0u; tap < 9u; tap++) {
                for (uint32_t isub = 0u; isub < 4u; isub++) {
                    const uint32_t ci = ci4 * 4u + isub;
                    if (ci >= j->c_in) continue;
                    const size_t x_tex = ((size_t)ci4 * 9u + tap) * 4u + isub;
                    uint16_t *dst = j->wpk + ((size_t)co4 * j->img_w + x_tex) * 4u;
                    for (uint32_t osub = 0u; osub < 4u; osub++) {
                        const uint32_t co = co4 * 4u + osub;
                        if (co < j->c_out) {
                            const size_t sidx = ((size_t)co * j->c_in + ci) * kt_taps + last_t + tap;
                            dst[osub] = host_f32_to_fp16(q4_img_bf16_to_f32(j->raw[sidx]));
                        }
                    }
                }
            }
        }
    }
}

static bool ocl_upload_conv_ex(ocl_vae_ctx_t *o, const q4_img_file_t *f,
                               uint32_t b_idx, uint32_t w_idx,
                               uint32_t c_out, uint32_t c_in,
                               uint32_t k_t, uint32_t k_h, uint32_t k_w,
                               ocl_conv_w_t *out) {
    memset(out, 0, sizeof(*out));
    if (w_idx >= f->tensor_count || b_idx >= f->tensor_count) return false;
    const q4_img_tensor_desc_t *tw = &f->tensors[w_idx];
    const uint64_t expected_elems = (uint64_t)c_out * c_in * k_t * k_h * k_w;
    bool dims_ok = (tw->qtype == (uint16_t)Q4_QT_BF16 &&
                    tw->dims[0] == c_out && tw->dims[1] == c_in * k_t &&
                    tw->byte_size == expected_elems * sizeof(uint16_t));
    if (dims_ok) {
        if (k_h == 1u && k_w == 1u && k_t == 1u) {
            dims_ok = ((tw->dims[2] == 1u && tw->dims[3] == 1u) ||
                       (tw->dims[2] == 0u && tw->dims[3] == 0u));
        } else {
            dims_ok = (tw->dims[2] == k_h && tw->dims[3] == k_w);
        }
    }
    if (!dims_ok) return false;

    const uint32_t c_out4 = (c_out + 3u) >> 2u;
    const uint32_t c_in4  = (c_in  + 3u) >> 2u;
    const uint32_t n_cb   = (c_out4 + 7u) >> 3u;
    const uint32_t n_kb   = (c_in4  + 3u) >> 2u;
    const uint32_t n_taps = k_h * k_w;

    out->b_f32 = ocl_upload_vec_bf16_as_f32_pad(o, f, b_idx, c_out, n_cb * 32u);
    if (!out->b_f32) return false;

    uint16_t *raw = (uint16_t *)malloc((size_t)expected_elems * sizeof(uint16_t));
    if (!raw) { ocl_free_conv(o, out); return false; }
    if (q4_img_file_read_exact(f, tw->file_offset, raw, (size_t)expected_elems * sizeof(uint16_t)) != Q4_IMG_OK) {
        free(raw); ocl_free_conv(o, out); return false;
    }

    const bool use_w_img = (o->has_img2d && k_h == 3u && k_w == 3u &&
                            (size_t)c_in4 * 36u <= (size_t)o->max_img2d_w &&
                            (size_t)c_out4 <= (size_t)o->max_img2d_h);

    ocl_int err = OCL_SUCCESS;
    if (use_w_img) {
        const uint32_t img_w = c_in4 * 36u;
        const size_t wpk_elems = (size_t)c_out4 * img_w * 4u;
        uint16_t *wpk = (uint16_t *)calloc(wpk_elems, sizeof(uint16_t));
        if (!wpk) { free(raw); ocl_free_conv(o, out); return false; }
        ocl_pack_wimg_job_t pj = { raw, wpk, c_out, c_in, c_out4, c_in4, k_t, img_w };
        q4_img_parallel_run((c_out4 >= 4u) ? 8u : 1u, ocl_pack_wimg_worker, &pj);
        free(raw);
        out->w_img = ocl_create_img2d_opt(o, OCL_MEM_READ_ONLY | OCL_MEM_COPY_HOST_PTR | OCL_MEM_HOST_NO_ACCESS,
                                          img_w, c_out4, wpk, &err);
        free(wpk);
        if (!out->w_img || err != OCL_SUCCESS) { ocl_free_conv(o, out); return false; }
    } else {
        const size_t wpk_elems = (size_t)n_cb * n_kb * n_taps * 128u * 4u;
        uint16_t *wpk = (uint16_t *)calloc(wpk_elems, sizeof(uint16_t));
        if (!wpk) { free(raw); ocl_free_conv(o, out); return false; }
        ocl_pack_w_job_t pj = { raw, wpk, c_out, c_in, k_t, n_taps, n_cb, n_kb };
        q4_img_parallel_run((n_cb >= 4u) ? 8u : 1u, ocl_pack_w_worker, &pj);
        free(raw);
        out->w_f16 = ocl_create_buf_opt(o, OCL_MEM_READ_ONLY | OCL_MEM_COPY_HOST_PTR | OCL_MEM_HOST_NO_ACCESS,
                                        wpk_elems * sizeof(uint16_t), wpk, &err);
        free(wpk);
        if (!out->w_f16 || err != OCL_SUCCESS) { ocl_free_conv(o, out); return false; }
    }

    out->c_out  = c_out;
    out->c_out4 = c_out4;
    out->c_in4  = c_in4;
    out->k_h    = k_h;
    return true;
}

static bool ocl_upload_fused_qkv_1x1(ocl_vae_ctx_t *o, const q4_img_file_t *f,
                                     uint32_t qb, uint32_t qw,
                                     uint32_t kb, uint32_t kw,
                                     uint32_t vb, uint32_t vw,
                                     uint32_t C, ocl_conv_w_t *out) {
    memset(out, 0, sizeof(*out));
    if (C == 0u || (C & 3u) != 0u) return false;
    const uint32_t b_ids[3] = { qb, kb, vb };
    const uint32_t w_ids[3] = { qw, kw, vw };
    for (uint32_t k = 0u; k < 3u; k++) {
        if (b_ids[k] >= f->tensor_count || w_ids[k] >= f->tensor_count) return false;
        const q4_img_tensor_desc_t *tb = &f->tensors[b_ids[k]];
        const q4_img_tensor_desc_t *tw = &f->tensors[w_ids[k]];
        if (tb->qtype != (uint16_t)Q4_QT_BF16 ||
            tb->dims[0] != C ||
            tb->byte_size != (uint64_t)C * sizeof(uint16_t)) {
            return false;
        }
        bool w_dims_ok = (tw->qtype == (uint16_t)Q4_QT_BF16 &&
                          tw->dims[0] == C && tw->dims[1] == C &&
                          tw->byte_size == (uint64_t)C * (uint64_t)C * sizeof(uint16_t) &&
                          ((tw->dims[2] == 1u && tw->dims[3] == 1u) ||
                           (tw->dims[2] == 0u && tw->dims[3] == 0u)));
        if (!w_dims_ok) return false;
    }

    const uint32_t c_out  = 3u * C;
    const uint32_t c_out4 = c_out >> 2u;
    const uint32_t c_in4  = C >> 2u;
    const uint32_t n_cb   = (c_out4 + 7u) >> 3u;
    const uint32_t n_kb   = (c_in4  + 3u) >> 2u;

    float    *b_f32 = (float *)calloc((size_t)n_cb * 32u, sizeof(float));
    uint16_t *b_tmp = (uint16_t *)malloc((size_t)C * sizeof(uint16_t));
    uint16_t *raw   = (uint16_t *)malloc((size_t)c_out * C * sizeof(uint16_t));
    uint16_t *wpk   = (uint16_t *)calloc((size_t)n_cb * n_kb * 128u * 4u, sizeof(uint16_t));
    if (!b_f32 || !b_tmp || !raw || !wpk) {
        free(b_f32); free(b_tmp); free(raw); free(wpk); return false;
    }

    bool ok = true;
    for (uint32_t k = 0u; k < 3u && ok; k++) {
        if (q4_img_file_read_exact(f, f->tensors[b_ids[k]].file_offset, b_tmp, (size_t)C * sizeof(uint16_t)) != Q4_IMG_OK ||
            q4_img_file_read_exact(f, f->tensors[w_ids[k]].file_offset, raw + (size_t)k * C * C,
                                   (size_t)C * C * sizeof(uint16_t)) != Q4_IMG_OK) {
            ok = false; break;
        }
        for (uint32_t i = 0u; i < C; i++) b_f32[k * C + i] = q4_img_bf16_to_f32(b_tmp[i]);
    }
    free(b_tmp);
    if (!ok) { free(b_f32); free(raw); free(wpk); return false; }

    ocl_pack_w_job_t pj = { raw, wpk, c_out, C, 1u, 1u, n_cb, n_kb };
    q4_img_parallel_run(8u, ocl_pack_w_worker, &pj);
    free(raw);

    ocl_int err = OCL_SUCCESS;
    out->b_f32 = ocl_create_buf_opt(o, OCL_MEM_READ_ONLY | OCL_MEM_COPY_HOST_PTR | OCL_MEM_HOST_NO_ACCESS,
                                    (size_t)n_cb * 32u * sizeof(float), b_f32, &err);
    free(b_f32);
    if (!out->b_f32 || err != OCL_SUCCESS) { free(wpk); ocl_free_conv(o, out); return false; }

    out->w_f16 = ocl_create_buf_opt(o, OCL_MEM_READ_ONLY | OCL_MEM_COPY_HOST_PTR | OCL_MEM_HOST_NO_ACCESS,
                                    (size_t)n_cb * n_kb * 128u * 4u * sizeof(uint16_t), wpk, &err);
    free(wpk);
    if (!out->w_f16 || err != OCL_SUCCESS) { ocl_free_conv(o, out); return false; }
    out->c_out  = c_out;
    out->c_out4 = c_out4;
    out->c_in4  = c_in4;
    out->k_h    = 1u;
    return true;
}

typedef struct ocl_resnet_w {
    ocl_conv_w_t conv1;
    ocl_conv_w_t conv2;
    bool         has_shortcut;
    ocl_conv_w_t shortcut;
    ocl_mem      norm1_g;
    ocl_mem      norm1_b;
    ocl_mem      norm2_g;
    ocl_mem      norm2_b;
    uint32_t     c_in;
    uint32_t     c_out;
} ocl_resnet_w_t;

static void ocl_free_resnet(ocl_vae_ctx_t *o, ocl_resnet_w_t *r) {
    ocl_free_conv(o, &r->conv1);
    ocl_free_conv(o, &r->conv2);
    ocl_free_conv(o, &r->shortcut);
    if (r->norm1_g) o->cl.ReleaseMemObject(r->norm1_g);
    if (r->norm1_b) o->cl.ReleaseMemObject(r->norm1_b);
    if (r->norm2_g) o->cl.ReleaseMemObject(r->norm2_g);
    if (r->norm2_b) o->cl.ReleaseMemObject(r->norm2_b);
    memset(r, 0, sizeof(*r));
}

static bool ocl_upload_wan_resnet(ocl_vae_ctx_t *o, const q4_img_file_t *f,
                                  uint32_t base_idx, uint32_t c_in, uint32_t c_out,
                                  bool has_sc, ocl_resnet_w_t *out) {
    memset(out, 0, sizeof(*out));
    out->has_shortcut = has_sc;
    out->c_in = c_in; out->c_out = c_out;
    if (!ocl_upload_conv_ex(o, f, base_idx + 0u, base_idx + 1u, c_out, c_in,  3u, 3u, 3u, &out->conv1)) return false;
    if (!ocl_upload_conv_ex(o, f, base_idx + 2u, base_idx + 3u, c_out, c_out, 3u, 3u, 3u, &out->conv2)) { ocl_free_resnet(o, out); return false; }
    uint32_t no = 4u;
    if (has_sc) {
        if (!ocl_upload_conv_ex(o, f, base_idx + 4u, base_idx + 5u, c_out, c_in, 1u, 1u, 1u, &out->shortcut)) { ocl_free_resnet(o, out); return false; }
        no = 6u;
    }
    out->norm1_g = ocl_upload_vec_bf16_as_f32_pad(o, f, base_idx + no + 0u, c_in,  c_in);
    out->norm2_g = ocl_upload_vec_bf16_as_f32_pad(o, f, base_idx + no + 1u, c_out, c_out);
    if (!out->norm1_g || !out->norm2_g) { ocl_free_resnet(o, out); return false; }
    return true;
}

static bool ocl_upload_flux2_resnet(ocl_vae_ctx_t *o, const q4_img_file_t *f,
                                    const q4_img_flux2_vae_resnet_idx_t *ri,
                                    ocl_resnet_w_t *out) {
    memset(out, 0, sizeof(*out));
    out->has_shortcut = ri->has_shortcut;
    out->c_in = ri->c_in; out->c_out = ri->c_out;
    if (!ocl_upload_conv_ex(o, f, ri->conv1_b, ri->conv1_w, ri->c_out, ri->c_in,  1u, 3u, 3u, &out->conv1)) return false;
    if (!ocl_upload_conv_ex(o, f, ri->conv2_b, ri->conv2_w, ri->c_out, ri->c_out, 1u, 3u, 3u, &out->conv2)) { ocl_free_resnet(o, out); return false; }
    if (ri->has_shortcut) {
        if (!ocl_upload_conv_ex(o, f, ri->sc_b, ri->sc_w, ri->c_out, ri->c_in, 1u, 1u, 1u, &out->shortcut)) { ocl_free_resnet(o, out); return false; }
    }
    out->norm1_b = ocl_upload_vec_bf16_as_f32_pad(o, f, ri->norm1_b, ri->c_in,  ri->c_in);
    out->norm1_g = ocl_upload_vec_bf16_as_f32_pad(o, f, ri->norm1_w, ri->c_in,  ri->c_in);
    out->norm2_b = ocl_upload_vec_bf16_as_f32_pad(o, f, ri->norm2_b, ri->c_out, ri->c_out);
    out->norm2_g = ocl_upload_vec_bf16_as_f32_pad(o, f, ri->norm2_w, ri->c_out, ri->c_out);
    if (!out->norm1_b || !out->norm1_g || !out->norm2_b || !out->norm2_g) { ocl_free_resnet(o, out); return false; }
    return true;
}

/* ---- Persistent Weight Bundles, Cached Scratch & Recordable Queue Cache ---- */
typedef struct ocl_wan_weights {
    ocl_conv_w_t   post_q, conv_in, conv_out;
    ocl_conv_w_t   mid_qkv, mid_proj;
    ocl_mem        mid_norm_g, norm_out_g;
    ocl_resnet_w_t mid_r0, mid_r1;
    ocl_resnet_w_t up0_r[3], up1_r[3], up2_r[3], up3_r[3];
    ocl_conv_w_t   up0_rs, up1_rs, up2_rs;
} ocl_wan_weights_t;

typedef struct ocl_flux2_weights {
    q4_img_flux2_vae_layout_t L;
    ocl_conv_w_t   post_q, conv_in, conv_out;
    ocl_conv_w_t   mid_qkv, mid_proj;
    ocl_mem        mid_gn_g, mid_gn_b, norm_out_g, norm_out_b;
    ocl_resnet_w_t mid_r[2], up_r[4][4];
    ocl_conv_w_t   up_conv[3];
} ocl_flux2_weights_t;

typedef struct ocl_rec_key {
    uint32_t arch;
    uint32_t h_dim;
    uint32_t w_dim;
    bool     flag0;
    bool     clamp;
    bool     use_img2d_act;
    bool     use_fused_up2x;
} ocl_rec_key_t;

struct q4_img_vae_ocl_cache {
    pthread_mutex_t     mu;
    bool                ctx_ready;
    bool                ctx_failed;
    ocl_vae_ctx_t       o;

    /* Persistent tiny GPU scratch (8.25 KiB GN32 stats) */
    ocl_mem             gn_part;
    ocl_mem             gn_stats;

    /* Persistent GPU activation scratch (CL_MEM_HOST_NO_ACCESS; zero per-decode alloc!) */
    ocl_mem             scr_cur;
    ocl_mem             scr_nxt;
    ocl_mem             scr_tmp_f32;
    ocl_mem             scr_tmp_f16;
    ocl_mem             scr_tmp_img;
    ocl_mem             scr_d_in;
    ocl_mem             scr_d_out;
    size_t              scr_f32_bytes;
    size_t              scr_f16_bytes;
    size_t              scr_img_w;
    size_t              scr_img_h;
    size_t              scr_in_bytes;
    size_t              scr_out_bytes;

    /* cl_qcom_recordable_queues graph recording cache (auto-chunked) */
    ocl_recording_qcom  recs[Q4_OCL_MAX_RECS];
    uint32_t            n_recs;
    bool                rec_valid;
    bool                rec_capturing;
    bool                rec_open;
    uint32_t            rec_chunk_dispatches;
    ocl_rec_key_t       rec_key;

    /* Loaded weight cache key */
    uint32_t            loaded_arch;
    char                loaded_path[512];
    uint64_t            loaded_size;
    uint8_t             loaded_sha8[8];
    ocl_wan_weights_t   wan;
    ocl_flux2_weights_t flux2;
};

static bool ocl_cache_end_open_recording(q4_img_vae_ocl_cache_t *c) {
    if (!c || !c->rec_open) return true;
    c->rec_open = false;
    if (!c->ctx_ready || !c->o.cl.EndRecordingQCOM ||
        c->n_recs == 0u || c->n_recs > Q4_OCL_MAX_RECS) {
        return false;
    }
    ocl_recording_qcom rec = c->recs[c->n_recs - 1u];
    if (!rec) return false;
    return (c->o.cl.EndRecordingQCOM(rec) == OCL_SUCCESS);
}

static void ocl_cache_clear_recordings(q4_img_vae_ocl_cache_t *c) {
    if (!c) return;
    /* Always close any active recording before clReleaseRecordingQCOM (prevents open q_rec). */
    (void)ocl_cache_end_open_recording(c);
    if (c->ctx_ready && c->o.cl.ReleaseRecordingQCOM) {
        for (uint32_t i = 0u; i < c->n_recs && i < Q4_OCL_MAX_RECS; i++) {
            if (c->recs[i]) {
                (void)c->o.cl.ReleaseRecordingQCOM(c->recs[i]);
                c->recs[i] = NULL;
            }
        }
    }
    c->n_recs               = 0u;
    c->rec_valid            = false;
    c->rec_capturing        = false;
    c->rec_open             = false;
    c->rec_chunk_dispatches = 0u;
    memset(&c->rec_key, 0, sizeof(c->rec_key));
}

static void ocl_cache_clear_scratch(q4_img_vae_ocl_cache_t *c) {
    if (!c || !c->ctx_ready) return;
    ocl_cache_clear_recordings(c);
    if (c->scr_cur)     { c->o.cl.ReleaseMemObject(c->scr_cur);     c->scr_cur     = NULL; }
    if (c->scr_nxt)     { c->o.cl.ReleaseMemObject(c->scr_nxt);     c->scr_nxt     = NULL; }
    if (c->scr_tmp_f32) { c->o.cl.ReleaseMemObject(c->scr_tmp_f32); c->scr_tmp_f32 = NULL; }
    if (c->scr_tmp_f16) { c->o.cl.ReleaseMemObject(c->scr_tmp_f16); c->scr_tmp_f16 = NULL; }
    if (c->scr_tmp_img) { c->o.cl.ReleaseMemObject(c->scr_tmp_img); c->scr_tmp_img = NULL; }
    if (c->scr_d_in)    { c->o.cl.ReleaseMemObject(c->scr_d_in);    c->scr_d_in    = NULL; }
    if (c->scr_d_out)   { c->o.cl.ReleaseMemObject(c->scr_d_out);   c->scr_d_out   = NULL; }
    c->scr_f32_bytes = 0u;
    c->scr_f16_bytes = 0u;
    c->scr_img_w     = 0u;
    c->scr_img_h     = 0u;
    c->scr_in_bytes  = 0u;
    c->scr_out_bytes = 0u;
}

static bool ocl_cache_ensure_scratch(q4_img_vae_ocl_cache_t *c,
                                     size_t f32_bytes,
                                     size_t f16_bytes,
                                     size_t img_w,
                                     size_t img_h,
                                     size_t in_bytes,
                                     size_t out_bytes) {
    if (!c || !c->ctx_ready) return false;
    const bool want_img = (img_w > 0u && img_h > 0u);
    const bool img_ok   = !want_img || (c->scr_tmp_img != NULL && c->scr_img_w >= img_w && c->scr_img_h >= img_h);
    if (c->scr_cur && c->scr_nxt && c->scr_tmp_f32 && c->scr_tmp_f16 &&
        c->scr_d_in && c->scr_d_out && img_ok &&
        c->scr_f32_bytes >= f32_bytes &&
        c->scr_f16_bytes >= f16_bytes &&
        c->scr_in_bytes  >= in_bytes &&
        c->scr_out_bytes >= out_bytes) {
        return true;
    }

    ocl_cache_clear_scratch(c);
    ocl_vae_ctx_t *o = &c->o;
    const ocl_bitfield gpu_priv = OCL_MEM_READ_WRITE | OCL_MEM_HOST_NO_ACCESS;
    ocl_int e0 = OCL_SUCCESS, e1 = OCL_SUCCESS, e2 = OCL_SUCCESS, e3 = OCL_SUCCESS;
    ocl_int e4 = OCL_SUCCESS, e5 = OCL_SUCCESS, e6 = OCL_SUCCESS;

    c->scr_cur     = ocl_create_buf_opt(o, gpu_priv, f32_bytes, NULL, &e0);
    c->scr_nxt     = ocl_create_buf_opt(o, gpu_priv, f32_bytes, NULL, &e1);
    c->scr_tmp_f32 = ocl_create_buf_opt(o, gpu_priv, f32_bytes, NULL, &e2);
    c->scr_tmp_f16 = ocl_create_buf_opt(o, gpu_priv, f16_bytes, NULL, &e3);
    c->scr_d_in    = ocl_create_buf_opt(o, OCL_MEM_READ_ONLY  | OCL_MEM_HOST_WRITE_ONLY, in_bytes,  NULL, &e4);
    c->scr_d_out   = ocl_create_buf_opt(o, OCL_MEM_WRITE_ONLY | OCL_MEM_HOST_READ_ONLY,  out_bytes, NULL, &e5);
    if (want_img) {
        c->scr_tmp_img = ocl_create_img2d_opt(o, gpu_priv, img_w, img_h, NULL, &e6);
    }

    const bool ok = (c->scr_cur && e0 == OCL_SUCCESS &&
                     c->scr_nxt && e1 == OCL_SUCCESS &&
                     c->scr_tmp_f32 && e2 == OCL_SUCCESS &&
                     c->scr_tmp_f16 && e3 == OCL_SUCCESS &&
                     c->scr_d_in && e4 == OCL_SUCCESS &&
                     c->scr_d_out && e5 == OCL_SUCCESS &&
                     (!want_img || (c->scr_tmp_img && e6 == OCL_SUCCESS)));
    if (!ok) {
        ocl_cache_clear_scratch(c);
        return false;
    }
    c->scr_f32_bytes = f32_bytes;
    c->scr_f16_bytes = f16_bytes;
    c->scr_img_w     = want_img ? img_w : 0u;
    c->scr_img_h     = want_img ? img_h : 0u;
    c->scr_in_bytes  = in_bytes;
    c->scr_out_bytes = out_bytes;
    return true;
}

static void ocl_free_wan_weights(ocl_vae_ctx_t *o, ocl_wan_weights_t *w) {
    ocl_free_conv(o, &w->post_q); ocl_free_conv(o, &w->conv_in); ocl_free_conv(o, &w->conv_out);
    ocl_free_conv(o, &w->mid_qkv); ocl_free_conv(o, &w->mid_proj);
    if (w->mid_norm_g) o->cl.ReleaseMemObject(w->mid_norm_g);
    if (w->norm_out_g) o->cl.ReleaseMemObject(w->norm_out_g);
    ocl_free_resnet(o, &w->mid_r0); ocl_free_resnet(o, &w->mid_r1);
    for (int i = 0; i < 3; i++) {
        ocl_free_resnet(o, &w->up0_r[i]); ocl_free_resnet(o, &w->up1_r[i]);
        ocl_free_resnet(o, &w->up2_r[i]); ocl_free_resnet(o, &w->up3_r[i]);
    }
    ocl_free_conv(o, &w->up0_rs); ocl_free_conv(o, &w->up1_rs); ocl_free_conv(o, &w->up2_rs);
    memset(w, 0, sizeof(*w));
}

static void ocl_free_flux2_weights(ocl_vae_ctx_t *o, ocl_flux2_weights_t *w) {
    ocl_free_conv(o, &w->post_q); ocl_free_conv(o, &w->conv_in); ocl_free_conv(o, &w->conv_out);
    ocl_free_conv(o, &w->mid_qkv); ocl_free_conv(o, &w->mid_proj);
    if (w->mid_gn_g)   o->cl.ReleaseMemObject(w->mid_gn_g);
    if (w->mid_gn_b)   o->cl.ReleaseMemObject(w->mid_gn_b);
    if (w->norm_out_g) o->cl.ReleaseMemObject(w->norm_out_g);
    if (w->norm_out_b) o->cl.ReleaseMemObject(w->norm_out_b);
    ocl_free_resnet(o, &w->mid_r[0]); ocl_free_resnet(o, &w->mid_r[1]);
    for (uint32_t s = 0u; s < 4u; s++) {
        for (uint32_t r = 0u; r < 4u; r++) ocl_free_resnet(o, &w->up_r[s][r]);
        if (s < 3u) ocl_free_conv(o, &w->up_conv[s]);
    }
    memset(w, 0, sizeof(*w));
}

static void ocl_cache_clear_weights(q4_img_vae_ocl_cache_t *c) {
    if (!c || !c->ctx_ready) return;
    ocl_cache_clear_recordings(c);
    if (c->loaded_arch == (uint32_t)Q4_IMG_ARCH_VAE_QWEN_WAN) {
        ocl_free_wan_weights(&c->o, &c->wan);
    } else if (c->loaded_arch == (uint32_t)Q4_IMG_ARCH_VAE_FLUX2) {
        ocl_free_flux2_weights(&c->o, &c->flux2);
    }
    c->loaded_arch = 0u;
    c->loaded_path[0] = '\0';
    c->loaded_size = 0ULL;
    memset(c->loaded_sha8, 0, sizeof(c->loaded_sha8));
}

static bool ocl_cache_matches_file(const q4_img_vae_ocl_cache_t *c, const q4_img_file_t *f) {
    return (c && f && c->ctx_ready &&
            c->loaded_arch == f->hdr.arch_id &&
            c->loaded_size == f->file_size &&
            strncmp(c->loaded_path, f->path, sizeof(c->loaded_path)) == 0 &&
            memcmp(c->loaded_sha8, f->hdr.payload_sha256, 8u) == 0);
}

static bool ocl_cache_ensure_loaded(q4_img_vae_ocl_cache_t *c, const q4_img_file_t *vae_file) {
    if (!c || !vae_file) return false;
    if (ocl_cache_matches_file(c, vae_file)) return true;
    if (c->ctx_failed) return false;

    if (!c->ctx_ready) {
        if (!ocl_ctx_init(&c->o, vae_file->path)) {
            c->ctx_failed = true;
            return false;
        }
        ocl_int err1 = 0, err2 = 0;
        const ocl_bitfield gpu_priv = OCL_MEM_READ_WRITE | OCL_MEM_HOST_NO_ACCESS;
        c->gn_part  = ocl_create_buf_opt(&c->o, gpu_priv, 512u * 4u * sizeof(float), NULL, &err1);
        c->gn_stats = ocl_create_buf_opt(&c->o, gpu_priv, 32u * 2u * sizeof(float),  NULL, &err2);
        if (!c->gn_part || !c->gn_stats || err1 != OCL_SUCCESS || err2 != OCL_SUCCESS) {
            if (c->gn_part)  { c->o.cl.ReleaseMemObject(c->gn_part);  c->gn_part  = NULL; }
            if (c->gn_stats) { c->o.cl.ReleaseMemObject(c->gn_stats); c->gn_stats = NULL; }
            ocl_ctx_destroy(&c->o);
            c->ctx_failed = true;
            return false;
        }
        c->ctx_ready = true;
    }

    ocl_cache_clear_weights(c);

    bool ok = false;
    if (vae_file->hdr.arch_id == (uint32_t)Q4_IMG_ARCH_VAE_QWEN_WAN && vae_file->tensor_count >= 146u) {
        ocl_wan_weights_t *w = &c->wan;
        ok = true;
        ok = ok && ocl_upload_conv_ex(&c->o, vae_file, 10u, 11u,   16u,  16u, 1u, 1u, 1u, &w->post_q);
        ok = ok && ocl_upload_conv_ex(&c->o, vae_file,  0u,  1u,  384u,  16u, 3u, 3u, 3u, &w->conv_in);
        ok = ok && ocl_upload_wan_resnet(&c->o, vae_file, 19u, 384u, 384u, false, &w->mid_r0);
        ok = ok && ((w->mid_norm_g = ocl_upload_vec_bf16_as_f32_pad(&c->o, vae_file, 14u, 384u, 384u)) != NULL);
        ok = ok && ocl_upload_conv_ex(&c->o, vae_file, 15u, 16u,  384u, 384u, 1u, 1u, 1u, &w->mid_proj);
        ok = ok && ocl_upload_conv_ex(&c->o, vae_file, 17u, 18u, 1152u, 384u, 1u, 1u, 1u, &w->mid_qkv);
        ok = ok && ocl_upload_wan_resnet(&c->o, vae_file, 64u, 384u, 384u, false, &w->mid_r1);

        ok = ok && ocl_upload_wan_resnet(&c->o, vae_file, 25u, 384u, 384u, false, &w->up0_r[0]);
        ok = ok && ocl_upload_wan_resnet(&c->o, vae_file, 31u, 384u, 384u, false, &w->up0_r[1]);
        ok = ok && ocl_upload_wan_resnet(&c->o, vae_file, 37u, 384u, 384u, false, &w->up0_r[2]);
        ok = ok && ocl_upload_conv_ex(&c->o, vae_file, 43u, 44u, 192u, 384u, 1u, 3u, 3u, &w->up0_rs);

        ok = ok && ocl_upload_wan_resnet(&c->o, vae_file, 70u, 192u, 384u, true,  &w->up1_r[0]);
        ok = ok && ocl_upload_wan_resnet(&c->o, vae_file, 78u, 384u, 384u, false, &w->up1_r[1]);
        ok = ok && ocl_upload_wan_resnet(&c->o, vae_file, 84u, 384u, 384u, false, &w->up1_r[2]);
        ok = ok && ocl_upload_conv_ex(&c->o, vae_file, 90u, 91u, 192u, 384u, 1u, 3u, 3u, &w->up1_rs);

        ok = ok && ocl_upload_wan_resnet(&c->o, vae_file, 106u, 192u, 192u, false, &w->up2_r[0]);
        ok = ok && ocl_upload_wan_resnet(&c->o, vae_file, 112u, 192u, 192u, false, &w->up2_r[1]);
        ok = ok && ocl_upload_wan_resnet(&c->o, vae_file, 118u, 192u, 192u, false, &w->up2_r[2]);
        ok = ok && ocl_upload_conv_ex(&c->o, vae_file, 124u, 125u, 96u, 192u, 1u, 3u, 3u, &w->up2_rs);

        ok = ok && ocl_upload_wan_resnet(&c->o, vae_file, 128u, 96u, 96u, false, &w->up3_r[0]);
        ok = ok && ocl_upload_wan_resnet(&c->o, vae_file, 134u, 96u, 96u, false, &w->up3_r[1]);
        ok = ok && ocl_upload_wan_resnet(&c->o, vae_file, 140u, 96u, 96u, false, &w->up3_r[2]);

        ok = ok && ((w->norm_out_g = ocl_upload_vec_bf16_as_f32_pad(&c->o, vae_file, 4u, 96u, 96u)) != NULL);
        ok = ok && ocl_upload_conv_ex(&c->o, vae_file, 2u, 3u, 4u, 96u, 3u, 3u, 3u, &w->conv_out);
        if (!ok) ocl_free_wan_weights(&c->o, w);
    } else if (q4_img_flux2_vae_parse_layout(vae_file, &c->flux2.L)) {
        ocl_flux2_weights_t *w = &c->flux2;
        const q4_img_flux2_vae_layout_t *L = &w->L;
        const uint32_t C0 = L->c_stage[0], C1 = L->c_stage[1];
        const uint32_t C2 = L->c_stage[2], C3 = L->c_stage[3];
        const uint32_t up_c[4] = { C3, C2, C1, C0 };
        ok = true;
        if (L->has_post_quant) {
            ok = ok && ocl_upload_conv_ex(&c->o, vae_file, L->post_q_b, L->post_q_w, 32u, 32u, 1u, 1u, 1u, &w->post_q);
        }
        ok = ok && ocl_upload_conv_ex(&c->o, vae_file, L->conv_in_b, L->conv_in_w, C3, 32u, 1u, 3u, 3u, &w->conv_in);
        ok = ok && ((w->mid_gn_b = ocl_upload_vec_bf16_as_f32_pad(&c->o, vae_file, L->mid_gn_b, C3, C3)) != NULL);
        ok = ok && ((w->mid_gn_g = ocl_upload_vec_bf16_as_f32_pad(&c->o, vae_file, L->mid_gn_w, C3, C3)) != NULL);
        ok = ok && ocl_upload_fused_qkv_1x1(&c->o, vae_file, L->mid_q_b, L->mid_q_w, L->mid_k_b, L->mid_k_w,
                                            L->mid_v_b, L->mid_v_w, C3, &w->mid_qkv);
        ok = ok && ocl_upload_conv_ex(&c->o, vae_file, L->mid_out_b, L->mid_out_w, C3, C3, 1u, 1u, 1u, &w->mid_proj);
        ok = ok && ocl_upload_flux2_resnet(&c->o, vae_file, &L->mid_r[0], &w->mid_r[0]);
        ok = ok && ocl_upload_flux2_resnet(&c->o, vae_file, &L->mid_r[1], &w->mid_r[1]);
        for (uint32_t s = 0u; s < 4u && ok; s++) {
            for (uint32_t r = 0u; r < L->n_resnets && ok; r++) {
                ok = ocl_upload_flux2_resnet(&c->o, vae_file, &L->up_r[s][r], &w->up_r[s][r]);
            }
            if (s < 3u && ok) {
                ok = ocl_upload_conv_ex(&c->o, vae_file, L->up_conv_b[s], L->up_conv_w[s],
                                        up_c[s], up_c[s], 1u, 3u, 3u, &w->up_conv[s]);
            }
        }
        ok = ok && ((w->norm_out_b = ocl_upload_vec_bf16_as_f32_pad(&c->o, vae_file, L->norm_out_b, C0, C0)) != NULL);
        ok = ok && ((w->norm_out_g = ocl_upload_vec_bf16_as_f32_pad(&c->o, vae_file, L->norm_out_w, C0, C0)) != NULL);
        ok = ok && ocl_upload_conv_ex(&c->o, vae_file, L->conv_out_b, L->conv_out_w, 3u, C0, 1u, 3u, 3u, &w->conv_out);
        if (!ok) ocl_free_flux2_weights(&c->o, w);
    }

    if (ok) {
        c->loaded_arch = vae_file->hdr.arch_id;
        snprintf(c->loaded_path, sizeof(c->loaded_path), "%s", vae_file->path);
        c->loaded_size = vae_file->file_size;
        memcpy(c->loaded_sha8, vae_file->hdr.payload_sha256, 8u);
    }
    return ok;
}

q4_img_vae_ocl_cache_t *q4_img_vae_ocl_cache_create(void) {
    q4_img_vae_ocl_cache_t *c = (q4_img_vae_ocl_cache_t *)calloc(1u, sizeof(*c));
    if (!c) return NULL;
    pthread_mutex_init(&c->mu, NULL);
    return c;
}

void q4_img_vae_ocl_cache_destroy(q4_img_vae_ocl_cache_t *cache) {
    if (!cache) return;
    pthread_mutex_lock(&cache->mu);
    if (cache->ctx_ready) {
        ocl_cache_clear_scratch(cache);
        ocl_cache_clear_weights(cache);
        if (cache->gn_part)  cache->o.cl.ReleaseMemObject(cache->gn_part);
        if (cache->gn_stats) cache->o.cl.ReleaseMemObject(cache->gn_stats);
        ocl_ctx_destroy(&cache->o);
        cache->ctx_ready = false;
    }
    pthread_mutex_unlock(&cache->mu);
    pthread_mutex_destroy(&cache->mu);
    free(cache);
}

void q4_img_vae_ocl_cache_trim_weights(q4_img_vae_ocl_cache_t *cache) {
    if (!cache) return;
    pthread_mutex_lock(&cache->mu);
    if (cache->ctx_ready) {
        ocl_cache_clear_scratch(cache);
        ocl_cache_clear_weights(cache);
    }
    pthread_mutex_unlock(&cache->mu);
}

/* ---- Unified NDRange Enqueue (Live or Auto-Chunked Recordable Queue) ---- */
static bool ocl_ndrange(q4_img_vae_ocl_cache_t *c, ocl_kernel k,
                        ocl_uint dim, const size_t *g, const size_t *l) {
    ocl_vae_ctx_t *o = &c->o;
    if (c->rec_capturing) {
        if (!c->rec_open || c->rec_chunk_dispatches >= o->rec_max_size) {
            if (c->rec_open) {
                if (!ocl_cache_end_open_recording(c)) return false;
            }
            if (c->n_recs >= Q4_OCL_MAX_RECS) return false;
            ocl_int rerr = OCL_SUCCESS;
            ocl_recording_qcom rec = o->cl.NewRecordingQCOM(o->q_rec, &rerr);
            if (!rec || rerr != OCL_SUCCESS) return false;
            c->recs[c->n_recs++]    = rec;
            c->rec_open             = true;
            c->rec_chunk_dispatches = 0u;
        }
        if (o->cl.EnqueueNDRangeKernel(o->q_rec, k, dim, NULL, g, l, 0u, NULL, NULL) != OCL_SUCCESS) {
            return false;
        }
        c->rec_chunk_dispatches++;
        return true;
    }
    return (o->cl.EnqueueNDRangeKernel(o->q, k, dim, NULL, g, l, 0u, NULL, NULL) == OCL_SUCCESS);
}

/* ---- Kernel Enqueue Helpers ---- */

static bool ocl_enq_in_pack(q4_img_vae_ocl_cache_t *c, ocl_mem x_nchw, ocl_mem y_nc4_f16,
                            uint32_t C4, uint32_t sp, float scale) {
    ocl_vae_ctx_t *o = &c->o;
    bool ok = true;
    ok = ok && (o->cl.SetKernelArg(o->k_in_pack, 0, sizeof(ocl_mem),  &x_nchw)    == OCL_SUCCESS);
    ok = ok && (o->cl.SetKernelArg(o->k_in_pack, 1, sizeof(ocl_mem),  &y_nc4_f16) == OCL_SUCCESS);
    ok = ok && (o->cl.SetKernelArg(o->k_in_pack, 2, sizeof(ocl_uint), &C4)        == OCL_SUCCESS);
    ok = ok && (o->cl.SetKernelArg(o->k_in_pack, 3, sizeof(ocl_uint), &sp)        == OCL_SUCCESS);
    ok = ok && (o->cl.SetKernelArg(o->k_in_pack, 4, sizeof(float),    &scale)     == OCL_SUCCESS);
    size_t g0 = 0u, l0 = 0u;
    q4_img_ocl_plan_lws_cu(o->max_cu, o->max_wg, o->wave_sz, sp, &g0, &l0);
    size_t g[2] = { g0, C4 };
    size_t l[2] = { l0, 1u };
    return ok && ocl_ndrange(c, o->k_in_pack, 2u, g, l);
}

static bool ocl_enq_in_pack_img2d(q4_img_vae_ocl_cache_t *c, ocl_mem x_nchw, ocl_mem y_img,
                                  uint32_t C4, uint32_t H, uint32_t W, float scale) {
    ocl_vae_ctx_t *o = &c->o;
    const uint32_t sh   = ocl_img2d_c4_x_shift(C4, W, o->max_img2d_w);
    const uint32_t mask = (1u << sh) - 1u;
    bool ok = true;
    ok = ok && (o->cl.SetKernelArg(o->k_in_pack_img2d, 0, sizeof(ocl_mem),  &x_nchw) == OCL_SUCCESS);
    ok = ok && (o->cl.SetKernelArg(o->k_in_pack_img2d, 1, sizeof(ocl_mem),  &y_img)  == OCL_SUCCESS);
    ok = ok && (o->cl.SetKernelArg(o->k_in_pack_img2d, 2, sizeof(ocl_uint), &C4)     == OCL_SUCCESS);
    ok = ok && (o->cl.SetKernelArg(o->k_in_pack_img2d, 3, sizeof(ocl_uint), &H)      == OCL_SUCCESS);
    ok = ok && (o->cl.SetKernelArg(o->k_in_pack_img2d, 4, sizeof(ocl_uint), &W)      == OCL_SUCCESS);
    ok = ok && (o->cl.SetKernelArg(o->k_in_pack_img2d, 5, sizeof(ocl_uint), &sh)     == OCL_SUCCESS);
    ok = ok && (o->cl.SetKernelArg(o->k_in_pack_img2d, 6, sizeof(ocl_uint), &mask)   == OCL_SUCCESS);
    ok = ok && (o->cl.SetKernelArg(o->k_in_pack_img2d, 7, sizeof(float),    &scale)  == OCL_SUCCESS);
    size_t g[3] = { ((size_t)W + 15u) & ~(size_t)15u, ((size_t)H + 3u) & ~(size_t)3u, C4 };
    size_t l[3] = { 16u, 4u, 1u };
    return ok && ocl_ndrange(c, o->k_in_pack_img2d, 3u, g, l);
}

static bool ocl_enq_f32_to_f16(q4_img_vae_ocl_cache_t *c, ocl_mem x_f32, ocl_mem y_f16, uint32_t n4) {
    ocl_vae_ctx_t *o = &c->o;
    bool ok = true;
    ok = ok && (o->cl.SetKernelArg(o->k_f32_to_f16, 0, sizeof(ocl_mem),  &x_f32) == OCL_SUCCESS);
    ok = ok && (o->cl.SetKernelArg(o->k_f32_to_f16, 1, sizeof(ocl_mem),  &y_f16) == OCL_SUCCESS);
    ok = ok && (o->cl.SetKernelArg(o->k_f32_to_f16, 2, sizeof(ocl_uint), &n4)    == OCL_SUCCESS);
    size_t g = 0u, l = 0u;
    q4_img_ocl_plan_lws_cu(o->max_cu, o->max_wg, o->wave_sz, n4, &g, &l);
    return ok && ocl_ndrange(c, o->k_f32_to_f16, 1u, &g, &l);
}

static bool ocl_enq_f32_to_img2d(q4_img_vae_ocl_cache_t *c, ocl_mem x_f32, ocl_mem y_img,
                                 uint32_t C4, uint32_t H, uint32_t W) {
    ocl_vae_ctx_t *o = &c->o;
    const uint32_t sh   = ocl_img2d_c4_x_shift(C4, W, o->max_img2d_w);
    const uint32_t mask = (1u << sh) - 1u;
    bool ok = true;
    ok = ok && (o->cl.SetKernelArg(o->k_f32_to_img2d, 0, sizeof(ocl_mem),  &x_f32) == OCL_SUCCESS);
    ok = ok && (o->cl.SetKernelArg(o->k_f32_to_img2d, 1, sizeof(ocl_mem),  &y_img) == OCL_SUCCESS);
    ok = ok && (o->cl.SetKernelArg(o->k_f32_to_img2d, 2, sizeof(ocl_uint), &C4)    == OCL_SUCCESS);
    ok = ok && (o->cl.SetKernelArg(o->k_f32_to_img2d, 3, sizeof(ocl_uint), &H)     == OCL_SUCCESS);
    ok = ok && (o->cl.SetKernelArg(o->k_f32_to_img2d, 4, sizeof(ocl_uint), &W)     == OCL_SUCCESS);
    ok = ok && (o->cl.SetKernelArg(o->k_f32_to_img2d, 5, sizeof(ocl_uint), &sh)    == OCL_SUCCESS);
    ok = ok && (o->cl.SetKernelArg(o->k_f32_to_img2d, 6, sizeof(ocl_uint), &mask)  == OCL_SUCCESS);
    size_t g[3] = { ((size_t)W + 15u) & ~(size_t)15u, ((size_t)H + 3u) & ~(size_t)3u, C4 };
    size_t l[3] = { 16u, 4u, 1u };
    return ok && ocl_ndrange(c, o->k_f32_to_img2d, 3u, g, l);
}

static bool ocl_enq_wan_rms(q4_img_vae_ocl_cache_t *c, ocl_mem x_f32, ocl_mem gamma,
                            ocl_mem y_out, bool to_img2d,
                            uint32_t C, uint32_t H, uint32_t W, int do_silu) {
    ocl_vae_ctx_t *o = &c->o;
    const uint32_t C4 = C >> 2u;
    bool ok = true;
    if (to_img2d && o->k_wan_rms_img2d) {
        const uint32_t sh   = ocl_img2d_c4_x_shift(C4, W, o->max_img2d_w);
        const uint32_t mask = (1u << sh) - 1u;
        ocl_kernel k = o->k_wan_rms_img2d;
        ok = ok && (o->cl.SetKernelArg(k, 0, sizeof(ocl_mem),  &x_f32)   == OCL_SUCCESS);
        ok = ok && (o->cl.SetKernelArg(k, 1, sizeof(ocl_mem),  &gamma)   == OCL_SUCCESS);
        ok = ok && (o->cl.SetKernelArg(k, 2, sizeof(ocl_mem),  &y_out)   == OCL_SUCCESS);
        ok = ok && (o->cl.SetKernelArg(k, 3, sizeof(ocl_uint), &C4)      == OCL_SUCCESS);
        ok = ok && (o->cl.SetKernelArg(k, 4, sizeof(ocl_uint), &H)       == OCL_SUCCESS);
        ok = ok && (o->cl.SetKernelArg(k, 5, sizeof(ocl_uint), &W)       == OCL_SUCCESS);
        ok = ok && (o->cl.SetKernelArg(k, 6, sizeof(ocl_uint), &sh)      == OCL_SUCCESS);
        ok = ok && (o->cl.SetKernelArg(k, 7, sizeof(ocl_uint), &mask)    == OCL_SUCCESS);
        ok = ok && (o->cl.SetKernelArg(k, 8, sizeof(ocl_int),  &do_silu) == OCL_SUCCESS);
        size_t g[2] = { ((size_t)W + 31u) & ~(size_t)31u, (size_t)H * 4u };
        size_t l[2] = { 32u, 4u };
        return ok && ocl_ndrange(c, k, 2u, g, l);
    }
    const uint32_t sp = H * W;
    ok = ok && (o->cl.SetKernelArg(o->k_wan_rms, 0, sizeof(ocl_mem),  &x_f32)   == OCL_SUCCESS);
    ok = ok && (o->cl.SetKernelArg(o->k_wan_rms, 1, sizeof(ocl_mem),  &gamma)   == OCL_SUCCESS);
    ok = ok && (o->cl.SetKernelArg(o->k_wan_rms, 2, sizeof(ocl_mem),  &y_out)   == OCL_SUCCESS);
    ok = ok && (o->cl.SetKernelArg(o->k_wan_rms, 3, sizeof(ocl_uint), &C4)      == OCL_SUCCESS);
    ok = ok && (o->cl.SetKernelArg(o->k_wan_rms, 4, sizeof(ocl_uint), &sp)      == OCL_SUCCESS);
    ok = ok && (o->cl.SetKernelArg(o->k_wan_rms, 5, sizeof(ocl_int),  &do_silu) == OCL_SUCCESS);
    size_t g[2] = { ((size_t)sp + 31u) & ~(size_t)31u, 4u };
    size_t l[2] = { 32u, 4u };
    return ok && ocl_ndrange(c, o->k_wan_rms, 2u, g, l);
}

static bool ocl_enq_flux2_gn32(q4_img_vae_ocl_cache_t *c, ocl_mem x_f32,
                               ocl_mem gamma, ocl_mem beta, ocl_mem y_out, bool to_img2d,
                               uint32_t C, uint32_t H, uint32_t W, int do_silu) {
    ocl_vae_ctx_t *o = &c->o;
    const uint32_t sp      = H * W;
    const uint32_t C4      = C >> 2u;
    const uint32_t g_shift = ocl_gn32_g_shift(C);
    bool ok = true;

    ok = ok && (o->cl.SetKernelArg(o->k_gn32_part, 0, sizeof(ocl_mem),  &x_f32)      == OCL_SUCCESS);
    ok = ok && (o->cl.SetKernelArg(o->k_gn32_part, 1, sizeof(ocl_mem),  &c->gn_part) == OCL_SUCCESS);
    ok = ok && (o->cl.SetKernelArg(o->k_gn32_part, 2, sizeof(ocl_uint), &C)          == OCL_SUCCESS);
    ok = ok && (o->cl.SetKernelArg(o->k_gn32_part, 3, sizeof(ocl_uint), &sp)         == OCL_SUCCESS);
    size_t gp[2] = { 16u * 256u, 32u };
    size_t lp[2] = { 256u, 1u };
    ok = ok && ocl_ndrange(c, o->k_gn32_part, 2u, gp, lp);

    ok = ok && (o->cl.SetKernelArg(o->k_gn32_merge, 0, sizeof(ocl_mem), &c->gn_part)  == OCL_SUCCESS);
    ok = ok && (o->cl.SetKernelArg(o->k_gn32_merge, 1, sizeof(ocl_mem), &c->gn_stats) == OCL_SUCCESS);
    size_t gm = 32u, lm = 32u;
    ok = ok && ocl_ndrange(c, o->k_gn32_merge, 1u, &gm, &lm);

    if (to_img2d && o->k_gn32_apply_img2d) {
        const uint32_t sh   = ocl_img2d_c4_x_shift(C4, W, o->max_img2d_w);
        const uint32_t mask = (1u << sh) - 1u;
        ocl_kernel k = o->k_gn32_apply_img2d;
        ok = ok && (o->cl.SetKernelArg(k,  0, sizeof(ocl_mem),  &x_f32)       == OCL_SUCCESS);
        ok = ok && (o->cl.SetKernelArg(k,  1, sizeof(ocl_mem),  &c->gn_stats) == OCL_SUCCESS);
        ok = ok && (o->cl.SetKernelArg(k,  2, sizeof(ocl_mem),  &gamma)       == OCL_SUCCESS);
        ok = ok && (o->cl.SetKernelArg(k,  3, sizeof(ocl_mem),  &beta)        == OCL_SUCCESS);
        ok = ok && (o->cl.SetKernelArg(k,  4, sizeof(ocl_mem),  &y_out)       == OCL_SUCCESS);
        ok = ok && (o->cl.SetKernelArg(k,  5, sizeof(ocl_uint), &C)           == OCL_SUCCESS);
        ok = ok && (o->cl.SetKernelArg(k,  6, sizeof(ocl_uint), &H)           == OCL_SUCCESS);
        ok = ok && (o->cl.SetKernelArg(k,  7, sizeof(ocl_uint), &W)           == OCL_SUCCESS);
        ok = ok && (o->cl.SetKernelArg(k,  8, sizeof(ocl_uint), &sh)          == OCL_SUCCESS);
        ok = ok && (o->cl.SetKernelArg(k,  9, sizeof(ocl_uint), &mask)        == OCL_SUCCESS);
        ok = ok && (o->cl.SetKernelArg(k, 10, sizeof(ocl_uint), &g_shift)     == OCL_SUCCESS);
        ok = ok && (o->cl.SetKernelArg(k, 11, sizeof(ocl_int),  &do_silu)     == OCL_SUCCESS);
        size_t g[3] = { ((size_t)W + 15u) & ~(size_t)15u, ((size_t)H + 3u) & ~(size_t)3u, C4 };
        size_t l[3] = { 16u, 4u, 1u };
        return ok && ocl_ndrange(c, k, 3u, g, l);
    }

    ok = ok && (o->cl.SetKernelArg(o->k_gn32_apply, 0, sizeof(ocl_mem),  &x_f32)       == OCL_SUCCESS);
    ok = ok && (o->cl.SetKernelArg(o->k_gn32_apply, 1, sizeof(ocl_mem),  &c->gn_stats) == OCL_SUCCESS);
    ok = ok && (o->cl.SetKernelArg(o->k_gn32_apply, 2, sizeof(ocl_mem),  &gamma)       == OCL_SUCCESS);
    ok = ok && (o->cl.SetKernelArg(o->k_gn32_apply, 3, sizeof(ocl_mem),  &beta)        == OCL_SUCCESS);
    ok = ok && (o->cl.SetKernelArg(o->k_gn32_apply, 4, sizeof(ocl_mem),  &y_out)       == OCL_SUCCESS);
    ok = ok && (o->cl.SetKernelArg(o->k_gn32_apply, 5, sizeof(ocl_uint), &C)           == OCL_SUCCESS);
    ok = ok && (o->cl.SetKernelArg(o->k_gn32_apply, 6, sizeof(ocl_uint), &sp)          == OCL_SUCCESS);
    ok = ok && (o->cl.SetKernelArg(o->k_gn32_apply, 7, sizeof(ocl_uint), &g_shift)     == OCL_SUCCESS);
    ok = ok && (o->cl.SetKernelArg(o->k_gn32_apply, 8, sizeof(ocl_int),  &do_silu)     == OCL_SUCCESS);
    size_t ga0 = 0u, la0 = 0u;
    q4_img_ocl_plan_lws_cu(o->max_cu, o->max_wg, o->wave_sz, sp, &ga0, &la0);
    size_t ga[2] = { ga0, C4 };
    size_t la[2] = { la0, 1u };
    return ok && ocl_ndrange(c, o->k_gn32_apply, 2u, ga, la);
}

static bool ocl_enq_conv(q4_img_vae_ocl_cache_t *c, const ocl_conv_w_t *cw,
                         ocl_mem x_in, bool x_is_img2d,
                         ocl_mem res_f32_opt, ocl_mem y_f32,
                         uint32_t H, uint32_t W) {
    ocl_vae_ctx_t *o = &c->o;
    const uint32_t ci4  = cw->c_in4, co4 = cw->c_out4;
    const uint32_t n_cb = (co4 + 7u) >> 3u;
    const int has_res   = (res_f32_opt != NULL) ? 1 : 0;
    ocl_mem res_arg     = has_res ? res_f32_opt : y_f32;
    bool ok = true;

    if (cw->k_h == 1u) {
        if (x_is_img2d || cw->w_f16 == NULL) return false;
        const uint32_t sp = H * W;
        ok = ok && (o->cl.SetKernelArg(o->k_conv1x1, 0, sizeof(ocl_mem),  &x_in)      == OCL_SUCCESS);
        ok = ok && (o->cl.SetKernelArg(o->k_conv1x1, 1, sizeof(ocl_mem),  &cw->w_f16) == OCL_SUCCESS);
        ok = ok && (o->cl.SetKernelArg(o->k_conv1x1, 2, sizeof(ocl_mem),  &cw->b_f32) == OCL_SUCCESS);
        ok = ok && (o->cl.SetKernelArg(o->k_conv1x1, 3, sizeof(ocl_mem),  &res_arg)   == OCL_SUCCESS);
        ok = ok && (o->cl.SetKernelArg(o->k_conv1x1, 4, sizeof(ocl_mem),  &y_f32)     == OCL_SUCCESS);
        ok = ok && (o->cl.SetKernelArg(o->k_conv1x1, 5, sizeof(ocl_uint), &ci4)       == OCL_SUCCESS);
        ok = ok && (o->cl.SetKernelArg(o->k_conv1x1, 6, sizeof(ocl_uint), &co4)       == OCL_SUCCESS);
        ok = ok && (o->cl.SetKernelArg(o->k_conv1x1, 7, sizeof(ocl_uint), &sp)        == OCL_SUCCESS);
        ok = ok && (o->cl.SetKernelArg(o->k_conv1x1, 8, sizeof(ocl_int),  &has_res)   == OCL_SUCCESS);
        size_t g[2] = { ((size_t)(sp + 63u) / 64u) * 16u, (size_t)n_cb * 8u };
        size_t l[2] = { 16u, 8u };
        return ok && ocl_ndrange(c, o->k_conv1x1, 2u, g, l);
    }

    if (cw->w_img != NULL && x_is_img2d && o->k_conv3x3_img2d_2x4 && o->k_conv3x3_img2d_1x4) {
        const uint32_t sh   = ocl_img2d_c4_x_shift(ci4, W, o->max_img2d_w);
        const uint32_t mask = (1u << sh) - 1u;
        const bool use_1x4  = (co4 == 1u);
        ocl_kernel k = use_1x4 ? o->k_conv3x3_img2d_1x4 : o->k_conv3x3_img2d_2x4;
        ok = ok && (o->cl.SetKernelArg(k,  0, sizeof(ocl_mem),  &x_in)      == OCL_SUCCESS);
        ok = ok && (o->cl.SetKernelArg(k,  1, sizeof(ocl_mem),  &cw->w_img) == OCL_SUCCESS);
        ok = ok && (o->cl.SetKernelArg(k,  2, sizeof(ocl_mem),  &cw->b_f32) == OCL_SUCCESS);
        ok = ok && (o->cl.SetKernelArg(k,  3, sizeof(ocl_mem),  &res_arg)   == OCL_SUCCESS);
        ok = ok && (o->cl.SetKernelArg(k,  4, sizeof(ocl_mem),  &y_f32)     == OCL_SUCCESS);
        ok = ok && (o->cl.SetKernelArg(k,  5, sizeof(ocl_uint), &ci4)       == OCL_SUCCESS);
        ok = ok && (o->cl.SetKernelArg(k,  6, sizeof(ocl_uint), &co4)       == OCL_SUCCESS);
        ok = ok && (o->cl.SetKernelArg(k,  7, sizeof(ocl_uint), &H)         == OCL_SUCCESS);
        ok = ok && (o->cl.SetKernelArg(k,  8, sizeof(ocl_uint), &W)         == OCL_SUCCESS);
        ok = ok && (o->cl.SetKernelArg(k,  9, sizeof(ocl_uint), &sh)        == OCL_SUCCESS);
        ok = ok && (o->cl.SetKernelArg(k, 10, sizeof(ocl_uint), &mask)      == OCL_SUCCESS);
        ok = ok && (o->cl.SetKernelArg(k, 11, sizeof(ocl_int),  &has_res)   == OCL_SUCCESS);
        size_t g[3] = {
            (((size_t)(W + 3u) / 4u) + 15u) & ~(size_t)15u,
            ((size_t)H + 3u) & ~(size_t)3u,
            use_1x4 ? (size_t)co4 : (size_t)((co4 + 1u) >> 1u)
        };
        size_t l[3] = { 16u, 4u, 1u };
        return ok && ocl_ndrange(c, k, 3u, g, l);
    }

    /* Fail closed: never pass CL_MEM_OBJECT_IMAGE2D handle to buffer-backed __global half4* kernels. */
    if (x_is_img2d) return false;

    if (cw->w_img != NULL && !x_is_img2d && o->k_conv3x3_bufx_wimg_2x4) {
        ocl_kernel k = o->k_conv3x3_bufx_wimg_2x4;
        ok = ok && (o->cl.SetKernelArg(k, 0, sizeof(ocl_mem),  &x_in)      == OCL_SUCCESS);
        ok = ok && (o->cl.SetKernelArg(k, 1, sizeof(ocl_mem),  &cw->w_img) == OCL_SUCCESS);
        ok = ok && (o->cl.SetKernelArg(k, 2, sizeof(ocl_mem),  &cw->b_f32) == OCL_SUCCESS);
        ok = ok && (o->cl.SetKernelArg(k, 3, sizeof(ocl_mem),  &res_arg)   == OCL_SUCCESS);
        ok = ok && (o->cl.SetKernelArg(k, 4, sizeof(ocl_mem),  &y_f32)     == OCL_SUCCESS);
        ok = ok && (o->cl.SetKernelArg(k, 5, sizeof(ocl_uint), &ci4)       == OCL_SUCCESS);
        ok = ok && (o->cl.SetKernelArg(k, 6, sizeof(ocl_uint), &co4)       == OCL_SUCCESS);
        ok = ok && (o->cl.SetKernelArg(k, 7, sizeof(ocl_uint), &H)         == OCL_SUCCESS);
        ok = ok && (o->cl.SetKernelArg(k, 8, sizeof(ocl_uint), &W)         == OCL_SUCCESS);
        ok = ok && (o->cl.SetKernelArg(k, 9, sizeof(ocl_int),  &has_res)   == OCL_SUCCESS);
        size_t g[3] = {
            (((size_t)(W + 3u) / 4u) + 15u) & ~(size_t)15u,
            ((size_t)H + 3u) & ~(size_t)3u,
            (size_t)((co4 + 1u) >> 1u)
        };
        size_t l[3] = { 16u, 4u, 1u };
        return ok && ocl_ndrange(c, k, 3u, g, l);
    }

    if (W >= 32u && co4 == 1u && o->k_conv3x3_w32_co1 && cw->w_f16 != NULL) {
        ocl_kernel k3 = o->k_conv3x3_w32_co1;
        ok = ok && (o->cl.SetKernelArg(k3, 0, sizeof(ocl_mem),  &x_in)      == OCL_SUCCESS);
        ok = ok && (o->cl.SetKernelArg(k3, 1, sizeof(ocl_mem),  &cw->w_f16) == OCL_SUCCESS);
        ok = ok && (o->cl.SetKernelArg(k3, 2, sizeof(ocl_mem),  &cw->b_f32) == OCL_SUCCESS);
        ok = ok && (o->cl.SetKernelArg(k3, 3, sizeof(ocl_mem),  &res_arg)   == OCL_SUCCESS);
        ok = ok && (o->cl.SetKernelArg(k3, 4, sizeof(ocl_mem),  &y_f32)     == OCL_SUCCESS);
        ok = ok && (o->cl.SetKernelArg(k3, 5, sizeof(ocl_uint), &ci4)       == OCL_SUCCESS);
        ok = ok && (o->cl.SetKernelArg(k3, 6, sizeof(ocl_uint), &co4)       == OCL_SUCCESS);
        ok = ok && (o->cl.SetKernelArg(k3, 7, sizeof(ocl_uint), &H)         == OCL_SUCCESS);
        ok = ok && (o->cl.SetKernelArg(k3, 8, sizeof(ocl_uint), &W)         == OCL_SUCCESS);
        ok = ok && (o->cl.SetKernelArg(k3, 9, sizeof(ocl_int),  &has_res)   == OCL_SUCCESS);
        size_t g[2] = { (((size_t)(W + 3u) / 4u) + 15u) & ~(size_t)15u, ((size_t)H + 3u) & ~(size_t)3u };
        size_t l[2] = { 16u, 4u };
        return ok && ocl_ndrange(c, k3, 2u, g, l);
    }

    if (cw->w_f16 == NULL) return false;
    ok = ok && (o->cl.SetKernelArg(o->k_conv3x3, 0, sizeof(ocl_mem),  &x_in)      == OCL_SUCCESS);
    ok = ok && (o->cl.SetKernelArg(o->k_conv3x3, 1, sizeof(ocl_mem),  &cw->w_f16) == OCL_SUCCESS);
    ok = ok && (o->cl.SetKernelArg(o->k_conv3x3, 2, sizeof(ocl_mem),  &cw->b_f32) == OCL_SUCCESS);
    ok = ok && (o->cl.SetKernelArg(o->k_conv3x3, 3, sizeof(ocl_mem),  &res_arg)   == OCL_SUCCESS);
    ok = ok && (o->cl.SetKernelArg(o->k_conv3x3, 4, sizeof(ocl_mem),  &y_f32)     == OCL_SUCCESS);
    ok = ok && (o->cl.SetKernelArg(o->k_conv3x3, 5, sizeof(ocl_uint), &ci4)       == OCL_SUCCESS);
    ok = ok && (o->cl.SetKernelArg(o->k_conv3x3, 6, sizeof(ocl_uint), &co4)       == OCL_SUCCESS);
    ok = ok && (o->cl.SetKernelArg(o->k_conv3x3, 7, sizeof(ocl_uint), &H)         == OCL_SUCCESS);
    ok = ok && (o->cl.SetKernelArg(o->k_conv3x3, 8, sizeof(ocl_uint), &W)         == OCL_SUCCESS);
    ok = ok && (o->cl.SetKernelArg(o->k_conv3x3, 9, sizeof(ocl_int),  &has_res)   == OCL_SUCCESS);
    size_t g[3] = { ((size_t)(W + 15u) / 16u) * 16u, ((size_t)(H + 3u) / 4u) * 8u, (size_t)n_cb };
    size_t l[3] = { 16u, 8u, 1u };
    return ok && ocl_ndrange(c, o->k_conv3x3, 3u, g, l);
}

static bool ocl_enq_upsample2x(q4_img_vae_ocl_cache_t *c, const ocl_conv_w_t *conv,
                               ocl_mem x_f32, ocl_mem tmp_f16, ocl_mem y_f32,
                               uint32_t C, uint32_t H, uint32_t W, bool use_fused_up2x) {
    ocl_vae_ctx_t *o = &c->o;
    const uint32_t ci4 = conv->c_in4;
    const uint32_t co4 = conv->c_out4;

    if (use_fused_up2x) {
        ocl_kernel k = NULL;
        ocl_mem    w_arg = NULL;
        if (conv->w_img != NULL && o->k_up2x_conv3x3_img2d != NULL) {
            k     = o->k_up2x_conv3x3_img2d;
            w_arg = conv->w_img;
        } else if (conv->w_f16 != NULL && o->k_up2x_conv3x3_buf != NULL) {
            k     = o->k_up2x_conv3x3_buf;
            w_arg = conv->w_f16;
        }
        if (k && w_arg) {
            bool ok = true;
            ok = ok && (o->cl.SetKernelArg(k, 0, sizeof(ocl_mem),  &x_f32)       == OCL_SUCCESS);
            ok = ok && (o->cl.SetKernelArg(k, 1, sizeof(ocl_mem),  &w_arg)       == OCL_SUCCESS);
            ok = ok && (o->cl.SetKernelArg(k, 2, sizeof(ocl_mem),  &conv->b_f32) == OCL_SUCCESS);
            ok = ok && (o->cl.SetKernelArg(k, 3, sizeof(ocl_mem),  &y_f32)       == OCL_SUCCESS);
            ok = ok && (o->cl.SetKernelArg(k, 4, sizeof(ocl_uint), &ci4)         == OCL_SUCCESS);
            ok = ok && (o->cl.SetKernelArg(k, 5, sizeof(ocl_uint), &co4)         == OCL_SUCCESS);
            ok = ok && (o->cl.SetKernelArg(k, 6, sizeof(ocl_uint), &H)           == OCL_SUCCESS);
            ok = ok && (o->cl.SetKernelArg(k, 7, sizeof(ocl_uint), &W)           == OCL_SUCCESS);
            size_t g[3] = { ((size_t)W + 15u) & ~(size_t)15u, ((size_t)H + 3u) & ~(size_t)3u, co4 };
            size_t l[3] = { 16u, 4u, 1u };
            return ok && ocl_ndrange(c, k, 3u, g, l);
        }
    }

    const uint32_t C4 = C >> 2u, H2 = H * 2u, W2 = W * 2u;
    bool ok = true;
    ok = ok && (o->cl.SetKernelArg(o->k_up2x, 0, sizeof(ocl_mem),  &x_f32)   == OCL_SUCCESS);
    ok = ok && (o->cl.SetKernelArg(o->k_up2x, 1, sizeof(ocl_mem),  &tmp_f16) == OCL_SUCCESS);
    ok = ok && (o->cl.SetKernelArg(o->k_up2x, 2, sizeof(ocl_uint), &C4)      == OCL_SUCCESS);
    ok = ok && (o->cl.SetKernelArg(o->k_up2x, 3, sizeof(ocl_uint), &H)       == OCL_SUCCESS);
    ok = ok && (o->cl.SetKernelArg(o->k_up2x, 4, sizeof(ocl_uint), &W)       == OCL_SUCCESS);
    size_t g[3] = { ((size_t)W2 + 15u) & ~(size_t)15u, ((size_t)H2 + 3u) & ~(size_t)3u, C4 };
    size_t l[3] = { 16u, 4u, 1u };
    ok = ok && ocl_ndrange(c, o->k_up2x, 3u, g, l);
    if (ok) ok = ocl_enq_conv(c, conv, tmp_f16, false, NULL, y_f32, H2, W2);
    return ok;
}

static bool ocl_run_resnet_reused(q4_img_vae_ocl_cache_t *c, const ocl_resnet_w_t *r,
                                  ocl_mem x_f32, ocl_mem y_f32,
                                  ocl_mem tmp_f32, ocl_mem tmp_f16, ocl_mem tmp_img,
                                  bool use_img2d_act, uint32_t H, uint32_t W) {
    const uint32_t sp    = H * W;
    const bool     is_gn = (r->norm1_b != NULL);
    const ocl_mem  act_t = use_img2d_act ? tmp_img : tmp_f16;
    bool ok = true;

    if (is_gn) ok = ocl_enq_flux2_gn32(c, x_f32, r->norm1_g, r->norm1_b, act_t, use_img2d_act, r->c_in, H, W, 1);
    else       ok = ocl_enq_wan_rms(c, x_f32, r->norm1_g, act_t, use_img2d_act, r->c_in, H, W, 1);

    if (ok) ok = ocl_enq_conv(c, &r->conv1, act_t, use_img2d_act, NULL, tmp_f32, H, W);
    if (ok) {
        if (is_gn) ok = ocl_enq_flux2_gn32(c, tmp_f32, r->norm2_g, r->norm2_b, act_t, use_img2d_act, r->c_out, H, W, 1);
        else       ok = ocl_enq_wan_rms(c, tmp_f32, r->norm2_g, act_t, use_img2d_act, r->c_out, H, W, 1);
    }
    if (ok && r->has_shortcut) {
        /* Zero-alloc shortcut: y_f32 is dead until conv2 writes it (in-order queue) and
         * has capacity >= 2x sizeof(half) * c_in * sp -> alias y_f32 as x_h16 scratch! */
        ok = ocl_enq_f32_to_f16(c, x_f32, y_f32, (r->c_in >> 2u) * sp);
        if (ok) ok = ocl_enq_conv(c, &r->shortcut, y_f32, false, NULL, tmp_f32, H, W);
    }
    if (ok) ok = ocl_enq_conv(c, &r->conv2, act_t, use_img2d_act, r->has_shortcut ? tmp_f32 : x_f32, y_f32, H, W);
    return ok;
}

static bool ocl_run_mid_attn(q4_img_vae_ocl_cache_t *c,
                             ocl_mem norm_g, ocl_mem norm_b_opt,
                             const ocl_conv_w_t *qkv_w, const ocl_conv_w_t *proj_w,
                             ocl_mem x_f32, ocl_mem y_f32, ocl_mem tmp_f16,
                             ocl_mem qkv_nc4, ocl_mem qkv_row,
                             uint32_t C, uint32_t H, uint32_t W) {
    ocl_vae_ctx_t *o = &c->o;
    const uint32_t C4 = C >> 2u, S = H * W, N_c4 = 3u * C4;
    bool ok = true;
    if (norm_b_opt) ok = ocl_enq_flux2_gn32(c, x_f32, norm_g, norm_b_opt, tmp_f16, false, C, H, W, 0);
    else            ok = ocl_enq_wan_rms(c, x_f32, norm_g, tmp_f16, false, C, H, W, 0);
    if (ok) ok = ocl_enq_conv(c, qkv_w, tmp_f16, false, NULL, qkv_nc4, H, W);
    if (ok) {
        ok = ok && (o->cl.SetKernelArg(o->k_qkv_row, 0, sizeof(ocl_mem),  &qkv_nc4) == OCL_SUCCESS);
        ok = ok && (o->cl.SetKernelArg(o->k_qkv_row, 1, sizeof(ocl_mem),  &qkv_row) == OCL_SUCCESS);
        ok = ok && (o->cl.SetKernelArg(o->k_qkv_row, 2, sizeof(ocl_uint), &N_c4)    == OCL_SUCCESS);
        ok = ok && (o->cl.SetKernelArg(o->k_qkv_row, 3, sizeof(ocl_uint), &S)       == OCL_SUCCESS);
        size_t g0 = 0u, l0 = 0u;
        q4_img_ocl_plan_lws_cu(o->max_cu, o->max_wg, o->wave_sz, S, &g0, &l0);
        size_t g[2] = { g0, N_c4 };
        size_t l[2] = { l0, 1u };
        ok = ok && ocl_ndrange(c, o->k_qkv_row, 2u, g, l);
    }
    if (ok) {
        const float sc = 1.0f / sqrtf((float)C);
        ok = ok && (o->cl.SetKernelArg(o->k_mid_attn, 0, sizeof(ocl_mem),  &qkv_row) == OCL_SUCCESS);
        ok = ok && (o->cl.SetKernelArg(o->k_mid_attn, 1, sizeof(ocl_mem),  &tmp_f16) == OCL_SUCCESS);
        ok = ok && (o->cl.SetKernelArg(o->k_mid_attn, 2, sizeof(ocl_uint), &S)       == OCL_SUCCESS);
        ok = ok && (o->cl.SetKernelArg(o->k_mid_attn, 3, sizeof(ocl_uint), &C4)      == OCL_SUCCESS);
        ok = ok && (o->cl.SetKernelArg(o->k_mid_attn, 4, sizeof(float),    &sc)      == OCL_SUCCESS);
        size_t g = (size_t)((S + 1u) / 2u) * 64u, l = 64u;
        ok = ok && ocl_ndrange(c, o->k_mid_attn, 1u, &g, &l);
    }
    if (ok) ok = ocl_enq_conv(c, proj_w, tmp_f16, false, x_f32, y_f32, H, W);
    return ok;
}

static bool ocl_audit_output_f32(const float *buf, size_t n, const char *tag) {
    size_t nan_cnt = 0u, nz_cnt = 0u;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(buf[i])) nan_cnt++;
        else if (buf[i] != 0.0f) nz_cnt++;
    }
    if (nan_cnt > 0u || nz_cnt == 0u) {
        fprintf(stderr, "[q4-img] %s OpenCL v10 fail-closed audit failed (nan=%zu nz=%zu/%zu); falling back\n",
                tag, nan_cnt, nz_cnt, n);
        return false;
    }
    return true;
}

static void ocl_prof_mark(q4_img_vae_ocl_cache_t *c, const char *stage, uint64_t *t_last) {
    if (!c->o.prof_on || c->rec_capturing) return;
    (void)c->o.cl.Finish(c->o.q);
    uint64_t now = q4_img_now_ns();
    fprintf(stderr, "[q4-ocl-prof] %-10s %.2f ms\n", stage, (double)(now - *t_last) * 1e-6);
    *t_last = now;
}

static bool ocl_rec_key_eq(const ocl_rec_key_t *a, const ocl_rec_key_t *b) {
    return (a->arch == b->arch &&
            a->h_dim == b->h_dim &&
            a->w_dim == b->w_dim &&
            a->flag0 == b->flag0 &&
            a->clamp == b->clamp &&
            a->use_img2d_act == b->use_img2d_act &&
            a->use_fused_up2x == b->use_fused_up2x);
}

static bool ocl_replay_recordings(q4_img_vae_ocl_cache_t *c) {
    ocl_vae_ctx_t *o = &c->o;
    if (!c->rec_valid || c->n_recs == 0u || !o->cl.EnqueueRecordingQCOM) return false;
    for (uint32_t i = 0u; i < c->n_recs; i++) {
        if (o->cl.EnqueueRecordingQCOM(o->q, c->recs[i],
                                       0u, NULL, 0u, NULL, 0u, NULL, 0u, NULL,
                                       0u, NULL, NULL) != OCL_SUCCESS) {
            return false;
        }
    }
    return true;
}

/* =========================================================================
 * 1. AutoencoderKLQwenImage (WanVAE) OpenCL v10 GPU Decoder (Cached & Direct)
 * ========================================================================= */

static bool wan_vae_enqueue_graph(q4_img_vae_ocl_cache_t *c,
                                  uint32_t h_lat,
                                  uint32_t w_lat,
                                  bool divide_by_scaling_factor,
                                  bool clamp_neg1_pos1,
                                  bool use_img2d_act,
                                  bool use_fused_up2x,
                                  uint64_t *t_prof) {
    ocl_vae_ctx_t *o = &c->o;
    const ocl_wan_weights_t *w = &c->wan;
    ocl_mem cur = c->scr_cur, nxt = c->scr_nxt;
    ocl_mem tmp_f32 = c->scr_tmp_f32, tmp_f16 = c->scr_tmp_f16, tmp_img = c->scr_tmp_img;
    const uint32_t sp0 = h_lat * w_lat;
    uint32_t H = h_lat, W = w_lat;
    const float inv_s = divide_by_scaling_factor ? (1.0f / Q4_WAN_VAE_SCALING_FACTOR) : 1.0f;

    bool ok = ocl_enq_in_pack(c, c->scr_d_in, tmp_f16, 4u, sp0, inv_s);
    if (ok) ok = ocl_enq_conv(c, &w->post_q, tmp_f16, false, NULL, nxt, H, W);
    if (ok) {
        if (use_img2d_act) ok = ocl_enq_f32_to_img2d(c, nxt, tmp_img, 4u, H, W);
        else               ok = ocl_enq_f32_to_f16(c, nxt, tmp_f16, 4u * sp0);
    }
    if (ok) ok = ocl_enq_conv(c, &w->conv_in, use_img2d_act ? tmp_img : tmp_f16, use_img2d_act, NULL, cur, H, W);

    /* mid_block */
    if (ok) { ok = ocl_run_resnet_reused(c, &w->mid_r0, cur, nxt, tmp_f32, tmp_f16, tmp_img, use_img2d_act, H, W); ocl_mem s = cur; cur = nxt; nxt = s; }
    if (ok) { ok = ocl_run_mid_attn(c, w->mid_norm_g, NULL, &w->mid_qkv, &w->mid_proj, cur, nxt, tmp_f16, tmp_f32, nxt, 384u, H, W); ocl_mem s = cur; cur = nxt; nxt = s; }
    if (ok) { ok = ocl_run_resnet_reused(c, &w->mid_r1, cur, nxt, tmp_f32, tmp_f16, tmp_img, use_img2d_act, H, W); ocl_mem s = cur; cur = nxt; nxt = s; }
    ocl_prof_mark(c, "mid", t_prof);

    /* up_blocks.0 */
    for (int i = 0; i < 3 && ok; i++) {
        ok = ocl_run_resnet_reused(c, &w->up0_r[i], cur, nxt, tmp_f32, tmp_f16, tmp_img, use_img2d_act, H, W);
        ocl_mem s = cur; cur = nxt; nxt = s;
    }
    if (ok) { ok = ocl_enq_upsample2x(c, &w->up0_rs, cur, tmp_f16, nxt, 384u, H, W, use_fused_up2x); ocl_mem s = cur; cur = nxt; nxt = s; H *= 2u; W *= 2u; }
    ocl_prof_mark(c, "up0", t_prof);

    /* up_blocks.1 */
    for (int i = 0; i < 3 && ok; i++) {
        ok = ocl_run_resnet_reused(c, &w->up1_r[i], cur, nxt, tmp_f32, tmp_f16, tmp_img, use_img2d_act, H, W);
        ocl_mem s = cur; cur = nxt; nxt = s;
    }
    if (ok) { ok = ocl_enq_upsample2x(c, &w->up1_rs, cur, tmp_f16, nxt, 384u, H, W, use_fused_up2x); ocl_mem s = cur; cur = nxt; nxt = s; H *= 2u; W *= 2u; }
    ocl_prof_mark(c, "up1", t_prof);
    if (ok && !c->rec_capturing && (size_t)H * W >= 256u * 256u) (void)o->cl.Flush(o->q);

    /* up_blocks.2 */
    for (int i = 0; i < 3 && ok; i++) {
        ok = ocl_run_resnet_reused(c, &w->up2_r[i], cur, nxt, tmp_f32, tmp_f16, tmp_img, use_img2d_act, H, W);
        ocl_mem s = cur; cur = nxt; nxt = s;
    }
    if (ok) { ok = ocl_enq_upsample2x(c, &w->up2_rs, cur, tmp_f16, nxt, 192u, H, W, use_fused_up2x); ocl_mem s = cur; cur = nxt; nxt = s; H *= 2u; W *= 2u; }
    ocl_prof_mark(c, "up2", t_prof);

    /* up_blocks.3 + norm_out + conv_out -> NCHW [4, H, W] into scr_d_out */
    for (int i = 0; i < 3 && ok; i++) {
        ok = ocl_run_resnet_reused(c, &w->up3_r[i], cur, nxt, tmp_f32, tmp_f16, tmp_img, use_img2d_act, H, W);
        ocl_mem s = cur; cur = nxt; nxt = s;
    }
    ocl_prof_mark(c, "up3", t_prof);

    if (ok) {
        const uint32_t sp3 = H * W;
        const uint32_t out_ch = 4u;
        const int do_clamp = clamp_neg1_pos1 ? 1 : 0;
        const ocl_mem act_t = use_img2d_act ? tmp_img : tmp_f16;
        ok = ocl_enq_wan_rms(c, cur, w->norm_out_g, act_t, use_img2d_act, 96u, H, W, 1);
        if (ok) ok = ocl_enq_conv(c, &w->conv_out, act_t, use_img2d_act, NULL, nxt, H, W);
        if (ok) {
            ok = ok && (o->cl.SetKernelArg(o->k_out_nchw, 0, sizeof(ocl_mem),  &nxt)          == OCL_SUCCESS);
            ok = ok && (o->cl.SetKernelArg(o->k_out_nchw, 1, sizeof(ocl_mem),  &c->scr_d_out) == OCL_SUCCESS);
            ok = ok && (o->cl.SetKernelArg(o->k_out_nchw, 2, sizeof(ocl_uint), &sp3)          == OCL_SUCCESS);
            ok = ok && (o->cl.SetKernelArg(o->k_out_nchw, 3, sizeof(ocl_uint), &out_ch)       == OCL_SUCCESS);
            ok = ok && (o->cl.SetKernelArg(o->k_out_nchw, 4, sizeof(ocl_int),  &do_clamp)     == OCL_SUCCESS);
            size_t g = 0u, l = 0u;
            q4_img_ocl_plan_lws_cu(o->max_cu, o->max_wg, o->wave_sz, sp3, &g, &l);
            ok = ok && ocl_ndrange(c, o->k_out_nchw, 1u, &g, &l);
        }
    }
    return ok;
}

static int wan_vae_decode_ocl_locked(q4_img_vae_ocl_cache_t *c,
                                     bool warm_hit,
                                     uint64_t t_init0,
                                     const float *latents_chw,
                                     uint32_t h_lat,
                                     uint32_t w_lat,
                                     bool divide_by_scaling_factor,
                                     bool clamp_neg1_pos1,
                                     float *out_rgba_f32,
                                     q4_img_vae_timing_t *out_timing,
                                     bool log_banner) {
    ocl_vae_ctx_t *o = &c->o;
    const uint64_t t_run0 = q4_img_now_ns();
    if (out_timing && log_banner) out_timing->other_ms += (double)(t_run0 - t_init0) * 1e-6;
    uint64_t t_prof = t_run0;

    const size_t sp0           = (size_t)h_lat * (size_t)w_lat;
    const size_t sp_out        = sp0 * 64u;
    const size_t max_f32_bytes = 6144u * sp0 * sizeof(float);
    const size_t in_bytes      = 16u * sp0 * sizeof(float);
    const size_t out_bytes     = 4u * sp_out * sizeof(float);
    const bool use_fused_up2x  = o->has_fused_up2x;

    /* Compute required 2D activation image dimensions across all WanVAE 3x3 conv stages */
    size_t req_img_w = 0u, req_img_h = 0u;
    bool use_img2d_act = o->has_img2d;
    if (use_img2d_act) {
        const uint32_t c4s[4] = { 96u, 96u, 48u, 24u };
        const uint32_t hs[4]  = { h_lat, h_lat * 2u, h_lat * 4u, h_lat * 8u };
        const uint32_t ws[4]  = { w_lat, w_lat * 2u, w_lat * 4u, w_lat * 8u };
        for (int i = 0; i < 4; i++) {
            if (ws[i] > o->max_img2d_w) { use_img2d_act = false; break; }
            uint32_t iw = 0u, ih = 0u;
            ocl_img2d_dims_for_tensor(c4s[i], hs[i], ws[i], o->max_img2d_w, &iw, &ih);
            if (iw > o->max_img2d_w || ih > o->max_img2d_h) { use_img2d_act = false; break; }
            if (iw > req_img_w) req_img_w = iw;
            if (ih > req_img_h) req_img_h = ih;
        }
    }
    if (!use_img2d_act) { req_img_w = 0u; req_img_h = 0u; }

    /* When image2d_t + fused up2x are active, tmp_f16 only serves post_q & mid_attn (384*sp0)! */
    const size_t max_f16_bytes = (use_img2d_act && use_fused_up2x)
                               ? (384u * sp0 * sizeof(uint16_t))
                               : (12288u * sp0 * sizeof(uint16_t));
    const uint64_t img_bytes   = (uint64_t)req_img_w * (uint64_t)req_img_h * 8ULL;
    uint64_t wan_single_b      = (uint64_t)max_f32_bytes;
    if ((uint64_t)max_f16_bytes > wan_single_b) wan_single_b = (uint64_t)max_f16_bytes;
    if (img_bytes > wan_single_b)               wan_single_b = img_bytes;
    const uint64_t wan_total_b = 3ULL * (uint64_t)max_f32_bytes + (uint64_t)max_f16_bytes +
                                 img_bytes + (uint64_t)in_bytes + (uint64_t)out_bytes;
    if (!q4_img_ocl_alloc_within_limits(wan_single_b, wan_total_b,
                                        o->max_mem_alloc_bytes, o->global_mem_bytes)) {
        if (log_banner) {
            fprintf(stderr,
                    "[q4-img] WanVAE OpenCL pre-check: single=%.0f MiB total=%.0f MiB exceeds device limit "
                    "(max_alloc=%.0f MiB, global=%.0f MiB); requesting tiled/fallback decode\n",
                    (double)wan_single_b / (1024.0 * 1024.0),
                    (double)wan_total_b / (1024.0 * 1024.0),
                    (double)o->max_mem_alloc_bytes / (1024.0 * 1024.0),
                    (double)o->global_mem_bytes / (1024.0 * 1024.0));
        }
        return Q4_IMG_ERR_OOM;
    }

    const bool alloc_ok = ocl_cache_ensure_scratch(c, max_f32_bytes, max_f16_bytes,
                                                   req_img_w, req_img_h, in_bytes, out_bytes);
    bool ok = alloc_ok;
    bool used_rec = false;

    if (ok) {
        if (o->cl.EnqueueWriteBuffer) {
            ok = (o->cl.EnqueueWriteBuffer(o->q, c->scr_d_in, OCL_FALSE, 0u, in_bytes,
                                           latents_chw, 0u, NULL, NULL) == OCL_SUCCESS);
        } else {
            /* Ultra-rare fallback if EnqueueWriteBuffer missing: recreate d_in with COPY_HOST_PTR */
            ocl_cache_clear_recordings(c);
            o->cl.ReleaseMemObject(c->scr_d_in);
            ocl_int e = OCL_SUCCESS;
            c->scr_d_in = ocl_create_buf_opt(o, OCL_MEM_READ_ONLY | OCL_MEM_COPY_HOST_PTR,
                                             in_bytes, (void *)latents_chw, &e);
            ok = (c->scr_d_in != NULL && e == OCL_SUCCESS);
        }

        if (ok) {
            const ocl_rec_key_t want_key = {
                (uint32_t)Q4_IMG_ARCH_VAE_QWEN_WAN, h_lat, w_lat,
                divide_by_scaling_factor, clamp_neg1_pos1, use_img2d_act, use_fused_up2x
            };
            bool ran = false;
            if (!o->prof_on && o->has_recordable) {
                if (!c->rec_valid || !ocl_rec_key_eq(&c->rec_key, &want_key)) {
                    ocl_cache_clear_recordings(c);
                    c->rec_capturing = true;
                    bool rok = wan_vae_enqueue_graph(c, h_lat, w_lat, divide_by_scaling_factor,
                                                     clamp_neg1_pos1, use_img2d_act, use_fused_up2x, &t_prof);
                    c->rec_capturing = false;
                    const bool end_ok = ocl_cache_end_open_recording(c);
                    if (rok && end_ok && c->n_recs > 0u) {
                        c->rec_valid = true;
                        c->rec_key   = want_key;
                    } else {
                        rok = false;
                    }
                    if (!rok) {
                        ocl_cache_clear_recordings(c);
                        o->has_recordable = false;
                    }
                }
                if (c->rec_valid) {
                    if (ocl_replay_recordings(c)) {
                        ran      = true;
                        used_rec = true;
                    } else {
                        ocl_cache_clear_recordings(c);
                        o->has_recordable = false;
                    }
                }
            }
            if (!ran) {
                ok = wan_vae_enqueue_graph(c, h_lat, w_lat, divide_by_scaling_factor,
                                           clamp_neg1_pos1, use_img2d_act, use_fused_up2x, &t_prof);
            }
        }

        /* Blocking readback on in-order queue: ZERO redundant clFinish needed before read! */
        if (ok) {
            ok = (o->cl.EnqueueReadBuffer(o->q, c->scr_d_out, OCL_TRUE, 0u, out_bytes,
                                          out_rgba_f32, 0u, NULL, NULL) == OCL_SUCCESS);
        }
        if (!ok) {
            (void)o->cl.Finish(o->q);
        }
        ocl_prof_mark(c, "head", &t_prof);
        if (ok) ok = ocl_audit_output_f32(out_rgba_f32, 4u * sp_out, "WanVAE");
    }

    const double gpu_ms = (double)(q4_img_now_ns() - t_run0) * 1e-6;
    if (out_timing) out_timing->gemm_ms += gpu_ms;
    if (log_banner) {
        if (ok) {
            fprintf(stderr,
                    "[q4-img] WanVAE OpenCL v10 GPU decode ok (%ux%u, img2d=%d, fup2x=%d, rec=%d, bin=%s, wcache=%s, init=%.1f ms, gpu=%.1f ms)\n",
                    w_lat * 8u, h_lat * 8u, use_img2d_act ? 1 : 0, use_fused_up2x ? 1 : 0, used_rec ? 1 : 0,
                    o->cache_hit ? "hit" : "miss", warm_hit ? "hit" : "cold",
                    (double)(t_run0 - t_init0) * 1e-6, gpu_ms);
        } else if (alloc_ok) {
            fprintf(stderr, "[q4-img] WanVAE OpenCL v10 GPU decode failed; falling back to Hexagon/CPU\n");
        }
    }

    if (ok) return Q4_IMG_OK;
    return alloc_ok ? Q4_IMG_ERR_DSP : Q4_IMG_ERR_OOM;
}

typedef struct wan_ocl_tile_ctx {
    q4_img_vae_ocl_cache_t *c;
    bool                    warm_hit;
    uint64_t                t_init0;
    bool                    divide_by_scaling_factor;
    bool                    clamp_neg1_pos1;
    q4_img_vae_timing_t    *out_timing;
} wan_ocl_tile_ctx_t;

static int wan_ocl_tile_cb(const float *tile_lat,
                           uint32_t c_ch,
                           uint32_t th,
                           uint32_t tw,
                           float *tile_rgba_chw,
                           void *user) {
    (void)c_ch;
    wan_ocl_tile_ctx_t *ctx = (wan_ocl_tile_ctx_t *)user;
    return wan_vae_decode_ocl_locked(ctx->c, ctx->warm_hit, ctx->t_init0,
                                     tile_lat, th, tw,
                                     ctx->divide_by_scaling_factor,
                                     ctx->clamp_neg1_pos1,
                                     tile_rgba_chw, ctx->out_timing, false);
}

int q4_img_wan_vae_decode_ocl_cached(q4_img_vae_ocl_cache_t *cache,
                                     const q4_img_file_t *vae_file,
                                     const float *latents_chw,
                                     uint32_t h_lat,
                                     uint32_t w_lat,
                                     bool divide_by_scaling_factor,
                                     bool clamp_neg1_pos1,
                                     float *out_rgba_f32,
                                     q4_img_vae_timing_t *out_timing) {
    if (out_timing) memset(out_timing, 0, sizeof(*out_timing));
    if (!vae_file || !latents_chw || !out_rgba_f32 || h_lat == 0u || w_lat == 0u ||
        vae_file->hdr.arch_id != (uint32_t)Q4_IMG_ARCH_VAE_QWEN_WAN ||
        vae_file->tensor_count < 146u) {
        return Q4_IMG_ERR_ARG;
    }

    const uint64_t t_init0 = q4_img_now_ns();
    q4_img_vae_ocl_cache_t *c = cache;
    bool owned_cache = false;
    if (!c) {
        c = q4_img_vae_ocl_cache_create();
        if (!c) return Q4_IMG_ERR_OOM;
        owned_cache = true;
    }

    pthread_mutex_lock(&c->mu);
    const bool warm_hit = ocl_cache_matches_file(c, vae_file);
    if (!ocl_cache_ensure_loaded(c, vae_file)) {
        pthread_mutex_unlock(&c->mu);
        if (owned_cache) q4_img_vae_ocl_cache_destroy(c);
        return Q4_IMG_ERR_DSP;
    }

    ocl_set_perf_hint(&c->o, OCL_PERF_HINT_HIGH_QCOM);

    const size_t   sp0          = (size_t)h_lat * (size_t)w_lat;
    const uint64_t est_act_b    = 4ULL * 6144ULL * (uint64_t)sp0 * sizeof(float);
    const uint64_t avail_b      = q4_img_mem_available_bytes();
    const bool     prefer_tiled = ((h_lat > 64u || w_lat > 64u) &&
                                   avail_b > 0ULL &&
                                   avail_b < est_act_b + (512ULL * 1024ULL * 1024ULL));

    int rc = Q4_IMG_ERR_OOM;
    if (!prefer_tiled) {
        rc = wan_vae_decode_ocl_locked(c, warm_hit, t_init0, latents_chw, h_lat, w_lat,
                                       divide_by_scaling_factor, clamp_neg1_pos1,
                                       out_rgba_f32, out_timing, true);
    }
    if ((prefer_tiled || rc == Q4_IMG_ERR_OOM) && (h_lat > 32u || w_lat > 32u)) {
        const uint32_t tile_px = (h_lat > 64u || w_lat > 64u) ? 512u : 256u;
        const uint32_t ov_px   = (tile_px >= 512u) ? 64u : 32u;
        q4_img_vae_tile_params_t tp = { tile_px, ov_px, 8u };
        wan_ocl_tile_ctx_t tctx = {
            c, warm_hit, t_init0, divide_by_scaling_factor, clamp_neg1_pos1, out_timing
        };
        if (out_timing) out_timing->other_ms = (double)(q4_img_now_ns() - t_init0) * 1e-6;
        rc = q4_img_vae_decode_tiled_rgba(latents_chw, 16u, h_lat, w_lat, &tp,
                                          wan_ocl_tile_cb, &tctx, out_rgba_f32);
        if (rc == Q4_IMG_OK) {
            fprintf(stderr, "[q4-img] WanVAE OpenCL v10 tiled RGBA decode ok (%ux%u, tile=%u, ov=%u, gpu=%.1f ms)\n",
                    w_lat * 8u, h_lat * 8u, tile_px, ov_px, out_timing ? out_timing->gemm_ms : 0.0);
        }
    }

    /* Release GPU high-clock perf hint immediately after Stage-3 VAE */
    ocl_set_perf_hint(&c->o, OCL_PERF_HINT_NORMAL_QCOM);

    pthread_mutex_unlock(&c->mu);
    if (owned_cache) q4_img_vae_ocl_cache_destroy(c);
    return (rc == Q4_IMG_OK) ? Q4_IMG_OK : Q4_IMG_ERR_DSP;
}

int q4_img_wan_vae_decode_ocl_f32(const q4_img_file_t *vae_file,
                                  const float *latents_chw,
                                  uint32_t h_lat,
                                  uint32_t w_lat,
                                  bool divide_by_scaling_factor,
                                  bool clamp_neg1_pos1,
                                  float *out_rgba_f32,
                                  q4_img_vae_timing_t *out_timing) {
    return q4_img_wan_vae_decode_ocl_cached(NULL, vae_file, latents_chw, h_lat, w_lat,
                                            divide_by_scaling_factor, clamp_neg1_pos1,
                                            out_rgba_f32, out_timing);
}

/* =========================================================================
 * 2. AutoencoderKLFlux2 / FLUX.2-small-decoder OpenCL v10 GPU Decoder
 * ========================================================================= */

static bool flux2_vae_enqueue_graph(q4_img_vae_ocl_cache_t *c,
                                    uint32_t H0,
                                    uint32_t W0,
                                    bool clamp_neg1_pos1,
                                    bool use_img2d_act,
                                    bool use_fused_up2x,
                                    uint64_t *t_prof) {
    ocl_vae_ctx_t *o = &c->o;
    const ocl_flux2_weights_t *w = &c->flux2;
    const q4_img_flux2_vae_layout_t *L = &w->L;
    const uint32_t C0 = L->c_stage[0], C1 = L->c_stage[1];
    const uint32_t C2 = L->c_stage[2], C3 = L->c_stage[3];
    const uint32_t up_c[4] = { C3, C2, C1, C0 };

    ocl_mem cur = c->scr_cur, nxt = c->scr_nxt;
    ocl_mem tmp_f32 = c->scr_tmp_f32, tmp_f16 = c->scr_tmp_f16, tmp_img = c->scr_tmp_img;
    const uint32_t sp0 = H0 * W0;
    uint32_t H = H0, W = W0;
    bool ok = true;

    if (L->has_post_quant) {
        ok = ocl_enq_in_pack(c, c->scr_d_in, tmp_f16, 8u, sp0, 1.0f);
        if (ok) ok = ocl_enq_conv(c, &w->post_q, tmp_f16, false, NULL, nxt, H, W);
        if (ok) {
            if (use_img2d_act) ok = ocl_enq_f32_to_img2d(c, nxt, tmp_img, 8u, H, W);
            else               ok = ocl_enq_f32_to_f16(c, nxt, tmp_f16, 8u * sp0);
        }
    } else {
        if (use_img2d_act) ok = ocl_enq_in_pack_img2d(c, c->scr_d_in, tmp_img, 8u, H, W, 1.0f);
        else               ok = ocl_enq_in_pack(c, c->scr_d_in, tmp_f16, 8u, sp0, 1.0f);
    }
    if (ok) ok = ocl_enq_conv(c, &w->conv_in, use_img2d_act ? tmp_img : tmp_f16, use_img2d_act, NULL, cur, H, W);

    /* mid_block */
    if (ok) { ok = ocl_run_resnet_reused(c, &w->mid_r[0], cur, nxt, tmp_f32, tmp_f16, tmp_img, use_img2d_act, H, W); ocl_mem s = cur; cur = nxt; nxt = s; }
    if (ok) { ok = ocl_run_mid_attn(c, w->mid_gn_g, w->mid_gn_b, &w->mid_qkv, &w->mid_proj, cur, nxt, tmp_f16, tmp_f32, nxt, C3, H, W); ocl_mem s = cur; cur = nxt; nxt = s; }
    if (ok) { ok = ocl_run_resnet_reused(c, &w->mid_r[1], cur, nxt, tmp_f32, tmp_f16, tmp_img, use_img2d_act, H, W); ocl_mem s = cur; cur = nxt; nxt = s; }
    ocl_prof_mark(c, "f2_mid", t_prof);

    /* 4 UpDecoderBlock2D stages */
    for (uint32_t s = 0u; s < 4u && ok; s++) {
        for (uint32_t r = 0u; r < L->n_resnets && ok; r++) {
            ok = ocl_run_resnet_reused(c, &w->up_r[s][r], cur, nxt, tmp_f32, tmp_f16, tmp_img, use_img2d_act, H, W);
            ocl_mem sw = cur; cur = nxt; nxt = sw;
        }
        if (s < 3u && ok) {
            ok = ocl_enq_upsample2x(c, &w->up_conv[s], cur, tmp_f16, nxt, up_c[s], H, W, use_fused_up2x);
            ocl_mem sw = cur; cur = nxt; nxt = sw;
            H *= 2u; W *= 2u;
        }
        if (ok && !c->rec_capturing && s == 1u && (size_t)H * W >= 256u * 256u) (void)o->cl.Flush(o->q);
        char tag[16];
        snprintf(tag, sizeof(tag), "f2_up%u", s);
        ocl_prof_mark(c, tag, t_prof);
    }

    /* conv_norm_out -> SiLU -> conv_out (C0 -> 3 RGB) -> NCHW FP32 [3, H, W] into scr_d_out */
    if (ok) {
        const uint32_t sp_out = H * W;
        const uint32_t out_ch = 3u;
        const int do_clamp = clamp_neg1_pos1 ? 1 : 0;
        const ocl_mem act_t = use_img2d_act ? tmp_img : tmp_f16;
        ok = ocl_enq_flux2_gn32(c, cur, w->norm_out_g, w->norm_out_b, act_t, use_img2d_act, C0, H, W, 1);
        if (ok) ok = ocl_enq_conv(c, &w->conv_out, act_t, use_img2d_act, NULL, nxt, H, W);
        if (ok) {
            ok = ok && (o->cl.SetKernelArg(o->k_out_nchw, 0, sizeof(ocl_mem),  &nxt)          == OCL_SUCCESS);
            ok = ok && (o->cl.SetKernelArg(o->k_out_nchw, 1, sizeof(ocl_mem),  &c->scr_d_out) == OCL_SUCCESS);
            ok = ok && (o->cl.SetKernelArg(o->k_out_nchw, 2, sizeof(ocl_uint), &sp_out)       == OCL_SUCCESS);
            ok = ok && (o->cl.SetKernelArg(o->k_out_nchw, 3, sizeof(ocl_uint), &out_ch)       == OCL_SUCCESS);
            ok = ok && (o->cl.SetKernelArg(o->k_out_nchw, 4, sizeof(ocl_int),  &do_clamp)     == OCL_SUCCESS);
            size_t g = 0u, l = 0u;
            q4_img_ocl_plan_lws_cu(o->max_cu, o->max_wg, o->wave_sz, sp_out, &g, &l);
            ok = ok && ocl_ndrange(c, o->k_out_nchw, 1u, &g, &l);
        }
    }
    return ok;
}

int q4_img_flux2_vae_decode_ocl_cached(q4_img_vae_ocl_cache_t *cache,
                                       const q4_img_file_t *vae_file,
                                       const float *latents_chw,
                                       uint32_t h_lat,
                                       uint32_t w_lat,
                                       bool apply_bn_unpatchify,
                                       bool clamp_neg1_pos1,
                                       float *out_rgb_f32,
                                       q4_img_vae_timing_t *out_timing) {
    if (out_timing) memset(out_timing, 0, sizeof(*out_timing));
    if (!vae_file || !latents_chw || !out_rgb_f32 || h_lat == 0u || w_lat == 0u) {
        return Q4_IMG_ERR_ARG;
    }

    const uint64_t t_init0 = q4_img_now_ns();
    q4_img_vae_ocl_cache_t *c = cache;
    bool owned_cache = false;
    if (!c) {
        c = q4_img_vae_ocl_cache_create();
        if (!c) return Q4_IMG_ERR_OOM;
        owned_cache = true;
    }

    pthread_mutex_lock(&c->mu);
    const bool warm_hit = ocl_cache_matches_file(c, vae_file);
    if (!ocl_cache_ensure_loaded(c, vae_file)) {
        pthread_mutex_unlock(&c->mu);
        if (owned_cache) q4_img_vae_ocl_cache_destroy(c);
        return Q4_IMG_ERR_DSP;
    }
    ocl_vae_ctx_t *o = &c->o;
    const ocl_flux2_weights_t *w = &c->flux2;
    const q4_img_flux2_vae_layout_t *L = &w->L;
    const uint32_t C0 = L->c_stage[0], C1 = L->c_stage[1];
    const uint32_t C2 = L->c_stage[2], C3 = L->c_stage[3];

    /* Host BN denorm (eps=1e-4) + exact 2x2 unpatchify (< 0.1 ms) */
    const uint32_t H0 = apply_bn_unpatchify ? (h_lat * 2u) : h_lat;
    const uint32_t W0 = apply_bn_unpatchify ? (w_lat * 2u) : w_lat;
    const size_t   sp0 = (size_t)H0 * (size_t)W0;
    const size_t   sp_out = sp0 * 64u;
    float *z32_host = NULL;
    const float *z32_ptr = latents_chw;
    if (apply_bn_unpatchify) {
        z32_host = (float *)malloc(32u * sp0 * sizeof(float));
        if (!z32_host) {
            pthread_mutex_unlock(&c->mu);
            if (owned_cache) q4_img_vae_ocl_cache_destroy(c);
            return Q4_IMG_ERR_OOM;
        }
        int brc = q4_img_flux2_bn_unpatchify(latents_chw, vae_file->vae_bn_mean, vae_file->vae_bn_var,
                                             1e-4f, h_lat, w_lat, z32_host);
        if (brc != Q4_IMG_OK) {
            free(z32_host);
            pthread_mutex_unlock(&c->mu);
            if (owned_cache) q4_img_vae_ocl_cache_destroy(c);
            return brc;
        }
        z32_ptr = z32_host;
    }

    ocl_set_perf_hint(o, OCL_PERF_HINT_HIGH_QCOM);

    const uint64_t t_run0 = q4_img_now_ns();
    if (out_timing) out_timing->other_ms += (double)(t_run0 - t_init0) * 1e-6;
    uint64_t t_prof = t_run0;

    /* Peak activation sizes across all 4 stages & 3 upsamples */
    size_t peak_f32_el = (size_t)C3 * sp0;
    size_t peak_f16_el = peak_f32_el;
    const size_t stage_el[4] = {
        (size_t)C3 * sp0,
        (size_t)C2 * (sp0 * 4u),
        (size_t)C1 * (sp0 * 16u),
        (size_t)C0 * (sp0 * 64u)
    };
    const size_t up_el[3] = {
        (size_t)C3 * (sp0 * 4u),
        (size_t)C2 * (sp0 * 16u),
        (size_t)C1 * (sp0 * 64u)
    };
    for (int i = 0; i < 4; i++) { if (stage_el[i] > peak_f32_el) peak_f32_el = stage_el[i]; }
    for (int i = 0; i < 3; i++) {
        if (up_el[i] > peak_f32_el) peak_f32_el = up_el[i];
        if (up_el[i] > peak_f16_el) peak_f16_el = up_el[i];
    }
    if ((size_t)3u * C3 * sp0 > peak_f32_el) peak_f32_el = (size_t)3u * C3 * sp0;
    if (peak_f32_el > peak_f16_el) peak_f16_el = peak_f32_el;

    const bool use_fused_up2x = o->has_fused_up2x;
    size_t req_img_w = 0u, req_img_h = 0u;
    bool use_img2d_act = o->has_img2d;
    if (use_img2d_act) {
        /* Scan EVERY actual 3x3 conv input shape (conv_in, mid, up_r[s][r].conv1/2, conv_out) */
        const uint32_t stage_h[4] = { H0, H0 * 2u, H0 * 4u, H0 * 8u };
        const uint32_t stage_w[4] = { W0, W0 * 2u, W0 * 4u, W0 * 8u };
        const uint32_t c_scan[6][3] = {
            { 8u,           H0,         W0         },
            { C3 >> 2u,     stage_h[0], stage_w[0] },
            { (C3 > C2 ? C3 : C2) >> 2u, stage_h[1], stage_w[1] },
            { (C2 > C1 ? C2 : C1) >> 2u, stage_h[2], stage_w[2] },
            { (C1 > C0 ? C1 : C0) >> 2u, stage_h[3], stage_w[3] },
            { C0 >> 2u,     stage_h[3], stage_w[3] }
        };
        for (int i = 0; i < 6; i++) {
            if (c_scan[i][2] > o->max_img2d_w) { use_img2d_act = false; break; }
            uint32_t iw = 0u, ih = 0u;
            ocl_img2d_dims_for_tensor(c_scan[i][0], c_scan[i][1], c_scan[i][2], o->max_img2d_w, &iw, &ih);
            if (iw > o->max_img2d_w || ih > o->max_img2d_h) { use_img2d_act = false; break; }
            if (iw > req_img_w) req_img_w = iw;
            if (ih > req_img_h) req_img_h = ih;
        }
    }
    if (!use_img2d_act) { req_img_w = 0u; req_img_h = 0u; }

    /* With image2d_t + fused up2x, tmp_f16 is only used at H0xW0 (post_q & mid_attn)! */
    const size_t f32_buf_b = peak_f32_el * sizeof(float);
    const size_t f16_buf_b = (use_img2d_act && use_fused_up2x)
                           ? (((size_t)C3 > 32u ? (size_t)C3 : 32u) * sp0 * sizeof(uint16_t))
                           : (peak_f16_el * sizeof(uint16_t));
    const size_t in_buf_b  = 32u * sp0 * sizeof(float);
    const size_t out_buf_b = 3u * sp_out * sizeof(float);
    const uint64_t img_b   = (uint64_t)req_img_w * (uint64_t)req_img_h * 8ULL;

    uint64_t single_b = (uint64_t)f32_buf_b;
    if ((uint64_t)f16_buf_b > single_b) single_b = (uint64_t)f16_buf_b;
    if (img_b > single_b)               single_b = img_b;
    const uint64_t total_b = 3ULL * (uint64_t)f32_buf_b + (uint64_t)f16_buf_b +
                             img_b + (uint64_t)in_buf_b + (uint64_t)out_buf_b;
    if (!q4_img_ocl_alloc_within_limits(single_b, total_b,
                                        o->max_mem_alloc_bytes, o->global_mem_bytes)) {
        fprintf(stderr,
                "[q4-img] Flux2VAE OpenCL pre-check: single=%.0f MiB total=%.0f MiB exceeds device limit "
                "(max_alloc=%.0f MiB, global=%.0f MiB); requesting tiled decode\n",
                (double)single_b / (1024.0 * 1024.0),
                (double)total_b / (1024.0 * 1024.0),
                (double)o->max_mem_alloc_bytes / (1024.0 * 1024.0),
                (double)o->global_mem_bytes / (1024.0 * 1024.0));
        ocl_set_perf_hint(o, OCL_PERF_HINT_NORMAL_QCOM);
        free(z32_host);
        pthread_mutex_unlock(&c->mu);
        if (owned_cache) q4_img_vae_ocl_cache_destroy(c);
        return Q4_IMG_ERR_OOM;
    }

    const bool alloc_ok = ocl_cache_ensure_scratch(c, f32_buf_b, f16_buf_b,
                                                   req_img_w, req_img_h, in_buf_b, out_buf_b);
    bool ok = alloc_ok;
    bool used_rec = false;

    if (ok) {
        if (o->cl.EnqueueWriteBuffer) {
            ok = (o->cl.EnqueueWriteBuffer(o->q, c->scr_d_in, OCL_FALSE, 0u, in_buf_b,
                                           z32_ptr, 0u, NULL, NULL) == OCL_SUCCESS);
        } else {
            ocl_cache_clear_recordings(c);
            o->cl.ReleaseMemObject(c->scr_d_in);
            ocl_int e = OCL_SUCCESS;
            c->scr_d_in = ocl_create_buf_opt(o, OCL_MEM_READ_ONLY | OCL_MEM_COPY_HOST_PTR,
                                             in_buf_b, (void *)z32_ptr, &e);
            ok = (c->scr_d_in != NULL && e == OCL_SUCCESS);
        }

        if (ok) {
            const ocl_rec_key_t want_key = {
                (uint32_t)Q4_IMG_ARCH_VAE_FLUX2, H0, W0,
                L->has_post_quant, clamp_neg1_pos1, use_img2d_act, use_fused_up2x
            };
            bool ran = false;
            if (!o->prof_on && o->has_recordable) {
                if (!c->rec_valid || !ocl_rec_key_eq(&c->rec_key, &want_key)) {
                    ocl_cache_clear_recordings(c);
                    c->rec_capturing = true;
                    bool rok = flux2_vae_enqueue_graph(c, H0, W0, clamp_neg1_pos1,
                                                       use_img2d_act, use_fused_up2x, &t_prof);
                    c->rec_capturing = false;
                    const bool end_ok = ocl_cache_end_open_recording(c);
                    if (rok && end_ok && c->n_recs > 0u) {
                        c->rec_valid = true;
                        c->rec_key   = want_key;
                    } else {
                        rok = false;
                    }
                    if (!rok) {
                        ocl_cache_clear_recordings(c);
                        o->has_recordable = false;
                    }
                }
                if (c->rec_valid) {
                    if (ocl_replay_recordings(c)) {
                        ran      = true;
                        used_rec = true;
                    } else {
                        ocl_cache_clear_recordings(c);
                        o->has_recordable = false;
                    }
                }
            }
            if (!ran) {
                ok = flux2_vae_enqueue_graph(c, H0, W0, clamp_neg1_pos1,
                                             use_img2d_act, use_fused_up2x, &t_prof);
            }
        }

        /* Blocking readback on in-order queue: ZERO redundant clFinish before read! */
        if (ok) {
            ok = (o->cl.EnqueueReadBuffer(o->q, c->scr_d_out, OCL_TRUE, 0u, out_buf_b,
                                          out_rgb_f32, 0u, NULL, NULL) == OCL_SUCCESS);
        }
        if (!ok) {
            (void)o->cl.Finish(o->q);
        }
        ocl_prof_mark(c, "f2_head", &t_prof);
        if (ok) ok = ocl_audit_output_f32(out_rgb_f32, 3u * sp_out, "Flux2VAE");
    }

    /* Release GPU high-clock perf hint immediately after Stage-3 VAE */
    ocl_set_perf_hint(o, OCL_PERF_HINT_NORMAL_QCOM);

    const double gpu_ms = (double)(q4_img_now_ns() - t_run0) * 1e-6;
    if (out_timing) out_timing->gemm_ms = gpu_ms;
    if (ok) {
        fprintf(stderr,
                "[q4-img] Flux2VAE OpenCL v10 GPU decode ok (%ux%u, ch=[%u,%u,%u,%u], img2d=%d, fup2x=%d, rec=%d, bin=%s, wcache=%s, init=%.1f ms, gpu=%.1f ms)\n",
                W0 * 8u, H0 * 8u, C0, C1, C2, C3,
                use_img2d_act ? 1 : 0, use_fused_up2x ? 1 : 0, used_rec ? 1 : 0,
                o->cache_hit ? "hit" : "miss", warm_hit ? "hit" : "cold",
                (double)(t_run0 - t_init0) * 1e-6, gpu_ms);
    } else if (alloc_ok) {
        fprintf(stderr, "[q4-img] Flux2VAE OpenCL v10 GPU decode failed; falling back to Hexagon/CPU\n");
    }

    free(z32_host);
    pthread_mutex_unlock(&c->mu);
    if (owned_cache) q4_img_vae_ocl_cache_destroy(c);
    if (ok) return Q4_IMG_OK;
    return alloc_ok ? Q4_IMG_ERR_DSP : Q4_IMG_ERR_OOM;
}

int q4_img_flux2_vae_decode_ocl_f32(const q4_img_file_t *vae_file,
                                    const float *latents_chw,
                                    uint32_t h_lat,
                                    uint32_t w_lat,
                                    bool apply_bn_unpatchify,
                                    bool clamp_neg1_pos1,
                                    float *out_rgb_f32,
                                    q4_img_vae_timing_t *out_timing) {
    return q4_img_flux2_vae_decode_ocl_cached(NULL, vae_file, latents_chw, h_lat, w_lat,
                                              apply_bn_unpatchify, clamp_neg1_pos1,
                                              out_rgb_f32, out_timing);
}

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute pop
#endif
