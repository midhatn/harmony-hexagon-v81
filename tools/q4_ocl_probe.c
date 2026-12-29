/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * tools/q4_ocl_probe.c — Clean-Room Adreno 840 / OpenCL Roofline Microbenchmark
 *
 * Standalone zero-DT_NEEDED OpenCL 1.2+ microbenchmark (dynamic dlopen of
 * libOpenCL.so, zero <CL/cl.h> compile dependency) measuring real silicon:
 *   1. Device & QCOM extension discovery (CU count, clocks, local/global/max
 *      alloc, image2d limits, cl_qcom_onchip_global_memory 0x41A4 HPM size,
 *      cl_qcom_recordable_queues, cl_qcom_reqd_sub_group_size,
 *      cl_khr_integer_dot_product, cl_qcom_ion_host_ptr, etc.).
 *   2. Memory Bandwidth:
 *        - `__global const half4*` coalesced streaming read (GB/s)
 *        - `image2d_t` `read_imageh()` (TP L1 texture cache) streaming read (GB/s)
 *        - `image2d_t` `read_imageh()` 3x3 stencil (`CLK_ADDRESS_CLAMP`, 0
 *          boundary branches) vs `__global const half4*` bounds-checked 3x3
 *          stencil (GB/s & speedup ratio).
 *   3. Peak ALU Compute:
 *        - `FP16` (`mad(half4)` dual-issue, GFLOPS)
 *        - `FP32` (`mad(float4)`, GFLOPS)
 *        - `INT8` (`dot(char4, char4)` hardware dp4acc when
 *          `cl_khr_integer_dot_product` is supported, else portable `short4`
 *          fallback explicitly tagged, GIOPS).
 *   4. Kernel Launch & Sync Latency:
 *        - Single empty-kernel `clEnqueueNDRangeKernel + clFinish` RTT (us)
 *        - Batched 64x empty dispatches + single `clFinish` amortized (us/launch)
 *
 * Supports `--json` structured output and `--self-test` offline math/stats check.
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <dlfcn.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* =========================================================================
 * Minimal Self-Contained OpenCL 1.2 + QCOM Extensions ABI (Zero <CL/cl.h>)
 * ========================================================================= */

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

#define OCL_SUCCESS                           0
#define OCL_FALSE                             0u
#define OCL_TRUE                              1u
#define OCL_DEVICE_TYPE_GPU                   (1ULL << 2)
#define OCL_DEVICE_TYPE_ALL                   0xFFFFFFFFULL
#define OCL_DEVICE_MAX_COMPUTE_UNITS          0x1002u
#define OCL_DEVICE_MAX_WORK_GROUP_SIZE        0x1004u
#define OCL_DEVICE_MAX_CLOCK_FREQUENCY        0x100Cu
#define OCL_DEVICE_MAX_MEM_ALLOC_SIZE         0x1010u
#define OCL_DEVICE_IMAGE2D_MAX_WIDTH          0x1011u
#define OCL_DEVICE_IMAGE2D_MAX_HEIGHT         0x1012u
#define OCL_DEVICE_IMAGE_SUPPORT              0x1016u
#define OCL_DEVICE_GLOBAL_MEM_SIZE            0x101Fu
#define OCL_DEVICE_LOCAL_MEM_SIZE             0x1023u
#define OCL_DEVICE_NAME                       0x102Bu
#define OCL_DEVICE_VENDOR                     0x102Cu
#define OCL_DEVICE_EXTENSIONS                 0x1030u
#define OCL_DEVICE_OPENCL_C_VERSION           0x103Du
#define OCL_DEVICE_ONCHIP_GLOBAL_MEM_SIZE_QCOM 0x41A4u

#define OCL_CONTEXT_PLATFORM                  0x1084
#define OCL_CONTEXT_PERF_HINT_QCOM            0x40C2
#define OCL_PERF_HINT_HIGH_QCOM               0x40C3
#define OCL_PERF_HINT_NORMAL_QCOM             0x40C4
#define OCL_PERF_HINT_LOW_QCOM                0x40C5
#define OCL_CONTEXT_PRIORITY_HINT_QCOM        0x40C9
#define OCL_PRIORITY_HINT_HIGH_QCOM           0x40CA

#define OCL_QUEUE_PROFILING_ENABLE            (1ULL << 1)
#define OCL_PROFILING_COMMAND_START           0x1282u
#define OCL_PROFILING_COMMAND_END             0x1283u

#define OCL_MEM_READ_WRITE                    (1ULL << 0)
#define OCL_MEM_READ_ONLY                     (1ULL << 2)
#define OCL_MEM_COPY_HOST_PTR                 (1ULL << 5)
#define OCL_MEM_HOST_NO_ACCESS                (1ULL << 9)

#define OCL_RGBA                              0x10B5u
#define OCL_HALF_FLOAT                        0x10DDu
#define OCL_MEM_OBJECT_IMAGE2D                0x10F1u
#define OCL_PROGRAM_BUILD_LOG                 0x1183u

typedef struct ocl_image_format_s {
    ocl_uint image_channel_order;
    ocl_uint image_channel_data_type;
} ocl_image_format_t;

typedef struct ocl_image_desc_s {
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
typedef ocl_int (*fn_clBuildProgram)(ocl_program, ocl_uint, const ocl_device_id *, const char *,
                                     void (*)(ocl_program, void *), void *);
typedef ocl_int (*fn_clGetProgramBuildInfo)(ocl_program, ocl_device_id, ocl_uint, size_t, void *, size_t *);
typedef ocl_int (*fn_clReleaseProgram)(ocl_program);
typedef ocl_kernel (*fn_clCreateKernel)(ocl_program, const char *, ocl_int *);
typedef ocl_int (*fn_clReleaseKernel)(ocl_kernel);
typedef ocl_int (*fn_clSetKernelArg)(ocl_kernel, ocl_uint, size_t, const void *);
typedef ocl_int (*fn_clEnqueueNDRangeKernel)(ocl_command_queue, ocl_kernel, ocl_uint,
                                             const size_t *, const size_t *, const size_t *,
                                             ocl_uint, const ocl_event *, ocl_event *);
typedef ocl_int (*fn_clFlush)(ocl_command_queue);
typedef ocl_int (*fn_clFinish)(ocl_command_queue);
typedef ocl_int (*fn_clWaitForEvents)(ocl_uint, const ocl_event *);
typedef ocl_int (*fn_clReleaseEvent)(ocl_event);
typedef ocl_int (*fn_clGetEventProfilingInfo)(ocl_event, ocl_uint, size_t, void *, size_t *);

typedef struct ocl_api_s {
    void                         *dl;
    fn_clGetPlatformIDs           GetPlatformIDs;
    fn_clGetDeviceIDs             GetDeviceIDs;
    fn_clGetDeviceInfo            GetDeviceInfo;
    fn_clCreateContext            CreateContext;
    fn_clReleaseContext           ReleaseContext;
    fn_clCreateCommandQueue       CreateCommandQueue;
    fn_clReleaseCommandQueue      ReleaseCommandQueue;
    fn_clCreateBuffer             CreateBuffer;
    fn_clCreateImage              CreateImage;
    fn_clReleaseMemObject         ReleaseMemObject;
    fn_clCreateProgramWithSource  CreateProgramWithSource;
    fn_clBuildProgram             BuildProgram;
    fn_clGetProgramBuildInfo      GetProgramBuildInfo;
    fn_clReleaseProgram           ReleaseProgram;
    fn_clCreateKernel             CreateKernel;
    fn_clReleaseKernel            ReleaseKernel;
    fn_clSetKernelArg             SetKernelArg;
    fn_clEnqueueNDRangeKernel     EnqueueNDRangeKernel;
    fn_clFlush                    Flush;
    fn_clFinish                   Finish;
    fn_clWaitForEvents            WaitForEvents;
    fn_clReleaseEvent             ReleaseEvent;
    fn_clGetEventProfilingInfo    GetEventProfilingInfo;
} ocl_api_t;

static int ocl_api_load(ocl_api_t *a) {
    memset(a, 0, sizeof(*a));
    static const char *const k_paths[] = {
        "/vendor/lib64/libOpenCL.so",
        "/system/vendor/lib64/libOpenCL.so",
        "libOpenCL.so",
        "libOpenCL.so.1"
    };
    for (size_t i = 0u; i < sizeof(k_paths) / sizeof(k_paths[0]); ++i) {
        a->dl = dlopen(k_paths[i], RTLD_NOW | RTLD_LOCAL);
        if (a->dl) break;
    }
    if (!a->dl) return -1;

#define LOAD_SYM(field, sym)                                                   \
    do {                                                                       \
        void *p__ = dlsym(a->dl, #sym);                                        \
        if (!p__) { dlclose(a->dl); a->dl = NULL; return -1; }                 \
        memcpy(&a->field, &p__, sizeof(p__));                                  \
    } while (0)

    LOAD_SYM(GetPlatformIDs,          clGetPlatformIDs);
    LOAD_SYM(GetDeviceIDs,            clGetDeviceIDs);
    LOAD_SYM(GetDeviceInfo,           clGetDeviceInfo);
    LOAD_SYM(CreateContext,           clCreateContext);
    LOAD_SYM(ReleaseContext,          clReleaseContext);
    LOAD_SYM(CreateCommandQueue,      clCreateCommandQueue);
    LOAD_SYM(ReleaseCommandQueue,     clReleaseCommandQueue);
    LOAD_SYM(CreateBuffer,            clCreateBuffer);
    LOAD_SYM(CreateImage,             clCreateImage);
    LOAD_SYM(ReleaseMemObject,        clReleaseMemObject);
    LOAD_SYM(CreateProgramWithSource, clCreateProgramWithSource);
    LOAD_SYM(BuildProgram,            clBuildProgram);
    LOAD_SYM(GetProgramBuildInfo,     clGetProgramBuildInfo);
    LOAD_SYM(ReleaseProgram,          clReleaseProgram);
    LOAD_SYM(CreateKernel,            clCreateKernel);
    LOAD_SYM(ReleaseKernel,           clReleaseKernel);
    LOAD_SYM(SetKernelArg,            clSetKernelArg);
    LOAD_SYM(EnqueueNDRangeKernel,    clEnqueueNDRangeKernel);
    LOAD_SYM(Flush,                   clFlush);
    LOAD_SYM(Finish,                  clFinish);
    LOAD_SYM(WaitForEvents,           clWaitForEvents);
    LOAD_SYM(ReleaseEvent,            clReleaseEvent);
    LOAD_SYM(GetEventProfilingInfo,   clGetEventProfilingInfo);
#undef LOAD_SYM
    return 0;
}

static void ocl_api_close(ocl_api_t *a) {
    if (a && a->dl) {
        dlclose(a->dl);
        a->dl = NULL;
    }
}

/* =========================================================================
 * Timing & Robust Summary Statistics
 * ========================================================================= */

typedef struct probe_stats_s {
    double min_us;
    double median_us;
    double p90_us;
    double mean_us;
    double rate_value; /* GB/s, GFLOPS, GIOPS, or us */
} probe_stats_t;

static double mono_now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static int cmp_double(const void *a, const void *b) {
    const double da = *(const double *)a;
    const double db = *(const double *)b;
    return (da < db) ? -1 : ((da > db) ? 1 : 0);
}

static void compute_stats(const double *samples, int n, double total_work,
                          double work_scale, probe_stats_t *out) {
    memset(out, 0, sizeof(*out));
    if (!samples || n <= 0) return;

    double *sorted = (double *)malloc((size_t)n * sizeof(double));
    if (!sorted) return;
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        sorted[i] = samples[i];
        sum += samples[i];
    }
    qsort(sorted, (size_t)n, sizeof(double), cmp_double);

    out->min_us = sorted[0];
    if ((n & 1) == 1) {
        out->median_us = sorted[n / 2];
    } else {
        out->median_us = 0.5 * (sorted[n / 2 - 1] + sorted[n / 2]);
    }
    int idx90 = (int)ceil(0.9 * (double)n) - 1;
    if (idx90 < 0) idx90 = 0;
    if (idx90 >= n) idx90 = n - 1;
    out->p90_us  = sorted[idx90];
    out->mean_us = sum / (double)n;

    if (total_work > 0.0 && out->median_us > 0.0) {
        /* rate = (total_work * work_scale) / (median_us * 1e-6) */
        out->rate_value = (total_work * work_scale) / (out->median_us * 1e-6);
    } else {
        out->rate_value = out->median_us;
    }
    free(sorted);
}

static void print_json_escaped(const char *s) {
    putchar('"');
    if (s) {
        for (const char *p = s; *p != '\0'; ++p) {
            unsigned char c = (unsigned char)*p;
            if (c == '"' || c == '\\') {
                putchar('\\');
                putchar((char)c);
            } else if (c >= 0x20u && c < 0x7Fu) {
                putchar((char)c);
            }
        }
    }
    putchar('"');
}

/* =========================================================================
 * OpenCL Kernel Sources (Adreno-Clean: native mad(), 0 fma(), 0 size_t math)
 * ========================================================================= */

static const char k_cl_kernels_bw[] =
    "#pragma OPENCL EXTENSION cl_khr_fp16 : enable\n"
    "\n"
    "/* 1. Empty kernel for launch/sync latency measurement */\n"
    "__kernel void k_noop(__global uint *sink) {\n"
    "    if (get_global_id(0) == 0x7fffffffU) sink[0] = 0U;\n"
    "}\n"
    "\n"
    "/* 2. Coalesced __global half4* streaming read (4x unrolled per fiber) */\n"
    "__kernel void k_bw_buf_half4(__global const half4 *src, __global float4 *sink, uint n_vec4) {\n"
    "    uint gid = (uint)get_global_id(0);\n"
    "    uint gs  = (uint)get_global_size(0);\n"
    "    half4 acc0 = (half4)(0.0h), acc1 = (half4)(0.0h);\n"
    "    half4 acc2 = (half4)(0.0h), acc3 = (half4)(0.0h);\n"
    "    uint i = gid;\n"
    "    uint s4 = gs * 4U;\n"
    "    for (; i + gs * 3U < n_vec4; i += s4) {\n"
    "        acc0 += src[i];\n"
    "        acc1 += src[i + gs];\n"
    "        acc2 += src[i + gs * 2U];\n"
    "        acc3 += src[i + gs * 3U];\n"
    "    }\n"
    "    for (; i < n_vec4; i += gs) acc0 += src[i];\n"
    "    half4 tot = (acc0 + acc1) + (acc2 + acc3);\n"
    "    if (tot.x == 12345.0h) sink[gid & 63U] = convert_float4(tot);\n"
    "}\n"
    "\n"
    "/* 3. image2d_t read_imageh() coalesced streaming read (TP L1 texture path) */\n"
    "__kernel void k_bw_img2d_half4(__read_only image2d_t img, __global float4 *sink, int w, int h) {\n"
    "    const sampler_t smp = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP | CLK_FILTER_NEAREST;\n"
    "    int gx = (int)get_global_id(0);\n"
    "    int gy = (int)get_global_id(1);\n"
    "    int sx = (int)get_global_size(0);\n"
    "    int sy = (int)get_global_size(1);\n"
    "    half4 acc0 = (half4)(0.0h), acc1 = (half4)(0.0h);\n"
    "    for (int y = gy; y < h; y += sy) {\n"
    "        int x = gx;\n"
    "        for (; x + sx < w; x += sx * 2) {\n"
    "            acc0 += read_imageh(img, smp, (int2)(x, y));\n"
    "            acc1 += read_imageh(img, smp, (int2)(x + sx, y));\n"
    "        }\n"
    "        for (; x < w; x += sx) acc0 += read_imageh(img, smp, (int2)(x, y));\n"
    "    }\n"
    "    half4 tot = acc0 + acc1;\n"
    "    if (tot.x == 12345.0h) sink[(uint)(gx + gy) & 63U] = convert_float4(tot);\n"
    "}\n";

static const char k_cl_kernels_stencil[] =
    "\n"
    "/* 4a. Bounds-checked __global half4* 3x3 stencil (models buffer conv3x3) */\n"
    "__kernel void k_stencil3x3_buf(__global const half4 *src, __global float4 *sink, int w, int h) {\n"
    "    int x = (int)get_global_id(0);\n"
    "    int y = (int)get_global_id(1);\n"
    "    if (x >= w || y >= h) return;\n"
    "    half4 acc = (half4)(0.0h);\n"
    "    for (int dy = -1; dy <= 1; ++dy) {\n"
    "        int yy = y + dy;\n"
    "        if (yy < 0 || yy >= h) continue;\n"
    "        int row = yy * w;\n"
    "        for (int dx = -1; dx <= 1; ++dx) {\n"
    "            int xx = x + dx;\n"
    "            if (xx >= 0 && xx < w) acc += src[row + xx];\n"
    "        }\n"
    "    }\n"
    "    if (acc.x == 12345.0h) sink[(uint)(x + y) & 63U] = convert_float4(acc);\n"
    "}\n"
    "\n"
    "/* 4b. image2d_t read_imageh() 3x3 stencil (zero branches via CLK_ADDRESS_CLAMP) */\n"
    "__kernel void k_stencil3x3_img2d(__read_only image2d_t img, __global float4 *sink, int w, int h) {\n"
    "    const sampler_t smp = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP | CLK_FILTER_NEAREST;\n"
    "    int x = (int)get_global_id(0);\n"
    "    int y = (int)get_global_id(1);\n"
    "    if (x >= w || y >= h) return;\n"
    "    half4 acc = read_imageh(img, smp, (int2)(x - 1, y - 1));\n"
    "    acc += read_imageh(img, smp, (int2)(x,     y - 1));\n"
    "    acc += read_imageh(img, smp, (int2)(x + 1, y - 1));\n"
    "    acc += read_imageh(img, smp, (int2)(x - 1, y    ));\n"
    "    acc += read_imageh(img, smp, (int2)(x,     y    ));\n"
    "    acc += read_imageh(img, smp, (int2)(x + 1, y    ));\n"
    "    acc += read_imageh(img, smp, (int2)(x - 1, y + 1));\n"
    "    acc += read_imageh(img, smp, (int2)(x,     y + 1));\n"
    "    acc += read_imageh(img, smp, (int2)(x + 1, y + 1));\n"
    "    if (acc.x == 12345.0h) sink[(uint)(x + y) & 63U] = convert_float4(acc);\n"
    "}\n";

static const char k_cl_kernels_alu[] =
    "\n"
    "/* 5. Peak FP16 compute: 8 independent mad(half4) chains (<=36 GPRs, Wave-64 safe) */\n"
    "__kernel void k_peak_fp16(__global half4 *sink, half4 a, half4 b, uint reps) {\n"
    "    uint gid = (uint)get_global_id(0);\n"
    "    half4 c0 = a + (half4)(0.01h), c1 = b + (half4)(0.02h);\n"
    "    half4 c2 = a + (half4)(0.03h), c3 = b + (half4)(0.04h);\n"
    "    half4 c4 = a + (half4)(0.05h), c5 = b + (half4)(0.06h);\n"
    "    half4 c6 = a + (half4)(0.07h), c7 = b + (half4)(0.08h);\n"
    "    for (uint i = 0U; i < reps; ++i) {\n"
    "        c0 = mad(c0, a, b); c1 = mad(c1, a, b); c2 = mad(c2, a, b); c3 = mad(c3, a, b);\n"
    "        c4 = mad(c4, a, b); c5 = mad(c5, a, b); c6 = mad(c6, a, b); c7 = mad(c7, a, b);\n"
    "        c0 = mad(c0, b, a); c1 = mad(c1, b, a); c2 = mad(c2, b, a); c3 = mad(c3, b, a);\n"
    "        c4 = mad(c4, b, a); c5 = mad(c5, b, a); c6 = mad(c6, b, a); c7 = mad(c7, b, a);\n"
    "    }\n"
    "    half4 tot = ((c0 + c1) + (c2 + c3)) + ((c4 + c5) + (c6 + c7));\n"
    "    if (tot.x == 12345.0h) sink[gid & 63U] = tot;\n"
    "}\n"
    "\n"
    "/* 6. Peak FP32 compute: 8 independent mad(float4) chains */\n"
    "__kernel void k_peak_fp32(__global float4 *sink, float4 a, float4 b, uint reps) {\n"
    "    uint gid = (uint)get_global_id(0);\n"
    "    float4 c0 = a + (float4)(0.01f), c1 = b + (float4)(0.02f);\n"
    "    float4 c2 = a + (float4)(0.03f), c3 = b + (float4)(0.04f);\n"
    "    float4 c4 = a + (float4)(0.05f), c5 = b + (float4)(0.06f);\n"
    "    float4 c6 = a + (float4)(0.07f), c7 = b + (float4)(0.08f);\n"
    "    for (uint i = 0U; i < reps; ++i) {\n"
    "        c0 = mad(c0, a, b); c1 = mad(c1, a, b); c2 = mad(c2, a, b); c3 = mad(c3, a, b);\n"
    "        c4 = mad(c4, a, b); c5 = mad(c5, a, b); c6 = mad(c6, a, b); c7 = mad(c7, a, b);\n"
    "        c0 = mad(c0, b, a); c1 = mad(c1, b, a); c2 = mad(c2, b, a); c3 = mad(c3, b, a);\n"
    "        c4 = mad(c4, b, a); c5 = mad(c5, b, a); c6 = mad(c6, b, a); c7 = mad(c7, b, a);\n"
    "    }\n"
    "    float4 tot = ((c0 + c1) + (c2 + c3)) + ((c4 + c5) + (c6 + c7));\n"
    "    if (tot.x == 12345.0f) sink[gid & 63U] = tot;\n"
    "}\n";

static const char k_cl_kernel_int8_dp4a[] =
    "#pragma OPENCL EXTENSION cl_khr_integer_dot_product : enable\n"
    "__kernel void k_peak_int8(__global int *sink, uint a_p, uint b_p, uint reps) {\n"
    "    uint gid = (uint)get_global_id(0);\n"
    "    int acc0 = (int)(gid & 7U), acc1 = 1, acc2 = 2, acc3 = 3;\n"
    "    int acc4 = 4, acc5 = 5, acc6 = 6, acc7 = 7;\n"
    "    char4 va = as_char4(a_p), vb = as_char4(b_p);\n"
    "    for (uint i = 0U; i < reps; ++i) {\n"
    "        acc0 = dot_acc_sat(va, vb, acc0); acc1 = dot_acc_sat(vb, va, acc1);\n"
    "        acc2 = dot_acc_sat(va, vb, acc2); acc3 = dot_acc_sat(vb, va, acc3);\n"
    "        acc4 = dot_acc_sat(va, vb, acc4); acc5 = dot_acc_sat(vb, va, acc5);\n"
    "        acc6 = dot_acc_sat(va, vb, acc6); acc7 = dot_acc_sat(vb, va, acc7);\n"
    "        va = as_char4(a_p ^ (uint)acc0);  vb = as_char4(b_p ^ (uint)acc1);\n"
    "        acc0 = dot_acc_sat(va, vb, acc0); acc1 = dot_acc_sat(vb, va, acc1);\n"
    "        acc2 = dot_acc_sat(va, vb, acc2); acc3 = dot_acc_sat(vb, va, acc3);\n"
    "        acc4 = dot_acc_sat(va, vb, acc4); acc5 = dot_acc_sat(vb, va, acc5);\n"
    "        acc6 = dot_acc_sat(va, vb, acc6); acc7 = dot_acc_sat(vb, va, acc7);\n"
    "    }\n"
    "    int tot = ((acc0 + acc1) + (acc2 + acc3)) + ((acc4 + acc5) + (acc6 + acc7));\n"
    "    if (tot == 0x12345678) sink[gid & 63U] = tot;\n"
    "}\n";

static const char k_cl_kernel_int8_fallback[] =
    "__kernel void k_peak_int8(__global int *sink, uint a_p, uint b_p, uint reps) {\n"
    "    uint gid = (uint)get_global_id(0);\n"
    "    short4 va = convert_short4(as_char4(a_p));\n"
    "    short4 vb = convert_short4(as_char4(b_p));\n"
    "    short4 c0 = va, c1 = vb, c2 = va, c3 = vb;\n"
    "    short4 c4 = va, c5 = vb, c6 = va, c7 = vb;\n"
    "    for (uint i = 0U; i < reps; ++i) {\n"
    "        c0 += va * vb; c1 += vb * va; c2 += va * vb; c3 += vb * va;\n"
    "        c4 += va * vb; c5 += vb * va; c6 += va * vb; c7 += vb * va;\n"
    "        c0 += vb * va; c1 += va * vb; c2 += vb * va; c3 += va * vb;\n"
    "        c4 += vb * va; c5 += va * vb; c6 += vb * va; c7 += va * vb;\n"
    "    }\n"
    "    short4 s = ((c0 + c1) + (c2 + c3)) + ((c4 + c5) + (c6 + c7));\n"
    "    int tot = (int)s.x + (int)s.y + (int)s.z + (int)s.w;\n"
    "    if (tot == 0x12345678) sink[gid & 63U] = tot;\n"
    "}\n";

/* =========================================================================
 * OpenCL Build & Profiling Helpers
 * ========================================================================= */

static ocl_program build_cl_program_parts(const ocl_api_t *cl, ocl_context ctx, ocl_device_id dev,
                                          const char **srcs, ocl_uint n_srcs, const char *opts) {
    ocl_int err = OCL_SUCCESS;
    size_t lens[8];
    if (n_srcs == 0u || n_srcs > 8u) return NULL;
    for (ocl_uint i = 0u; i < n_srcs; ++i) {
        lens[i] = strlen(srcs[i]);
    }
    ocl_program prog = cl->CreateProgramWithSource(ctx, n_srcs, srcs, lens, &err);
    if (!prog || err != OCL_SUCCESS) return NULL;
    err = cl->BuildProgram(prog, 1u, &dev, opts, NULL, NULL);
    if (err != OCL_SUCCESS) {
        size_t log_sz = 0u;
        cl->GetProgramBuildInfo(prog, dev, OCL_PROGRAM_BUILD_LOG, 0u, NULL, &log_sz);
        if (log_sz > 1u && log_sz < 65536u) {
            char *log = (char *)malloc(log_sz + 1u);
            if (log) {
                cl->GetProgramBuildInfo(prog, dev, OCL_PROGRAM_BUILD_LOG, log_sz, log, NULL);
                log[log_sz] = '\0';
                fprintf(stderr, "[q4_ocl_probe] OpenCL build failed (%d):\n%s\n", err, log);
                free(log);
            }
        }
        cl->ReleaseProgram(prog);
        return NULL;
    }
    return prog;
}

static ocl_program build_cl_program(const ocl_api_t *cl, ocl_context ctx, ocl_device_id dev,
                                    const char *src, const char *opts) {
    const char *arr[1] = { src };
    return build_cl_program_parts(cl, ctx, dev, arr, 1u, opts);
}

static int run_timed_kernel(const ocl_api_t *cl, ocl_command_queue q, ocl_kernel k,
                            ocl_uint dim, const size_t *gws, const size_t *lws,
                            int warmup, int iters, double total_work, double work_scale,
                            probe_stats_t *out) {
    double *samples = (double *)malloc((size_t)iters * sizeof(double));
    if (!samples) return -1;

    for (int i = 0; i < warmup; ++i) {
        ocl_int e = cl->EnqueueNDRangeKernel(q, k, dim, NULL, gws, lws, 0u, NULL, NULL);
        if (e != OCL_SUCCESS) { free(samples); return (int)e; }
    }
    cl->Finish(q);

    for (int i = 0; i < iters; ++i) {
        ocl_event ev = NULL;
        double t0 = mono_now_us();
        ocl_int e = cl->EnqueueNDRangeKernel(q, k, dim, NULL, gws, lws, 0u, NULL, &ev);
        if (e != OCL_SUCCESS) {
            if (ev) cl->ReleaseEvent(ev);
            free(samples);
            return (int)e;
        }
        cl->WaitForEvents(1u, &ev);
        double t1 = mono_now_us();

        ocl_ulong start_ns = 0ULL, end_ns = 0ULL;
        if (cl->GetEventProfilingInfo(ev, OCL_PROFILING_COMMAND_START, sizeof(start_ns), &start_ns, NULL) == OCL_SUCCESS &&
            cl->GetEventProfilingInfo(ev, OCL_PROFILING_COMMAND_END, sizeof(end_ns), &end_ns, NULL) == OCL_SUCCESS &&
            end_ns > start_ns) {
            samples[i] = (double)(end_ns - start_ns) * 1e-3;
        } else {
            samples[i] = (t1 > t0) ? (t1 - t0) : 0.001;
        }
        cl->ReleaseEvent(ev);
    }

    compute_stats(samples, iters, total_work, work_scale, out);
    free(samples);
    return 0;
}

static int run_launch_latency(const ocl_api_t *cl, ocl_command_queue q, ocl_kernel k_noop,
                              int warmup, int iters, int batch_n,
                              probe_stats_t *out_single, probe_stats_t *out_batch) {
    const size_t g1 = 64u, l1 = 64u;
    double *s_single = (double *)malloc((size_t)iters * sizeof(double));
    double *s_batch  = (double *)malloc((size_t)iters * sizeof(double));
    if (!s_single || !s_batch) {
        free(s_single);
        free(s_batch);
        return -1;
    }

    for (int i = 0; i < warmup; ++i) {
        cl->EnqueueNDRangeKernel(q, k_noop, 1u, NULL, &g1, &l1, 0u, NULL, NULL);
        cl->Finish(q);
    }

    for (int i = 0; i < iters; ++i) {
        double t0 = mono_now_us();
        ocl_int e = cl->EnqueueNDRangeKernel(q, k_noop, 1u, NULL, &g1, &l1, 0u, NULL, NULL);
        if (e != OCL_SUCCESS) { free(s_single); free(s_batch); return (int)e; }
        cl->Finish(q);
        s_single[i] = mono_now_us() - t0;
    }

    for (int i = 0; i < iters; ++i) {
        double t0 = mono_now_us();
        for (int b = 0; b < batch_n; ++b) {
            ocl_int e = cl->EnqueueNDRangeKernel(q, k_noop, 1u, NULL, &g1, &l1, 0u, NULL, NULL);
            if (e != OCL_SUCCESS) { free(s_single); free(s_batch); return (int)e; }
        }
        cl->Finish(q);
        s_batch[i] = (mono_now_us() - t0) / (double)batch_n;
    }

    compute_stats(s_single, iters, 0.0, 1.0, out_single);
    compute_stats(s_batch, iters, 0.0, 1.0, out_batch);
    free(s_single);
    free(s_batch);
    return 0;
}

/* =========================================================================
 * Offline Self-Test (Verifies Math/Stats Without Requiring a Physical GPU)
 * ========================================================================= */

static int run_offline_self_test(void) {
    const double s[5] = { 120.0, 100.0, 200.0, 110.0, 150.0 };
    probe_stats_t st;
    /* 16 MiB = 16,777,216 B in 120 us -> 139.810133 GB/s */
    compute_stats(s, 5, 16.0 * 1024.0 * 1024.0, 1e-9, &st);
    if (fabs(st.min_us - 100.0) > 1e-9 ||
        fabs(st.median_us - 120.0) > 1e-9 ||
        fabs(st.p90_us - 200.0) > 1e-9) {
        fprintf(stderr, "self-test FAILED: stats mismatch\n");
        return 1;
    }
    const double expect_gbps = (16.0 * 1024.0 * 1024.0 * 1e-9) / (120.0 * 1e-6);
    if (fabs(st.rate_value - expect_gbps) > 1e-6) {
        fprintf(stderr, "self-test FAILED: rate %.6f vs %.6f\n", st.rate_value, expect_gbps);
        return 1;
    }
    /* Verify OpenCL 1.2 image struct field alignment assumptions */
    if (sizeof(ocl_image_format_t) != 8u || sizeof(ocl_image_desc_t) < 64u) {
        fprintf(stderr, "self-test FAILED: image struct ABI size\n");
        return 1;
    }
    printf("q4_ocl_probe --self-test PASS (median=%.1f us, rate=%.2f GB/s)\n",
           st.median_us, st.rate_value);
    return 0;
}

static void print_usage(const char *argv0) {
    fprintf(stderr,
            "Usage: %s [--mb N] [--warmup N] [--iters N] [--reps N] [--perf-hint high|normal|low] [--json] [--self-test]\n",
            argv0);
}

int main(int argc, char **argv) {
    int  bw_mb     = 32;
    int  warmup    = 3;
    int  iters     = 11;
    int  alu_reps  = 1024;
    bool json_mode = false;
    intptr_t perf_hint = OCL_PERF_HINT_HIGH_QCOM;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--self-test") == 0) {
            return run_offline_self_test();
        } else if (strcmp(argv[i], "--json") == 0) {
            json_mode = true;
        } else if (strcmp(argv[i], "--mb") == 0 && i + 1 < argc) {
            bw_mb = atoi(argv[++i]);
            if (bw_mb < 1) bw_mb = 1;
            if (bw_mb > 256) bw_mb = 256;
        } else if (strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) {
            warmup = atoi(argv[++i]);
            if (warmup < 1) warmup = 1;
            if (warmup > 50) warmup = 50;
        } else if (strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
            iters = atoi(argv[++i]);
            if (iters < 3) iters = 3;
            if (iters > 200) iters = 200;
        } else if (strcmp(argv[i], "--reps") == 0 && i + 1 < argc) {
            alu_reps = atoi(argv[++i]);
            if (alu_reps < 64) alu_reps = 64;
            if (alu_reps > 16384) alu_reps = 16384;
        } else if (strcmp(argv[i], "--perf-hint") == 0 && i + 1 < argc) {
            const char *h = argv[++i];
            if (strcmp(h, "low") == 0) perf_hint = OCL_PERF_HINT_LOW_QCOM;
            else if (strcmp(h, "normal") == 0) perf_hint = OCL_PERF_HINT_NORMAL_QCOM;
            else perf_hint = OCL_PERF_HINT_HIGH_QCOM;
        } else {
            print_usage(argv[0]);
            return 2;
        }
    }

    ocl_api_t cl;
    if (ocl_api_load(&cl) != 0) {
        fprintf(stderr, "[q4_ocl_probe] ERROR: unable to dlopen libOpenCL.so\n");
        return 1;
    }

    ocl_platform_id plat = NULL;
    ocl_uint n_plat = 0u;
    if (cl.GetPlatformIDs(1u, &plat, &n_plat) != OCL_SUCCESS || n_plat == 0u) {
        fprintf(stderr, "[q4_ocl_probe] ERROR: no OpenCL platform found\n");
        ocl_api_close(&cl);
        return 1;
    }

    ocl_device_id dev = NULL;
    ocl_uint n_dev = 0u;
    if (cl.GetDeviceIDs(plat, OCL_DEVICE_TYPE_GPU, 1u, &dev, &n_dev) != OCL_SUCCESS || n_dev == 0u) {
        if (cl.GetDeviceIDs(plat, OCL_DEVICE_TYPE_ALL, 1u, &dev, &n_dev) != OCL_SUCCESS || n_dev == 0u) {
            fprintf(stderr, "[q4_ocl_probe] ERROR: no OpenCL device found\n");
            ocl_api_close(&cl);
            return 1;
        }
    }

    char dev_name[256]   = {0};
    char dev_vendor[256] = {0};
    char cl_ver[128]     = {0};
    char ext_buf[8192]   = {0};
    ocl_uint  max_cu = 0u, max_clk = 0u;
    ocl_bool  img_sup = 0u;
    size_t    max_wg = 0u, img2d_max_w = 0u, img2d_max_h = 0u;
    ocl_ulong global_mem = 0ULL, max_alloc = 0ULL, local_mem = 0ULL, onchip_mem = 0ULL;

    cl.GetDeviceInfo(dev, OCL_DEVICE_NAME, sizeof(dev_name) - 1u, dev_name, NULL);
    cl.GetDeviceInfo(dev, OCL_DEVICE_VENDOR, sizeof(dev_vendor) - 1u, dev_vendor, NULL);
    cl.GetDeviceInfo(dev, OCL_DEVICE_OPENCL_C_VERSION, sizeof(cl_ver) - 1u, cl_ver, NULL);
    cl.GetDeviceInfo(dev, OCL_DEVICE_EXTENSIONS, sizeof(ext_buf) - 1u, ext_buf, NULL);
    cl.GetDeviceInfo(dev, OCL_DEVICE_MAX_COMPUTE_UNITS, sizeof(max_cu), &max_cu, NULL);
    cl.GetDeviceInfo(dev, OCL_DEVICE_MAX_CLOCK_FREQUENCY, sizeof(max_clk), &max_clk, NULL);
    cl.GetDeviceInfo(dev, OCL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof(max_wg), &max_wg, NULL);
    cl.GetDeviceInfo(dev, OCL_DEVICE_GLOBAL_MEM_SIZE, sizeof(global_mem), &global_mem, NULL);
    cl.GetDeviceInfo(dev, OCL_DEVICE_MAX_MEM_ALLOC_SIZE, sizeof(max_alloc), &max_alloc, NULL);
    cl.GetDeviceInfo(dev, OCL_DEVICE_LOCAL_MEM_SIZE, sizeof(local_mem), &local_mem, NULL);
    cl.GetDeviceInfo(dev, OCL_DEVICE_IMAGE_SUPPORT, sizeof(img_sup), &img_sup, NULL);
    cl.GetDeviceInfo(dev, OCL_DEVICE_IMAGE2D_MAX_WIDTH, sizeof(img2d_max_w), &img2d_max_w, NULL);
    cl.GetDeviceInfo(dev, OCL_DEVICE_IMAGE2D_MAX_HEIGHT, sizeof(img2d_max_h), &img2d_max_h, NULL);

    const bool has_fp16     = (strstr(ext_buf, "cl_khr_fp16") != NULL);
    const bool has_dp4a     = (strstr(ext_buf, "cl_khr_integer_dot_product") != NULL);
    const bool has_qperf    = (strstr(ext_buf, "cl_qcom_perf_hint") != NULL);
    const bool has_qprio    = (strstr(ext_buf, "cl_qcom_priority_hint") != NULL);
    const bool has_recq     = (strstr(ext_buf, "cl_qcom_recordable_queues") != NULL);
    const bool has_onchip   = (strstr(ext_buf, "cl_qcom_onchip_global_memory") != NULL);
    const bool has_largebuf = (strstr(ext_buf, "cl_qcom_large_buffer") != NULL);
    const bool has_ion      = (strstr(ext_buf, "cl_qcom_ion_host_ptr") != NULL);
    const bool has_ahb      = (strstr(ext_buf, "cl_qcom_android_ahardwarebuffer_host_ptr") != NULL);
    const bool has_reqd_sg  = (strstr(ext_buf, "cl_qcom_reqd_sub_group_size") != NULL);
    const bool has_coopmat  = (strstr(ext_buf, "cl_qcom_kernel_cooperative_matrix") != NULL);

    if (has_onchip) {
        (void)cl.GetDeviceInfo(dev, OCL_DEVICE_ONCHIP_GLOBAL_MEM_SIZE_QCOM,
                               sizeof(onchip_mem), &onchip_mem, NULL);
    }

    intptr_t props[8];
    int pi = 0;
    props[pi++] = OCL_CONTEXT_PLATFORM;
    props[pi++] = (intptr_t)plat;
    if (has_qperf) {
        props[pi++] = OCL_CONTEXT_PERF_HINT_QCOM;
        props[pi++] = perf_hint;
    }
    if (has_qprio) {
        props[pi++] = OCL_CONTEXT_PRIORITY_HINT_QCOM;
        props[pi++] = OCL_PRIORITY_HINT_HIGH_QCOM;
    }
    props[pi++] = 0;

    ocl_int err = OCL_SUCCESS;
    ocl_context ctx = cl.CreateContext(props, 1u, &dev, NULL, NULL, &err);
    if (!ctx || err != OCL_SUCCESS) {
        /* Fallback without QCOM hints if driver rejects priority hint */
        intptr_t min_props[3] = { OCL_CONTEXT_PLATFORM, (intptr_t)plat, 0 };
        ctx = cl.CreateContext(min_props, 1u, &dev, NULL, NULL, &err);
    }
    if (!ctx || err != OCL_SUCCESS) {
        fprintf(stderr, "[q4_ocl_probe] ERROR: clCreateContext failed (%d)\n", err);
        ocl_api_close(&cl);
        return 1;
    }

    ocl_command_queue queue = cl.CreateCommandQueue(ctx, dev, OCL_QUEUE_PROFILING_ENABLE, &err);
    if (!queue || err != OCL_SUCCESS) {
        fprintf(stderr, "[q4_ocl_probe] ERROR: clCreateCommandQueue failed (%d)\n", err);
        cl.ReleaseContext(ctx);
        ocl_api_close(&cl);
        return 1;
    }

    const char *common_parts[3] = {
        k_cl_kernels_bw,
        k_cl_kernels_stencil,
        k_cl_kernels_alu
    };
    ocl_program prog_common = build_cl_program_parts(&cl, ctx, dev, common_parts, 3u, "-cl-mad-enable");
    if (!prog_common) {
        cl.ReleaseCommandQueue(queue);
        cl.ReleaseContext(ctx);
        ocl_api_close(&cl);
        return 1;
    }

    const char *int8_mode = has_dp4a ? "dp4a_khr" : "i8_fallback";
    ocl_program prog_i8 = build_cl_program(&cl, ctx, dev,
                                           has_dp4a ? k_cl_kernel_int8_dp4a : k_cl_kernel_int8_fallback,
                                           "-cl-mad-enable");
    if (!prog_i8 && has_dp4a) {
        int8_mode = "i8_fallback";
        prog_i8 = build_cl_program(&cl, ctx, dev, k_cl_kernel_int8_fallback, "-cl-mad-enable");
    }

    ocl_kernel k_noop     = cl.CreateKernel(prog_common, "k_noop", &err);
    ocl_kernel k_bw_buf   = cl.CreateKernel(prog_common, "k_bw_buf_half4", &err);
    ocl_kernel k_bw_img   = cl.CreateKernel(prog_common, "k_bw_img2d_half4", &err);
    ocl_kernel k_st_buf   = cl.CreateKernel(prog_common, "k_stencil3x3_buf", &err);
    ocl_kernel k_st_img   = cl.CreateKernel(prog_common, "k_stencil3x3_img2d", &err);
    ocl_kernel k_pk_fp16  = cl.CreateKernel(prog_common, "k_peak_fp16", &err);
    ocl_kernel k_pk_fp32  = cl.CreateKernel(prog_common, "k_peak_fp32", &err);
    ocl_kernel k_pk_int8  = prog_i8 ? cl.CreateKernel(prog_i8, "k_peak_int8", &err) : NULL;

    /* Allocate bandwidth buffers & matching 2D image (CL_RGBA + CL_HALF_FLOAT = 8 B/texel) */
    const size_t img_w = 2048u;
    size_t img_h = ((size_t)bw_mb * 1024u * 1024u) / (img_w * 8u);
    if (img_h < 64u) img_h = 64u;
    if (img2d_max_h > 0u && img_h > img2d_max_h) img_h = img2d_max_h;
    const size_t n_vec4   = img_w * img_h;
    const size_t bw_bytes = n_vec4 * 8u;

    uint16_t *host_init = (uint16_t *)calloc(n_vec4 * 4u, sizeof(uint16_t));
    if (!host_init) {
        fprintf(stderr, "[q4_ocl_probe] ERROR: host alloc failed\n");
        if (k_noop) cl.ReleaseKernel(k_noop);
        if (k_bw_buf) cl.ReleaseKernel(k_bw_buf);
        if (k_bw_img) cl.ReleaseKernel(k_bw_img);
        if (k_st_buf) cl.ReleaseKernel(k_st_buf);
        if (k_st_img) cl.ReleaseKernel(k_st_img);
        if (k_pk_fp16) cl.ReleaseKernel(k_pk_fp16);
        if (k_pk_fp32) cl.ReleaseKernel(k_pk_fp32);
        if (k_pk_int8) cl.ReleaseKernel(k_pk_int8);
        if (prog_i8) cl.ReleaseProgram(prog_i8);
        cl.ReleaseProgram(prog_common);
        cl.ReleaseCommandQueue(queue);
        cl.ReleaseContext(ctx);
        ocl_api_close(&cl);
        return 1;
    }
    for (size_t i = 0u; i < n_vec4 * 4u; ++i) {
        host_init[i] = 0x3800u; /* FP16 0.5 */
    }

    ocl_mem d_buf  = cl.CreateBuffer(ctx, OCL_MEM_READ_ONLY | OCL_MEM_COPY_HOST_PTR | OCL_MEM_HOST_NO_ACCESS,
                                     bw_bytes, host_init, &err);
    ocl_mem d_sink = cl.CreateBuffer(ctx, OCL_MEM_READ_WRITE | OCL_MEM_HOST_NO_ACCESS,
                                     1024u, NULL, &err);

    ocl_mem d_img = NULL;
    if (img_sup) {
        ocl_image_format_t fmt = { OCL_RGBA, OCL_HALF_FLOAT };
        ocl_image_desc_t   desc;
        memset(&desc, 0, sizeof(desc));
        desc.image_type   = OCL_MEM_OBJECT_IMAGE2D;
        desc.image_width  = img_w;
        desc.image_height = img_h;
        d_img = cl.CreateImage(ctx, OCL_MEM_READ_ONLY | OCL_MEM_COPY_HOST_PTR | OCL_MEM_HOST_NO_ACCESS,
                               &fmt, &desc, host_init, &err);
    }
    free(host_init);

    probe_stats_t st_bw_buf = {0}, st_bw_img = {0};
    probe_stats_t st_s3_buf = {0}, st_s3_img = {0};
    probe_stats_t st_fp16   = {0}, st_fp32   = {0}, st_int8 = {0};
    probe_stats_t st_lat1   = {0}, st_lat64  = {0};

    /* Probe 1: __global half4* streaming bandwidth */
    if (k_bw_buf && d_buf && d_sink) {
        ocl_uint nv = (ocl_uint)n_vec4;
        cl.SetKernelArg(k_bw_buf, 0u, sizeof(d_buf), &d_buf);
        cl.SetKernelArg(k_bw_buf, 1u, sizeof(d_sink), &d_sink);
        cl.SetKernelArg(k_bw_buf, 2u, sizeof(nv), &nv);
        const size_t lws = 128u;
        const size_t gws = ((size_t)(max_cu > 0u ? max_cu : 6u) * 32u) * lws;
        run_timed_kernel(&cl, queue, k_bw_buf, 1u, &gws, &lws, warmup, iters,
                         (double)bw_bytes, 1e-9, &st_bw_buf);
    }

    /* Probe 2: image2d_t read_imageh() streaming bandwidth */
    if (k_bw_img && d_img && d_sink) {
        ocl_int iw = (ocl_int)img_w, ih = (ocl_int)img_h;
        cl.SetKernelArg(k_bw_img, 0u, sizeof(d_img), &d_img);
        cl.SetKernelArg(k_bw_img, 1u, sizeof(d_sink), &d_sink);
        cl.SetKernelArg(k_bw_img, 2u, sizeof(iw), &iw);
        cl.SetKernelArg(k_bw_img, 3u, sizeof(ih), &ih);
        const size_t lws2[2] = { 16u, 8u };
        const size_t gws2[2] = { 512u, 256u };
        run_timed_kernel(&cl, queue, k_bw_img, 2u, gws2, lws2, warmup, iters,
                         (double)bw_bytes, 1e-9, &st_bw_img);
    }

    /* Probe 3a/3b: 3x3 halo stencil (buffer vs image2d_t TP L1 cache, 512x512..2048xH) */
    {
        const size_t st_w = (img_w > 1024u) ? 1024u : img_w;
        const size_t st_h = (img_h > 1024u) ? 1024u : img_h;
        const double logical_bytes = (double)(st_w * st_h) * 9.0 * 8.0; /* 9 half4 taps/pixel */
        const size_t lws2[2] = { 16u, 8u };
        const size_t gws2[2] = { st_w, st_h };
        ocl_int iw = (ocl_int)st_w, ih = (ocl_int)st_h;

        if (k_st_buf && d_buf && d_sink) {
            cl.SetKernelArg(k_st_buf, 0u, sizeof(d_buf), &d_buf);
            cl.SetKernelArg(k_st_buf, 1u, sizeof(d_sink), &d_sink);
            cl.SetKernelArg(k_st_buf, 2u, sizeof(iw), &iw);
            cl.SetKernelArg(k_st_buf, 3u, sizeof(ih), &ih);
            run_timed_kernel(&cl, queue, k_st_buf, 2u, gws2, lws2, warmup, iters,
                             logical_bytes, 1e-9, &st_s3_buf);
        }
        if (k_st_img && d_img && d_sink) {
            cl.SetKernelArg(k_st_img, 0u, sizeof(d_img), &d_img);
            cl.SetKernelArg(k_st_img, 1u, sizeof(d_sink), &d_sink);
            cl.SetKernelArg(k_st_img, 2u, sizeof(iw), &iw);
            cl.SetKernelArg(k_st_img, 3u, sizeof(ih), &ih);
            run_timed_kernel(&cl, queue, k_st_img, 2u, gws2, lws2, warmup, iters,
                             logical_bytes, 1e-9, &st_s3_img);
        }
    }

    /* Probe 4: Peak FP16 / FP32 / INT8 ALU Compute */
    {
        const size_t lws = 128u;
        const size_t gws = 65536u;
        const ocl_uint reps = (ocl_uint)alu_reps;

        if (k_pk_fp16 && has_fp16 && d_sink) {
            uint16_t a_h[4] = { 0x3C00u, 0x3C00u, 0x3C00u, 0x3C00u }; /* 1.0h */
            uint16_t b_h[4] = { 0x3800u, 0x3800u, 0x3800u, 0x3800u }; /* 0.5h */
            cl.SetKernelArg(k_pk_fp16, 0u, sizeof(d_sink), &d_sink);
            cl.SetKernelArg(k_pk_fp16, 1u, sizeof(a_h), a_h);
            cl.SetKernelArg(k_pk_fp16, 2u, sizeof(b_h), b_h);
            cl.SetKernelArg(k_pk_fp16, 3u, sizeof(reps), &reps);
            /* 16 mad(half4) per iter = 16 * 4 lanes * 2 FLOPs = 128 FLOPs/iter/fiber */
            const double flops = (double)gws * (double)reps * 128.0;
            run_timed_kernel(&cl, queue, k_pk_fp16, 1u, &gws, &lws, warmup, iters,
                             flops, 1e-9, &st_fp16);
        }

        if (k_pk_fp32 && d_sink) {
            float a_f[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
            float b_f[4] = { 0.5f, 0.5f, 0.5f, 0.5f };
            cl.SetKernelArg(k_pk_fp32, 0u, sizeof(d_sink), &d_sink);
            cl.SetKernelArg(k_pk_fp32, 1u, sizeof(a_f), a_f);
            cl.SetKernelArg(k_pk_fp32, 2u, sizeof(b_f), b_f);
            cl.SetKernelArg(k_pk_fp32, 3u, sizeof(reps), &reps);
            const double flops = (double)gws * (double)reps * 128.0;
            run_timed_kernel(&cl, queue, k_pk_fp32, 1u, &gws, &lws, warmup, iters,
                             flops, 1e-9, &st_fp32);
        }

        if (k_pk_int8 && d_sink) {
            ocl_uint ap = 0x01020304u, bp = 0x05060708u;
            cl.SetKernelArg(k_pk_int8, 0u, sizeof(d_sink), &d_sink);
            cl.SetKernelArg(k_pk_int8, 1u, sizeof(ap), &ap);
            cl.SetKernelArg(k_pk_int8, 2u, sizeof(bp), &bp);
            cl.SetKernelArg(k_pk_int8, 3u, sizeof(reps), &reps);
            /* 16 4-element dot-accumulates per iter = 16 * 4 * 2 = 128 IOPS/iter/fiber */
            const double iops = (double)gws * (double)reps * 128.0;
            run_timed_kernel(&cl, queue, k_pk_int8, 1u, &gws, &lws, warmup, iters,
                             iops, 1e-9, &st_int8);
        }
    }

    /* Probe 5: Launch & Sync Latency */
    if (k_noop && d_sink) {
        cl.SetKernelArg(k_noop, 0u, sizeof(d_sink), &d_sink);
        run_launch_latency(&cl, queue, k_noop, warmup, iters, 64, &st_lat1, &st_lat64);
    }

    const double img_vs_buf_ratio = (st_bw_buf.rate_value > 0.0)
        ? (st_bw_img.rate_value / st_bw_buf.rate_value) : 0.0;
    const double stencil_ratio = (st_s3_buf.rate_value > 0.0)
        ? (st_s3_img.rate_value / st_s3_buf.rate_value) : 0.0;

    if (json_mode) {
        printf("{\n");
        printf("  \"device\": "); print_json_escaped(dev_name); printf(",\n");
        printf("  \"vendor\": "); print_json_escaped(dev_vendor); printf(",\n");
        printf("  \"opencl_c\": "); print_json_escaped(cl_ver); printf(",\n");
        printf("  \"max_cu\": %u, \"max_clk_mhz\": %u, \"max_wg\": %zu,\n",
               max_cu, max_clk, max_wg);
        printf("  \"global_mem_mib\": %.1f, \"max_alloc_mib\": %.1f, \"local_mem_kib\": %.1f, \"onchip_hpm_mib\": %.2f,\n",
               (double)global_mem / (1024.0 * 1024.0),
               (double)max_alloc / (1024.0 * 1024.0),
               (double)local_mem / 1024.0,
               (double)onchip_mem / (1024.0 * 1024.0));
        printf("  \"extensions\": {\"fp16\":%d,\"dp4a_khr\":%d,\"qcom_perf\":%d,\"qcom_prio\":%d,"
               "\"qcom_recordable\":%d,\"qcom_onchip\":%d,\"qcom_large_buf\":%d,"
               "\"qcom_ion\":%d,\"qcom_ahb\":%d,\"qcom_reqd_sg\":%d,\"qcom_coopmat\":%d},\n",
               has_fp16 ? 1 : 0, has_dp4a ? 1 : 0, has_qperf ? 1 : 0, has_qprio ? 1 : 0,
               has_recq ? 1 : 0, has_onchip ? 1 : 0, has_largebuf ? 1 : 0,
               has_ion ? 1 : 0, has_ahb ? 1 : 0, has_reqd_sg ? 1 : 0, has_coopmat ? 1 : 0);
        printf("  \"bw_mib\": %.2f,\n", (double)bw_bytes / (1024.0 * 1024.0));
        printf("  \"bw_buf_half4_gbps\": %.2f, \"bw_buf_half4_med_us\": %.1f,\n",
               st_bw_buf.rate_value, st_bw_buf.median_us);
        printf("  \"bw_img2d_half4_gbps\": %.2f, \"bw_img2d_half4_med_us\": %.1f, \"img_vs_buf_ratio\": %.3f,\n",
               st_bw_img.rate_value, st_bw_img.median_us, img_vs_buf_ratio);
        printf("  \"stencil3x3_buf_gbps\": %.2f, \"stencil3x3_img2d_gbps\": %.2f, \"stencil_img_vs_buf_ratio\": %.3f,\n",
               st_s3_buf.rate_value, st_s3_img.rate_value, stencil_ratio);
        printf("  \"peak_fp16_gflops\": %.1f, \"peak_fp32_gflops\": %.1f,\n",
               st_fp16.rate_value, st_fp32.rate_value);
        printf("  \"peak_int8_giops\": %.1f, \"peak_int8_mode\": \"%s\",\n",
               st_int8.rate_value, int8_mode);
        printf("  \"launch_single_med_us\": %.2f, \"launch_single_p90_us\": %.2f,\n",
               st_lat1.median_us, st_lat1.p90_us);
        printf("  \"launch_batch64_med_us\": %.2f, \"launch_batch64_p90_us\": %.2f\n",
               st_lat64.median_us, st_lat64.p90_us);
        printf("}\n");
    } else {
        printf("=== Harmony Adreno / OpenCL Roofline Probe (Clean-Room Apache-2.0) ===\n");
        printf("Device      : %s (%s)\n", dev_name, dev_vendor);
        printf("OpenCL C    : %s | CUs=%u | Clock=%u MHz | MaxWG=%zu\n",
               cl_ver, max_cu, max_clk, max_wg);
        printf("Memory      : Global=%.1f MiB | MaxAlloc=%.1f MiB | Local=%.1f KiB | OnChipHPM=%.2f MiB\n",
               (double)global_mem / (1024.0 * 1024.0),
               (double)max_alloc / (1024.0 * 1024.0),
               (double)local_mem / 1024.0,
               (double)onchip_mem / (1024.0 * 1024.0));
        printf("Image2D     : support=%u | max=%zux%zu | probe=%.2f MiB (%zux%zu RGBA_HALF)\n",
               img_sup, img2d_max_w, img2d_max_h, (double)bw_bytes / (1024.0 * 1024.0), img_w, img_h);
        printf("Extensions  : fp16=%d dp4a=%d perf=%d prio=%d recq=%d onchip=%d largebuf=%d ion=%d ahb=%d reqd_sg=%d coopmat=%d\n",
               has_fp16 ? 1 : 0, has_dp4a ? 1 : 0, has_qperf ? 1 : 0, has_qprio ? 1 : 0,
               has_recq ? 1 : 0, has_onchip ? 1 : 0, has_largebuf ? 1 : 0,
               has_ion ? 1 : 0, has_ahb ? 1 : 0, has_reqd_sg ? 1 : 0, has_coopmat ? 1 : 0);
        printf("--- Roofline Results (warmup=%d, iters=%d) ---\n", warmup, iters);
        printf("BW  __global half4*     : %7.2f GB/s   (med=%7.1f us, min=%7.1f us)\n",
               st_bw_buf.rate_value, st_bw_buf.median_us, st_bw_buf.min_us);
        printf("BW  image2d read_imageh : %7.2f GB/s   (med=%7.1f us, min=%7.1f us) [%.2fx vs buf]\n",
               st_bw_img.rate_value, st_bw_img.median_us, st_bw_img.min_us, img_vs_buf_ratio);
        printf("3x3 __global half4*     : %7.2f GB/s   (med=%7.1f us, logical 9-tap)\n",
               st_s3_buf.rate_value, st_s3_buf.median_us);
        printf("3x3 image2d read_imageh : %7.2f GB/s   (med=%7.1f us, logical 9-tap) [%.2fx vs buf]\n",
               st_s3_img.rate_value, st_s3_img.median_us, stencil_ratio);
        printf("ALU FP16 (mad half4)    : %7.1f GFLOPS (%.2f TFLOPS, med=%.1f us)\n",
               st_fp16.rate_value, st_fp16.rate_value * 1e-3, st_fp16.median_us);
        printf("ALU FP32 (mad float4)   : %7.1f GFLOPS (%.2f TFLOPS, med=%.1f us)\n",
               st_fp32.rate_value, st_fp32.rate_value * 1e-3, st_fp32.median_us);
        printf("ALU INT8 (%-11s)  : %7.1f GIOPS  (%.2f TOPS,   med=%.1f us)\n",
               int8_mode, st_int8.rate_value, st_int8.rate_value * 1e-3, st_int8.median_us);
        printf("LAT single dispatch+sync: %7.2f us     (min=%6.2f us, p90=%6.2f us)\n",
               st_lat1.median_us, st_lat1.min_us, st_lat1.p90_us);
        printf("LAT batch64 amortized   : %7.2f us/k   (min=%6.2f us, p90=%6.2f us)\n",
               st_lat64.median_us, st_lat64.min_us, st_lat64.p90_us);
    }

    if (k_noop) cl.ReleaseKernel(k_noop);
    if (k_bw_buf) cl.ReleaseKernel(k_bw_buf);
    if (k_bw_img) cl.ReleaseKernel(k_bw_img);
    if (k_st_buf) cl.ReleaseKernel(k_st_buf);
    if (k_st_img) cl.ReleaseKernel(k_st_img);
    if (k_pk_fp16) cl.ReleaseKernel(k_pk_fp16);
    if (k_pk_fp32) cl.ReleaseKernel(k_pk_fp32);
    if (k_pk_int8) cl.ReleaseKernel(k_pk_int8);
    if (d_buf) cl.ReleaseMemObject(d_buf);
    if (d_img) cl.ReleaseMemObject(d_img);
    if (d_sink) cl.ReleaseMemObject(d_sink);
    if (prog_i8) cl.ReleaseProgram(prog_i8);
    cl.ReleaseProgram(prog_common);
    cl.ReleaseCommandQueue(queue);
    cl.ReleaseContext(ctx);
    ocl_api_close(&cl);
    return 0;
}
