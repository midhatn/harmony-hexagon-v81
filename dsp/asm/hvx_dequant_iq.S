/* hvx_dequant_iq.S - Hand-scheduled Hexagon v81 HVX 128B VLIW assembly kernels.
 *
 * Conventions:
 *   - Targeted at: -mv81 -mhvx -mhvx-length=128B (standard qf32/qf16, NO -mhvx-ieee-fp!)
 *   - Zero inner-loop stack spills, zero calls, zero frame bytes.
 *   - All v0..v31 and r0..r15 are caller-saved.
 *   - Max 1 vmem load + 1 vmem store per packet; vextract is isSolo; vmpy.sf->qf32 uses (mpy0,mpy1).
 */

    .text

/* ---------------------------------------------------------------------------
 * uint32_t q4_hvx_stream_read_v81(const void *ptr, uint32_t n_bytes);
 *   r0 = 128B-aligned pointer, r1 = byte count (multiple of 512)
 *   Streaming read with l2fetch 4 KB ahead. Zero stack spills.
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_stream_read_v81
    .type  q4_hvx_stream_read_v81, @function
q4_hvx_stream_read_v81:
{
    r2 = lsr(r1, #9)
    p0 = cmp.gtu(r1, #511)
    v0 = #0
    v1 = #0
}
{
    if (!p0) jumpr r31
    if (!p0) r0 = #0
    v2 = #0
    v3 = #0
}
{
    r3 = add(r0, #4096)
    r4 = ##0x02000001          /* width=512 (bits 31:16), height=1 (bits 15:0) */
    r5 = #512                  /* stride=512 */
}
{
    loop0(.Lstream_loop, r2)
}
    .falign
.Lstream_loop:
{
    v4 = vmem(r0+#0)
}
{
    v5 = vmem(r0+#1)
    v0 = vxor(v0, v4)
}
{
    v6 = vmem(r0+#2)
    v1 = vxor(v1, v5)
}
{
    v7 = vmem(r0+#3)
    v2 = vxor(v2, v6)
}
{
    r0 = add(r0, #512)
    l2fetch(r3, r5:4)
}
{
    r3 = add(r3, #512)
    v3 = vxor(v3, v7)
}:endloop0
{
    v0 = vxor(v0, v1)
    v2 = vxor(v2, v3)
    r6 = #0
}
{
    v0 = vxor(v0, v2)
}
{
    r0 = vextract(v0, r6)
}
{
    jumpr r31
}
    .size q4_hvx_stream_read_v81, .-q4_hvx_stream_read_v81


/* ---------------------------------------------------------------------------
 * uint32_t q4_hvx_stream_read_nt_v81(const void *ptr, uint32_t n_bytes);
 *   Non-temporal HVX streaming read (vmem:nt, NO l2fetch — 50.18 GB/s vs 44.4 GB/s).
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_stream_read_nt_v81
    .type  q4_hvx_stream_read_nt_v81, @function
q4_hvx_stream_read_nt_v81:
{
    r2 = lsr(r1, #9)
    p0 = cmp.gtu(r1, #511)
    v0 = #0
    v1 = #0
}
{
    if (!p0) jumpr r31
    if (!p0) r0 = #0
    v2 = #0
    v3 = #0
}
{
    loop0(.Lstream_nt_loop, r2)
}
    .falign
.Lstream_nt_loop:
{
    v4 = vmem(r0+#0):nt
}
{
    v5 = vmem(r0+#1):nt
    v0 = vxor(v0, v4)
}
{
    v6 = vmem(r0+#2):nt
    v1 = vxor(v1, v5)
}
{
    v7 = vmem(r0+#3):nt
    v2 = vxor(v2, v6)
    r0 = add(r0, #512)
}
{
    v3 = vxor(v3, v7)
}:endloop0
{
    v0 = vxor(v0, v1)
    v2 = vxor(v2, v3)
    r6 = #0
}
{
    v0 = vxor(v0, v2)
}
{
    r0 = vextract(v0, r6)
}
{
    jumpr r31
}
    .size q4_hvx_stream_read_nt_v81, .-q4_hvx_stream_read_nt_v81


/* ---------------------------------------------------------------------------
 * void q4_hvx_vgather_u32_v81(uint32_t *dst_vtcm, const uint32_t *lut_vtcm,
 *                             uint32_t lut_mask_bytes, const uint32_t *byte_offsets,
 *                             uint32_t n_vecs);
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_vgather_u32_v81
    .type  q4_hvx_vgather_u32_v81, @function
q4_hvx_vgather_u32_v81:
{
    p0 = cmp.gtu(r4, #0)
    if (!p0.new) jumpr:nt r31
    m0 = r2
}
{
    loop0(.Lvg_loop, r4)
}
    .falign
.Lvg_loop:
{
    v4 = vmem(r3++#1)
}
{
    vtmp.w = vgather(r1, m0, v4.w).w
    vmem(r0++#1) = vtmp.new
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_vgather_u32_v81, .-q4_hvx_vgather_u32_v81


/* ---------------------------------------------------------------------------
 * int32_t q4_hvx_dot_i8_i8_v81(const int8_t *a, const int8_t *b, uint32_t n_bytes);
 *   r0 = a (128B aligned), r1 = b (128B aligned), r2 = n_bytes (multiple of 128)
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_dot_i8_i8_v81
    .type  q4_hvx_dot_i8_i8_v81, @function
q4_hvx_dot_i8_i8_v81:
{
    r3 = lsr(r2, #7)
    p0 = cmp.gtu(r2, #127)
    v0 = #0
}
{
    if (!p0) jumpr r31
    if (!p0) r0 = #0
}
{
    v4 = vmem(r0++#1)
    r3 = add(r3, #-1)
}
{
    v5 = vmem(r1++#1)
    p0 = cmp.gtu(r3, #0)
    if (!p0.new) jump:nt .Ldi8_tail
}
{
    loop0(.Ldi8_loop, r3)
}
    .falign
.Ldi8_loop:
{
    v6 = vmem(r0++#1)
    v0.w += vrmpy(v4.b, v5.b)
}
{
    v5 = vmem(r1++#1)
    v4 = v6
}:endloop0
.Ldi8_tail:
{
    v0.w += vrmpy(v4.b, v5.b)
    r6 = #64
}
{
    v1 = vror(v0, r6)
    r6 = #32
}
{
    v0.w = vadd(v0.w, v1.w)
}
{
    v1 = vror(v0, r6)
    r6 = #16
}
{
    v0.w = vadd(v0.w, v1.w)
}
{
    v1 = vror(v0, r6)
    r6 = #8
}
{
    v0.w = vadd(v0.w, v1.w)
}
{
    v1 = vror(v0, r6)
    r6 = #4
}
{
    v0.w = vadd(v0.w, v1.w)
}
{
    v1 = vror(v0, r6)
    r6 = #0
}
{
    v0.w = vadd(v0.w, v1.w)
}
{
    r0 = vextract(v0, r6)
}
{
    jumpr r31
}
    .size q4_hvx_dot_i8_i8_v81, .-q4_hvx_dot_i8_i8_v81


/* ---------------------------------------------------------------------------
 * int32_t q4_hvx_dot_i8_i8_nop_v81(const int8_t *a, const int8_t *b, uint32_t n_bytes);
 *   Conservative NOP-padded variant for Q4_STEP_FLAG_NOP_PERTURB hazard checking (#23 3d).
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_dot_i8_i8_nop_v81
    .type  q4_hvx_dot_i8_i8_nop_v81, @function
q4_hvx_dot_i8_i8_nop_v81:
{
    r3 = lsr(r2, #7)
    p0 = cmp.gtu(r2, #127)
    v0 = #0
}
{
    if (!p0) jumpr r31
    if (!p0) r0 = #0
}
{
    loop0(.Ldi8_nop_loop, r3)
}
    .falign
.Ldi8_nop_loop:
{
    v4 = vmem(r0++#1)
}
{
    nop
}
{
    v5 = vmem(r1++#1)
}
{
    nop
}
{
    v0.w += vrmpy(v4.b, v5.b)
}
{
    nop
}:endloop0
{
    r6 = #64
}
{
    v1 = vror(v0, r6)
    r6 = #32
}
{
    v0.w = vadd(v0.w, v1.w)
}
{
    v1 = vror(v0, r6)
    r6 = #16
}
{
    v0.w = vadd(v0.w, v1.w)
}
{
    v1 = vror(v0, r6)
    r6 = #8
}
{
    v0.w = vadd(v0.w, v1.w)
}
{
    v1 = vror(v0, r6)
    r6 = #4
}
{
    v0.w = vadd(v0.w, v1.w)
}
{
    v1 = vror(v0, r6)
    r6 = #0
}
{
    v0.w = vadd(v0.w, v1.w)
}
{
    r0 = vextract(v0, r6)
}
{
    jumpr r31
}
    .size q4_hvx_dot_i8_i8_nop_v81, .-q4_hvx_dot_i8_i8_nop_v81


/* ---------------------------------------------------------------------------
 * int32_t q4_hvx_dot_u8_i8_v81(const uint8_t *a_u8, const int8_t *b_i8, uint32_t n_bytes);
 *   r0 = a_u8 (128B aligned), r1 = b_i8 (128B aligned), r2 = n_bytes (multiple of 128)
 *   Zero-bias unsigned-by-signed vrmpy(Vu.ub, Vv.b) -> INT32 dot product.
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_dot_u8_i8_v81
    .type  q4_hvx_dot_u8_i8_v81, @function
q4_hvx_dot_u8_i8_v81:
{
    r3 = lsr(r2, #7)
    p0 = cmp.gtu(r2, #127)
    v0 = #0
}
{
    if (!p0) jumpr r31
    if (!p0) r0 = #0
}
{
    v4 = vmem(r0++#1)
    r3 = add(r3, #-1)
}
{
    v5 = vmem(r1++#1)
    p0 = cmp.gtu(r3, #0)
    if (!p0.new) jump:nt .Ldu8_tail
}
{
    loop0(.Ldu8_loop, r3)
}
    .falign
.Ldu8_loop:
{
    v6 = vmem(r0++#1)
    v0.w += vrmpy(v4.ub, v5.b)
}
{
    v5 = vmem(r1++#1)
    v4 = v6
}:endloop0
.Ldu8_tail:
{
    v0.w += vrmpy(v4.ub, v5.b)
    r6 = #64
}
{
    v1 = vror(v0, r6)
    r6 = #32
}
{
    v0.w = vadd(v0.w, v1.w)
}
{
    v1 = vror(v0, r6)
    r6 = #16
}
{
    v0.w = vadd(v0.w, v1.w)
}
{
    v1 = vror(v0, r6)
    r6 = #8
}
{
    v0.w = vadd(v0.w, v1.w)
}
{
    v1 = vror(v0, r6)
    r6 = #4
}
{
    v0.w = vadd(v0.w, v1.w)
}
{
    v1 = vror(v0, r6)
    r6 = #0
}
{
    v0.w = vadd(v0.w, v1.w)
}
{
    r0 = vextract(v0, r6)
}
{
    jumpr r31
}
    .size q4_hvx_dot_u8_i8_v81, .-q4_hvx_dot_u8_i8_v81


/* ---------------------------------------------------------------------------
 * void q4_hvx_dot_i8_g64_pairs_v81(const int8_t *w, const int8_t *x,
 *                                  uint32_t n_vecs, int32_t *out_dots);
 *   For each 128B vector k in 0..n_vecs-1, computes TWO exact group-64 int32 dots:
 *     out_dots[2*k+0] = dot(w[128k .. +63], x[128k .. +63])
 *     out_dots[2*k+1] = dot(w[128k+64 .. +127], x[128k+64 .. +127])
 *   Stops horizontal reduction at #32 (before #64) and extracts offsets 0 & 64!
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_dot_i8_g64_pairs_v81
    .type  q4_hvx_dot_i8_g64_pairs_v81, @function
q4_hvx_dot_i8_g64_pairs_v81:
{
    p0 = cmp.gtu(r2, #0)
    if (!p0.new) jumpr:nt r31
    r4 = #32
    r5 = #16
}
{
    r6 = #8
    r7 = #4
    r8 = #0
    r9 = #64
}
{
    r14 = lsr(r2, #1)
    p0 = cmp.gtu(r2, #1)
    if (!p0.new) jump:nt .Ldi8_g64_odd
}
{
    loop0(.Ldi8_g64_loop2, r14)
}
    .falign
.Ldi8_g64_loop2:
{
    v4 = vmem(r0++#1)
}
{
    v5.cur = vmem(r1++#1)
    v0.w = vrmpy(v4.b, v5.b)
}
{
    v6 = vmem(r0++#1)
    v1 = vror(v0, r4)
}
{
    v7.cur = vmem(r1++#1)
    v2.w = vrmpy(v6.b, v7.b)
    v0.w = vadd(v0.w, v1.w)
}
{
    v3 = vror(v2, r4)
}
{
    v2.w = vadd(v2.w, v3.w)
    v1 = vror(v0, r5)
}
{
    v0.w = vadd(v0.w, v1.w)
    v3 = vror(v2, r5)
}
{
    v2.w = vadd(v2.w, v3.w)
    v1 = vror(v0, r6)
}
{
    v0.w = vadd(v0.w, v1.w)
    v3 = vror(v2, r6)
}
{
    v2.w = vadd(v2.w, v3.w)
    v1 = vror(v0, r7)
}
{
    v0.w = vadd(v0.w, v1.w)
    v3 = vror(v2, r7)
}
{
    v2.w = vadd(v2.w, v3.w)
}
{
    r10 = vextract(v0, r8)
}
{
    r11 = vextract(v0, r9)
}
{
    r12 = vextract(v2, r8)
}
{
    r13 = vextract(v2, r9)
}
{
    memw(r3+#0) = r10
    memw(r3+#4) = r11
}
{
    memw(r3+#8) = r12
    memw(r3+#12) = r13
    r3 = add(r3, #16)
}:endloop0
.Ldi8_g64_odd:
{
    p0 = tstbit(r2, #0)
    if (!p0.new) jumpr:t r31
}
{
    v4 = vmem(r0+#0)
}
{
    v5.cur = vmem(r1+#0)
    v0.w = vrmpy(v4.b, v5.b)
}
{
    v1 = vror(v0, r4)
}
{
    v0.w = vadd(v0.w, v1.w)
}
{
    v1 = vror(v0, r5)
}
{
    v0.w = vadd(v0.w, v1.w)
}
{
    v1 = vror(v0, r6)
}
{
    v0.w = vadd(v0.w, v1.w)
}
{
    v1 = vror(v0, r7)
}
{
    v0.w = vadd(v0.w, v1.w)
}
{
    r10 = vextract(v0, r8)
}
{
    r11 = vextract(v0, r9)
}
{
    memw(r3+#0) = r10
    memw(r3+#4) = r11
    jumpr r31
}
    .size q4_hvx_dot_i8_g64_pairs_v81, .-q4_hvx_dot_i8_g64_pairs_v81


/* ---------------------------------------------------------------------------
 * void q4_hvx_dot_u8_g64_pairs_v81(const uint8_t *w_u8, const int8_t *x_i8,
 *                                  uint32_t n_vecs, int32_t *out_dots);
 *   Same paired group-64 reduction with unsigned weights x signed activations.
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_dot_u8_g64_pairs_v81
    .type  q4_hvx_dot_u8_g64_pairs_v81, @function
q4_hvx_dot_u8_g64_pairs_v81:
{
    p0 = cmp.gtu(r2, #0)
    if (!p0.new) jumpr:nt r31
    r4 = #32
    r5 = #16
}
{
    r6 = #8
    r7 = #4
    r8 = #0
    r9 = #64
}
{
    loop0(.Ldu8_g64_loop, r2)
}
    .falign
.Ldu8_g64_loop:
{
    v4 = vmem(r0++#1)
}
{
    v5.cur = vmem(r1++#1)
    v0.w = vrmpy(v4.ub, v5.b)
}
{
    v1 = vror(v0, r4)
}
{
    v0.w = vadd(v0.w, v1.w)
}
{
    v1 = vror(v0, r5)
}
{
    v0.w = vadd(v0.w, v1.w)
}
{
    v1 = vror(v0, r6)
}
{
    v0.w = vadd(v0.w, v1.w)
}
{
    v1 = vror(v0, r7)
}
{
    v0.w = vadd(v0.w, v1.w)
}
{
    r10 = vextract(v0, r8)
}
{
    r11 = vextract(v0, r9)
}
{
    memw(r3+#0) = r10
    memw(r3+#4) = r11
    r3 = add(r3, #8)
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_dot_u8_g64_pairs_v81, .-q4_hvx_dot_u8_g64_pairs_v81


/* ---------------------------------------------------------------------------
 * float q4_hvx_dot_f16_f16_v81(const uint16_t *a, const uint16_t *b, uint32_t n_elems);
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_dot_f16_f16_v81
    .type  q4_hvx_dot_f16_f16_v81, @function
q4_hvx_dot_f16_f16_v81:
{
    r3 = lsr(r2, #6)
    p0 = cmp.gtu(r2, #63)
    v0 = #0
    v1 = #0
}
{
    if (!p0) jumpr r31
    if (!p0) r0 = #0
}
{
    loop0(.Ldf16_loop, r3)
}
    .falign
.Ldf16_loop:
{
    v4 = vmem(r0++#1)
}
{
    v5.cur = vmem(r1++#1)
    v7:6.qf32 = vmpy(v4.hf, v5.hf)
}
{
    v0.qf32 = vadd(v0.qf32, v6.qf32)
    v1.qf32 = vadd(v1.qf32, v7.qf32)
}:endloop0
    /* NG-ISA-11: normalize both qf32 accumulators to sf BEFORE merge & vror tree! */
{
    v0.sf = v0.qf32
}
{
    v1.sf = v1.qf32
}
{
    v0.qf32 = vadd(v0.sf, v1.sf)
    r6 = #64
}
{
    v0.sf = v0.qf32
}
{
    v1 = vror(v0, r6)
    r6 = #32
}
{
    v0.qf32 = vadd(v0.sf, v1.sf)
}
{
    v0.sf = v0.qf32
}
{
    v1 = vror(v0, r6)
    r6 = #16
}
{
    v0.qf32 = vadd(v0.sf, v1.sf)
}
{
    v0.sf = v0.qf32
}
{
    v1 = vror(v0, r6)
    r6 = #8
}
{
    v0.qf32 = vadd(v0.sf, v1.sf)
}
{
    v0.sf = v0.qf32
}
{
    v1 = vror(v0, r6)
    r6 = #4
}
{
    v0.qf32 = vadd(v0.sf, v1.sf)
}
{
    v0.sf = v0.qf32
}
{
    v1 = vror(v0, r6)
    r6 = #0
}
{
    v0.qf32 = vadd(v0.sf, v1.sf)
}
{
    v0.sf = v0.qf32
}
{
    r0 = vextract(v0, r6)
}
{
    jumpr r31
}
    .size q4_hvx_dot_f16_f16_v81, .-q4_hvx_dot_f16_f16_v81


/* ---------------------------------------------------------------------------
 * float q4_hvx_dot_bf16_bf16_v81(const uint16_t *a, const uint16_t *b, uint32_t n_elems);
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_dot_bf16_bf16_v81
    .type  q4_hvx_dot_bf16_bf16_v81, @function
q4_hvx_dot_bf16_bf16_v81:
{
    r3 = lsr(r2, #6)
    p0 = cmp.gtu(r2, #63)
    v0 = #0
    v1 = #0
}
{
    if (!p0) jumpr r31
    if (!p0) r0 = #0
    r7 = #16
}
{
    loop0(.Ldbf16_loop, r3)
}
    .falign
.Ldbf16_loop:
{
    v4 = vmem(r0++#1)
}
{
    v5 = vmem(r1++#1)
    v7:6.uw = vzxt(v4.uh)
}
{
    v9:8.uw = vzxt(v5.uh)
    v6.w = vasl(v6.w, r7)
    v7.w = vasl(v7.w, r7)
}
{
    v8.w = vasl(v8.w, r7)
    v9.w = vasl(v9.w, r7)
}
{
    v10.qf32 = vmpy(v6.sf, v8.sf)
}
{
    v11.qf32 = vmpy(v7.sf, v9.sf)
    v0.qf32 = vadd(v0.qf32, v10.qf32)
}
{
    v1.qf32 = vadd(v1.qf32, v11.qf32)
}:endloop0
    /* NG-ISA-11: normalize both qf32 accumulators to sf BEFORE merge & vror tree! */
{
    v0.sf = v0.qf32
}
{
    v1.sf = v1.qf32
}
{
    v0.qf32 = vadd(v0.sf, v1.sf)
    r6 = #64
}
{
    v0.sf = v0.qf32
}
{
    v1 = vror(v0, r6)
    r6 = #32
}
{
    v0.qf32 = vadd(v0.sf, v1.sf)
}
{
    v0.sf = v0.qf32
}
{
    v1 = vror(v0, r6)
    r6 = #16
}
{
    v0.qf32 = vadd(v0.sf, v1.sf)
}
{
    v0.sf = v0.qf32
}
{
    v1 = vror(v0, r6)
    r6 = #8
}
{
    v0.qf32 = vadd(v0.sf, v1.sf)
}
{
    v0.sf = v0.qf32
}
{
    v1 = vror(v0, r6)
    r6 = #4
}
{
    v0.qf32 = vadd(v0.sf, v1.sf)
}
{
    v0.sf = v0.qf32
}
{
    v1 = vror(v0, r6)
    r6 = #0
}
{
    v0.qf32 = vadd(v0.sf, v1.sf)
}
{
    v0.sf = v0.qf32
}
{
    r0 = vextract(v0, r6)
}
{
    jumpr r31
}
    .size q4_hvx_dot_bf16_bf16_v81, .-q4_hvx_dot_bf16_bf16_v81


/* ---------------------------------------------------------------------------
 * float q4_hvx_dot_f32_f32_v81(const float *a, const float *b, uint32_t n_elems);
 *   r0 = a (128B aligned), r1 = b (128B aligned), r2 = n_elems (multiple of 32)
 *   Software-pipelined standard qf32 dot product (32 FP32 MACs / 2 cycles!).
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_dot_f32_f32_v81
    .type  q4_hvx_dot_f32_f32_v81, @function
q4_hvx_dot_f32_f32_v81:
{
    r3 = lsr(r2, #5)
    p0 = cmp.gtu(r2, #31)
    v0 = #0
}
{
    if (!p0) jumpr r31
    if (!p0) r0 = #0
}
{
    v4 = vmem(r0++#1)
    r3 = add(r3, #-1)
}
{
    v5 = vmem(r1++#1)
    p0 = cmp.gtu(r3, #0)
    if (!p0.new) jump:nt .Ldf32_tail
}
{
    v6.qf32 = vmpy(v4.sf, v5.sf)
    v4 = vmem(r0++#1)
    r3 = add(r3, #-1)
}
{
    v5 = vmem(r1++#1)
    p0 = cmp.gtu(r3, #0)
    if (!p0.new) jump:nt .Ldf32_tail2
}
{
    loop0(.Ldf32_loop, r3)
}
    .falign
.Ldf32_loop:
{
    v0.qf32 = vadd(v0.qf32, v6.qf32)
    v6.qf32 = vmpy(v4.sf, v5.sf)
    v4 = vmem(r0++#1)
}
{
    v5 = vmem(r1++#1)
}:endloop0
.Ldf32_tail2:
{
    v0.qf32 = vadd(v0.qf32, v6.qf32)
}
.Ldf32_tail:
{
    v6.qf32 = vmpy(v4.sf, v5.sf)
}
{
    v0.qf32 = vadd(v0.qf32, v6.qf32)
    r6 = #64
}
    /* NG-ISA-11: normalize qf32 -> sf BEFORE horizontal vror tree! */
{
    v0.sf = v0.qf32
}
{
    v1 = vror(v0, r6)
    r6 = #32
}
{
    v0.qf32 = vadd(v0.sf, v1.sf)
}
{
    v0.sf = v0.qf32
}
{
    v1 = vror(v0, r6)
    r6 = #16
}
{
    v0.qf32 = vadd(v0.sf, v1.sf)
}
{
    v0.sf = v0.qf32
}
{
    v1 = vror(v0, r6)
    r6 = #8
}
{
    v0.qf32 = vadd(v0.sf, v1.sf)
}
{
    v0.sf = v0.qf32
}
{
    v1 = vror(v0, r6)
    r6 = #4
}
{
    v0.qf32 = vadd(v0.sf, v1.sf)
}
{
    v0.sf = v0.qf32
}
{
    v1 = vror(v0, r6)
    r6 = #0
}
{
    v0.qf32 = vadd(v0.sf, v1.sf)
}
{
    v0.sf = v0.qf32
}
{
    r0 = vextract(v0, r6)
}
{
    jumpr r31
}
    .size q4_hvx_dot_f32_f32_v81, .-q4_hvx_dot_f32_f32_v81


/* ---------------------------------------------------------------------------
 * int32_t q4_hvx_xnor_popcnt_w1_v81(const uint8_t *w_bits, const uint8_t *x_bits,
 *                                   uint32_t n_bytes);
 *   r0 = w_bits (128B aligned), r1 = x_bits (128B aligned), r2 = n_bytes (mult 128)
 *   Returns (n_bytes * 8) - 2 * popcount(w_bits ^ x_bits) for 63.6 MB 1-bit lm_head!
 *   1,024 binary weights per iteration via vxor + vpopcount(v.h) + vdmpy(v.h, #1).
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_xnor_popcnt_w1_v81
    .type  q4_hvx_xnor_popcnt_w1_v81, @function
q4_hvx_xnor_popcnt_w1_v81:
{
    r3 = lsr(r2, #7)
    p0 = cmp.gtu(r2, #127)
    v0 = #0
}
{
    if (!p0) jumpr r31
    if (!p0) r0 = #0
    r4 = ##0x00010001
}
{
    r5 = asl(r2, #3)           /* total_bits = n_bytes * 8 */
    v2 = vsplat(r4)            /* 0x00010001: sums adjacent hword popcounts */
}
{
    loop0(.Lw1_loop, r3)
}
    .falign
.Lw1_loop:
{
    v4 = vmem(r0++#1)
}
{
    v5.cur = vmem(r1++#1)
    v6 = vxor(v4, v5)
}
{
    v7.h = vpopcount(v6.h)
}
{
    v0.w += vrmpy(v7.ub, v2.b) /* hi byte of each hword popcount [0..16] is 0! */
}:endloop0
{
    r6 = #64
}
{
    v1 = vror(v0, r6)
    r6 = #32
}
{
    v0.w = vadd(v0.w, v1.w)
}
{
    v1 = vror(v0, r6)
    r6 = #16
}
{
    v0.w = vadd(v0.w, v1.w)
}
{
    v1 = vror(v0, r6)
    r6 = #8
}
{
    v0.w = vadd(v0.w, v1.w)
}
{
    v1 = vror(v0, r6)
    r6 = #4
}
{
    v0.w = vadd(v0.w, v1.w)
}
{
    v1 = vror(v0, r6)
    r6 = #0
}
{
    v0.w = vadd(v0.w, v1.w)
}
{
    r7 = vextract(v0, r6)
}
{
    r7 = asl(r7, #1)
}
{
    r0 = sub(r5, r7)
    jumpr r31
}
    .size q4_hvx_xnor_popcnt_w1_v81, .-q4_hvx_xnor_popcnt_w1_v81


/* ---------------------------------------------------------------------------
 * void q4_hvx_unpack_q4_0_i8_v81(int8_t *dst_i8, const uint8_t *src_qs, uint32_t n_bytes_in);
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_unpack_q4_0_i8_v81
    .type  q4_hvx_unpack_q4_0_i8_v81, @function
q4_hvx_unpack_q4_0_i8_v81:
{
    r3 = lsr(r2, #7)
    p0 = cmp.gtu(r2, #127)
    if (!p0.new) jumpr:nt r31
}
{
    r4 = ##0x0F0F0F0F
    r6 = #4
}
{
    r5 = ##0x08080808
    v2 = vsplat(r4)
}
{
    v3 = vsplat(r5)
    loop0(.Lq4_loop, r3)
}
    .falign
.Lq4_loop:
{
    v4 = vmem(r1++#1)
}
{
    v5 = vand(v4, v2)
    v6.uh = vlsr(v4.uh, r6)
}
{
    v6 = vand(v6, v2)
    v5.b = vsub(v5.b, v3.b)
}
{
    v6.b = vsub(v6.b, v3.b)
    vmem(r0++#1) = v5
}
{
    vmem(r0++#1) = v6
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_unpack_q4_0_i8_v81, .-q4_hvx_unpack_q4_0_i8_v81


/* ---------------------------------------------------------------------------
 * Zero-vshuff Zero-vgather TILE32 Unpackers (Q4_LAYOUT_HVX_TILE32)
 *   W4: 128B -> 256 uint8 (v0=lo[0..127], v1=hi[0..127])
 *   W2: 128B -> 512 uint8 (v0..v3 = 2-bit slices 0,2,4,6)
 *   W3: 128B lo + 128B hi -> 512 uint8 (odd_row shifts hi >> 4)
 *   W6: 256B lo4 + 128B hi2 -> 512 uint8
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_unpack_tile32_w4_u8_v81
    .type  q4_hvx_unpack_tile32_w4_u8_v81, @function
q4_hvx_unpack_tile32_w4_u8_v81:
{
    v4 = vmem(r1+#0)
    r2 = ##0x0F0F0F0F
    r3 = #4
}
{
    v2 = vsplat(r2)
    v6.uh = vlsr(v4.uh, r3)
}
{
    v5 = vand(v4, v2)
    v6 = vand(v6, v2)
}
{
    vmem(r0+#0) = v5
}
{
    vmem(r0+#1) = v6
    jumpr r31
}
    .size q4_hvx_unpack_tile32_w4_u8_v81, .-q4_hvx_unpack_tile32_w4_u8_v81


    .p2align 5
    .globl q4_hvx_unpack_tile32_w2_u8_v81
    .type  q4_hvx_unpack_tile32_w2_u8_v81, @function
q4_hvx_unpack_tile32_w2_u8_v81:
{
    v4 = vmem(r1+#0)
    r2 = ##0x03030303
    r3 = #2
}
{
    v2 = vsplat(r2)
    r4 = #4
    r5 = #6
}
{
    v5 = vand(v4, v2)
    v6.uh = vlsr(v4.uh, r3)
}
{
    v7.uh = vlsr(v4.uh, r4)
    v6 = vand(v6, v2)
    vmem(r0+#0) = v5
}
{
    v8.uh = vlsr(v4.uh, r5)
    v7 = vand(v7, v2)
    vmem(r0+#1) = v6
}
{
    v8 = vand(v8, v2)
    vmem(r0+#2) = v7
}
{
    vmem(r0+#3) = v8
    jumpr r31
}
    .size q4_hvx_unpack_tile32_w2_u8_v81, .-q4_hvx_unpack_tile32_w2_u8_v81


/* void q4_hvx_unpack_tile32_w3_u8_v81(uint8_t *dst_512u8, const uint8_t *src_lo_128b,
 *                                     const uint8_t *src_hi_128b, uint32_t odd_row); */
    .p2align 5
    .globl q4_hvx_unpack_tile32_w3_u8_v81
    .type  q4_hvx_unpack_tile32_w3_u8_v81, @function
q4_hvx_unpack_tile32_w3_u8_v81:
{
    v4 = vmem(r1+#0)
    r4 = ##0x03030303
    p0 = cmp.gtu(r3, #0)
}
{
    v10 = vmem(r2+#0)
    r5 = ##0x04040404
    r6 = #4
}
{
    v2 = vsplat(r4)            /* mask 0x03 */
    v3 = vsplat(r5)            /* mask 0x04 */
    r7 = #2
    r8 = #1
}
{
    if (!p0) jump .Lw3_even
}
{
    v10.uh = vlsr(v10.uh, r6)  /* odd row: shift hi nibble down into bits [3:0] */
}
.Lw3_even:
{
    r9 = #6
    v5 = vand(v4, v2)          /* seg0 lo */
    v11.h = vasl(v10.h, r7)    /* bit0 -> bit2 */
}
{
    v11 = vand(v11, v3)
    v6.uh = vlsr(v4.uh, r7)    /* seg1 lo */
    v12.h = vasl(v10.h, r8)    /* bit1 -> bit2 */
}
{
    v5 = vor(v5, v11)
    v6 = vand(v6, v2)
    v12 = vand(v12, v3)
}
{
    v6 = vor(v6, v12)
    v7.uh = vlsr(v4.uh, r6)    /* seg2 lo */
    v13 = vand(v10, v3)        /* bit2 already at bit2 */
    vmem(r0+#0) = v5
}
{
    v7 = vand(v7, v2)
    v8.uh = vlsr(v4.uh, r9)    /* seg3 lo */
    v14.uh = vlsr(v10.uh, r8)  /* bit3 -> bit2 */
    vmem(r0+#1) = v6
}
{
    v7 = vor(v7, v13)
    v8 = vand(v8, v2)
    v14 = vand(v14, v3)
}
{
    v8 = vor(v8, v14)
    vmem(r0+#2) = v7
}
{
    vmem(r0+#3) = v8
    jumpr r31
}
    .size q4_hvx_unpack_tile32_w3_u8_v81, .-q4_hvx_unpack_tile32_w3_u8_v81


/* void q4_hvx_unpack_tile32_w6_u8_v81(uint8_t *dst_512u8, const uint8_t *src_lo_256b,
 *                                     const uint8_t *src_hi_128b); */
    .p2align 5
    .globl q4_hvx_unpack_tile32_w6_u8_v81
    .type  q4_hvx_unpack_tile32_w6_u8_v81, @function
q4_hvx_unpack_tile32_w6_u8_v81:
{
    v4 = vmem(r1+#0)           /* lo4 for seg 0, 1 */
    r3 = ##0x0F0F0F0F
    r5 = #4
}
{
    v5 = vmem(r1+#1)           /* lo4 for seg 2, 3 */
    r4 = ##0x30303030
    r6 = #2
}
{
    v10 = vmem(r2+#0)          /* hi2 for seg 0..3 */
    v2 = vsplat(r3)            /* 0x0F */
    v3 = vsplat(r4)            /* 0x30 */
}
{
    v6 = vand(v4, v2)          /* seg0 lo */
    v11.h = vasl(v10.h, r5)    /* hi[1:0] -> [5:4] */
    v7.uh = vlsr(v4.uh, r5)    /* seg1 lo */
}
{
    v11 = vand(v11, v3)
    v7 = vand(v7, v2)
    v12.h = vasl(v10.h, r6)    /* hi[3:2] -> [5:4] */
}
{
    v6 = vor(v6, v11)
    v12 = vand(v12, v3)
    v8 = vand(v5, v2)          /* seg2 lo */
}
{
    v7 = vor(v7, v12)
    v13 = vand(v10, v3)        /* hi[5:4] already at [5:4] */
    v9.uh = vlsr(v5.uh, r5)    /* seg3 lo */
    vmem(r0+#0) = v6
}
{
    v8 = vor(v8, v13)
    v9 = vand(v9, v2)
    v14.uh = vlsr(v10.uh, r6)  /* hi[7:6] -> [5:4] */
    vmem(r0+#1) = v7
}
{
    v14 = vand(v14, v3)
    vmem(r0+#2) = v8
}
{
    v9 = vor(v9, v14)
}
{
    vmem(r0+#3) = v9
    jumpr r31
}
    .size q4_hvx_unpack_tile32_w6_u8_v81, .-q4_hvx_unpack_tile32_w6_u8_v81


/* ---------------------------------------------------------------------------
 * void q4_hvx_unpack_tile32_w4_f16_magic_v81(uint16_t *dst_256f16, const uint8_t *src_128b);
 *   0-ULP IEEE binary16 magic-bias unpack for uniform scale_exp_bias = +7 (128x):
 *     FP16(0x4801 | (q << 1)) + (-8.125h [0xC810]) == (2*q - 15) / 128.0f EXACTLY!
 *   r0 = dst_256f16 (512B, 128B aligned), r1 = src_128b (128B aligned)
 *   Outputs linear order: [0..127] from low nibbles, [128..255] from high nibbles!
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_unpack_tile32_w4_f16_magic_v81
    .type  q4_hvx_unpack_tile32_w4_f16_magic_v81, @function
q4_hvx_unpack_tile32_w4_f16_magic_v81:
{
    v4 = vmem(r1+#0)
    r2 = ##0x0F0F0F0F
    r6 = #4
}
{
    r3 = ##0x48014801          /* Q4_MAGIC_W4_OR = 0x4801 (exp=18 -> 8.0, LSB=1) */
    v2 = vsplat(r2)
    r7 = #1
}
{
    r4 = ##0xC810C810          /* Q4_MAGIC_W4_SUB_F16 = -8.125h (0-ULP Sterbenz!) */
    v14 = vsplat(r3)
    r5 = #-2                   /* interleave halfwords after vzxt (r0..r7 reg class) */
}
{
    v15 = vsplat(r4)
    v5 = vand(v4, v2)          /* lo nibbles [0..127] */
    v6.uh = vlsr(v4.uh, r6)
}
{
    v6 = vand(v6, v2)          /* hi nibbles [128..255] */
    v9:8.uh = vzxt(v5.ub)      /* v8=even bytes, v9=odd bytes */
}
{
    v11:10.uh = vzxt(v6.ub)    /* v10=even bytes, v11=odd bytes */
    v8.h = vasl(v8.h, r7)
    v9.h = vasl(v9.h, r7)
}
{
    v10.h = vasl(v10.h, r7)
    v11.h = vasl(v11.h, r7)
    v8 = vor(v8, v14)
    v9 = vor(v9, v14)
}
{
    v10 = vor(v10, v14)
    v11 = vor(v11, v14)
    v8.qf16 = vadd(v8.hf, v15.hf)
    v9.qf16 = vadd(v9.hf, v15.hf)
}
{
    v10.qf16 = vadd(v10.hf, v15.hf)
    v11.qf16 = vadd(v11.hf, v15.hf)
}
{
    v8.hf = v8.qf16
    v9.hf = v9.qf16
}
{
    v10.hf = v10.qf16
    v11.hf = v11.qf16
}
{
    v13:12 = vshuff(v9, v8, r5)   /* linear [0..63] in v12, [64..127] in v13 */
}
{
    v9:8 = vshuff(v11, v10, r5)   /* linear [128..191] in v8, [192..255] in v9 */
    vmem(r0+#0) = v12
}
{
    vmem(r0+#1) = v13
}
{
    vmem(r0+#2) = v8
}
{
    vmem(r0+#3) = v9
    jumpr r31
}
    .size q4_hvx_unpack_tile32_w4_f16_magic_v81, .-q4_hvx_unpack_tile32_w4_f16_magic_v81


/* ---------------------------------------------------------------------------
 * void q4_hvx_unpack_iq4nl_i8_v81(int8_t *dst_256i8, const uint8_t *src_128b,
 *                                 const int8_t *lut_128b);
 *   Zero-VTCM-gather register LUT unpack for GGML IQ4_NL / IQ4_XS (16 entries).
 *   r2 points to a 128B-aligned vector repeating kvalues_iq4nl[16] as int8 bytes
 *   packed for vlut32 (each byte repeated or 32-entry table in low 32 bytes).
 *   Uses vshuff/vlut32: Vd.b = vlut32(Vu.b, Vv.b, Rt) -> 128 lookups in 1 cycle!
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_unpack_iq4nl_i8_v81
    .type  q4_hvx_unpack_iq4nl_i8_v81, @function
q4_hvx_unpack_iq4nl_i8_v81:
{
    v4 = vmem(r1+#0)
    r3 = ##0x0F0F0F0F
    r4 = #4
}
{
    v3 = vmem(r2+#0)           /* plain 16B-replicated kvalues_iq4nl[128] */
    v2 = vsplat(r3)
    r5 = #0
    r6 = #-1
}
{
    v1:0 = vshuff(v3, v3, r6)  /* duplicate bytes [k0,k0,k1,k1,...] for vlut32 even/odd banks */
    v5 = vand(v4, v2)
}
{
    v6.uh = vlsr(v4.uh, r4)
    v7.b = vlut32(v5.b, v0.b, r5)
}
{
    v6 = vand(v6, v2)
    vmem(r0+#0) = v7
}
{
    v8.b = vlut32(v6.b, v0.b, r5)
}
{
    vmem(r0+#1) = v8
    jumpr r31
}
    .size q4_hvx_unpack_iq4nl_i8_v81, .-q4_hvx_unpack_iq4nl_i8_v81


/* ===========================================================================
 * Legacy GGML / HVX_PLANAR Vectorized Dots & Unpackers (#103 — 0 spills!)
 * =========================================================================== */

/* ---------------------------------------------------------------------------
 * void q4_hvx_dot_i8_g32_quads_v81(const int8_t *w, const int8_t *x,
 *                                  uint32_t n_vecs, int32_t *out_dots);
 *   For each 128B vector k in 0..n_vecs-1, writes 4 exact group-32 int32 dots.
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_dot_i8_g32_quads_v81
    .type  q4_hvx_dot_i8_g32_quads_v81, @function
q4_hvx_dot_i8_g32_quads_v81:
{
    p0 = cmp.gtu(r2, #0)
    if (!p0.new) jumpr:nt r31
    r4 = #16
    r5 = #8
}
{
    r6 = #4
    r7 = #0
    r8 = #32
    r9 = #64
}
{
    r10 = #96
    loop0(.Ldi8_g32_loop, r2)
}
    .falign
.Ldi8_g32_loop:
{
    v4 = vmem(r0++#1)
}
{
    v5.cur = vmem(r1++#1)
    v0.w = vrmpy(v4.b, v5.b)
}
{
    v1 = vror(v0, r4)
}
{
    v0.w = vadd(v0.w, v1.w)
}
{
    v1 = vror(v0, r5)
}
{
    v0.w = vadd(v0.w, v1.w)
}
{
    v1 = vror(v0, r6)
}
{
    v0.w = vadd(v0.w, v1.w)
}
{
    r12 = vextract(v0, r7)
}
{
    r13 = vextract(v0, r8)
}
{
    r14 = vextract(v0, r9)
}
{
    r15 = vextract(v0, r10)
}
{
    memw(r3+#0) = r12
    memw(r3+#4) = r13
}
{
    memw(r3+#8)  = r14
    memw(r3+#12) = r15
    r3 = add(r3, #16)
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_dot_i8_g32_quads_v81, .-q4_hvx_dot_i8_g32_quads_v81


/* ---------------------------------------------------------------------------
 * void q4_hvx_dot_u8_g32_quads_v81(const uint8_t *w_u8, const int8_t *x_i8,
 *                                  uint32_t n_vecs, int32_t *out_dots);
 *   Unsigned-weight x signed-act variant (Q4_K, Q5_K).
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_dot_u8_g32_quads_v81
    .type  q4_hvx_dot_u8_g32_quads_v81, @function
q4_hvx_dot_u8_g32_quads_v81:
{
    p0 = cmp.gtu(r2, #0)
    if (!p0.new) jumpr:nt r31
    r4 = #16
    r5 = #8
}
{
    r6 = #4
    r7 = #0
    r8 = #32
    r9 = #64
}
{
    r10 = #96
    loop0(.Ldu8_g32_loop, r2)
}
    .falign
.Ldu8_g32_loop:
{
    v4 = vmem(r0++#1)
}
{
    v5.cur = vmem(r1++#1)
    v0.w = vrmpy(v4.ub, v5.b)
}
{
    v1 = vror(v0, r4)
}
{
    v0.w = vadd(v0.w, v1.w)
}
{
    v1 = vror(v0, r5)
}
{
    v0.w = vadd(v0.w, v1.w)
}
{
    v1 = vror(v0, r6)
}
{
    v0.w = vadd(v0.w, v1.w)
}
{
    r12 = vextract(v0, r7)
}
{
    r13 = vextract(v0, r8)
}
{
    r14 = vextract(v0, r9)
}
{
    r15 = vextract(v0, r10)
}
{
    memw(r3+#0) = r12
    memw(r3+#4) = r13
}
{
    memw(r3+#8)  = r14
    memw(r3+#12) = r15
    r3 = add(r3, #16)
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_dot_u8_g32_quads_v81, .-q4_hvx_dot_u8_g32_quads_v81


/* ---------------------------------------------------------------------------
 * void q4_hvx_dot_i8_g16_octs_v81(const int8_t *w, const int8_t *x,
 *                                 uint32_t n_vecs, int32_t *out_dots);
 *   For each 128B vector k in 0..n_vecs-1, writes 8 exact group-16 int32 dots
 *   (Q6_K, IQ2_S, IQ2_XS, IQ1_M).
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_dot_i8_g16_octs_v81
    .type  q4_hvx_dot_i8_g16_octs_v81, @function
q4_hvx_dot_i8_g16_octs_v81:
{
    p0 = cmp.gtu(r2, #0)
    if (!p0.new) jumpr:nt r31
    r4 = #8
    r5 = #4
}
{
    r6 = #0
    r7 = #16
    r8 = #32
    r9 = #48
}
{
    r10 = #64
    r11 = #80
    loop0(.Ldi8_g16_loop, r2)
}
    .falign
.Ldi8_g16_loop:
{
    v4 = vmem(r0++#1)
}
{
    v5.cur = vmem(r1++#1)
    v0.w = vrmpy(v4.b, v5.b)
}
{
    v1 = vror(v0, r4)
}
{
    v0.w = vadd(v0.w, v1.w)
}
{
    v1 = vror(v0, r5)
}
{
    v0.w = vadd(v0.w, v1.w)
}
{
    r12 = vextract(v0, r6)
}
{
    r13 = vextract(v0, r7)
}
{
    r14 = vextract(v0, r8)
}
{
    r15 = vextract(v0, r9)
}
{
    memw(r3+#0) = r12
    memw(r3+#4) = r13
}
{
    memw(r3+#8)  = r14
    memw(r3+#12) = r15
    r14 = #96
    r15 = #112
}
{
    r12 = vextract(v0, r10)
}
{
    r13 = vextract(v0, r11)
}
{
    r14 = vextract(v0, r14)
}
{
    r15 = vextract(v0, r15)
}
{
    memw(r3+#16) = r12
    memw(r3+#20) = r13
}
{
    memw(r3+#24) = r14
    memw(r3+#28) = r15
    r3 = add(r3, #32)
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_dot_i8_g16_octs_v81, .-q4_hvx_dot_i8_g16_octs_v81


/* ---------------------------------------------------------------------------
 * float q4_hvx_dot_bf16_f32_v81(const uint16_t *w_bf16, const float *x_f32,
 *                               uint32_t n_elems);
 *   Exact FP32 qf32 dot product of BF16 weights with FP32 activations (0 act loss!).
 *   r0 = w_bf16 (128B aligned), r1 = x_f32 (128B aligned), r2 = n_elems (mult 64).
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_dot_bf16_f32_v81
    .type  q4_hvx_dot_bf16_f32_v81, @function
q4_hvx_dot_bf16_f32_v81:
{
    r3 = lsr(r2, #6)
    p0 = cmp.gtu(r2, #63)
    v0 = #0
    v1 = #0
}
{
    if (!p0) jumpr r31
    if (!p0) r0 = #0
    r4 = #16
    r5 = #-4
}
{
    loop0(.Ldbf32_loop, r3)
}
    .falign
.Ldbf32_loop:
{
    v4 = vmem(r0++#1)
}
{
    v8 = vmem(r1++#1)
    v7:6.uw = vzxt(v4.uh)
}
{
    v9 = vmem(r1++#1)
    v6.w = vasl(v6.w, r4)
    v7.w = vasl(v7.w, r4)
}
{
    v11:10 = vshuff(v7, v6, r5)    /* v10 = linear w[0..31], v11 = linear w[32..63] */
}
{
    v12.qf32 = vmpy(v10.sf, v8.sf)
}
{
    v13.qf32 = vmpy(v11.sf, v9.sf)
    v0.qf32 = vadd(v0.qf32, v12.qf32)
}
{
    v1.qf32 = vadd(v1.qf32, v13.qf32)
}:endloop0
    /* NG-ISA-11: normalize both qf32 accumulators to sf BEFORE merge & vror tree! */
{
    v0.sf = v0.qf32
}
{
    v1.sf = v1.qf32
}
{
    v0.qf32 = vadd(v0.sf, v1.sf)
    r6 = #64
}
{
    v0.sf = v0.qf32
}
{
    v1 = vror(v0, r6)
    r6 = #32
}
{
    v0.qf32 = vadd(v0.sf, v1.sf)
}
{
    v0.sf = v0.qf32
}
{
    v1 = vror(v0, r6)
    r6 = #16
}
{
    v0.qf32 = vadd(v0.sf, v1.sf)
}
{
    v0.sf = v0.qf32
}
{
    v1 = vror(v0, r6)
    r6 = #8
}
{
    v0.qf32 = vadd(v0.sf, v1.sf)
}
{
    v0.sf = v0.qf32
}
{
    v1 = vror(v0, r6)
    r6 = #4
}
{
    v0.qf32 = vadd(v0.sf, v1.sf)
}
{
    v0.sf = v0.qf32
}
{
    v1 = vror(v0, r6)
    r6 = #0
}
{
    v0.qf32 = vadd(v0.sf, v1.sf)
}
{
    v0.sf = v0.qf32
}
{
    r0 = vextract(v0, r6)
}
{
    jumpr r31
}
    .size q4_hvx_dot_bf16_f32_v81, .-q4_hvx_dot_bf16_f32_v81


/* ---------------------------------------------------------------------------
 * void q4_hvx_unpack_q4_0_blk_i8_v81(int8_t *dst_i8, const uint8_t *qs_128b,
 *                                    uint32_t n_blks);
 *   Each block = 128B qs (8 x 32-elem GGML Q4_0 blocks) -> 256 linear int8 (q-8).
 *   Deinterleaves 16B lo/hi halves per 32-elem block via vshuff(#-16)!
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_unpack_q4_0_blk_i8_v81
    .type  q4_hvx_unpack_q4_0_blk_i8_v81, @function
q4_hvx_unpack_q4_0_blk_i8_v81:
{
    p0 = cmp.gtu(r2, #0)
    if (!p0.new) jumpr:nt r31
    r3 = ##0x0F0F0F0F
    r4 = #4
}
{
    r5 = ##0x08080808
    r6 = #-16
    v2 = vsplat(r3)
}
{
    v3 = vsplat(r5)
    loop0(.Lq40b_loop, r2)
}
    .falign
.Lq40b_loop:
{
    v4 = vmem(r1++#1)
}
{
    v5 = vand(v4, v2)
    v6.uh = vlsr(v4.uh, r4)
}
{
    v6 = vand(v6, v2)
    v5.b = vsub(v5.b, v3.b)
}
{
    v6.b = vsub(v6.b, v3.b)
}
{
    v9:8 = vshuff(v6, v5, r6)      /* [lo0,hi0,lo1,hi1,lo2,hi2,lo3,hi3] | [lo4..hi7] */
}
{
    vmem(r0++#1) = v8
}
{
    vmem(r0++#1) = v9
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_unpack_q4_0_blk_i8_v81, .-q4_hvx_unpack_q4_0_blk_i8_v81


/* ---------------------------------------------------------------------------
 * void q4_hvx_unpack_q4_k_u8_v81(uint8_t *dst_u8, const uint8_t *qs_128b,
 *                                uint32_t n_blks);
 *   Each block = 128B qs (1 GGML Q4_K super-block of 256 elems) -> 256 linear u8 [0..15].
 *   Interleaves 32B lo/hi halves per 64-elem group via vshuff(#-32)!
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_unpack_q4_k_u8_v81
    .type  q4_hvx_unpack_q4_k_u8_v81, @function
q4_hvx_unpack_q4_k_u8_v81:
{
    p0 = cmp.gtu(r2, #0)
    if (!p0.new) jumpr:nt r31
    r3 = ##0x0F0F0F0F
    r4 = #4
}
{
    r5 = #-32
    v2 = vsplat(r3)
    loop0(.Lq4k_loop, r2)
}
    .falign
.Lq4k_loop:
{
    v4 = vmem(r1++#1)
}
{
    v5 = vand(v4, v2)
    v6.uh = vlsr(v4.uh, r4)
}
{
    v6 = vand(v6, v2)
}
{
    v9:8 = vshuff(v6, v5, r5)      /* [lo0,hi0,lo1,hi1] | [lo2,hi2,lo3,hi3] */
}
{
    vmem(r0++#1) = v8
}
{
    vmem(r0++#1) = v9
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_unpack_q4_k_u8_v81, .-q4_hvx_unpack_q4_k_u8_v81


/* ---------------------------------------------------------------------------
 * void q4_hvx_unpack_q5_k_u8_v81(uint8_t *dst_u8, const uint8_t *qs_128b,
 *                                const uint8_t *qh_128b, uint32_t n_blks);
 *   Unpacks n_blks (1..4) contiguous GGML Q5_K super-blocks from ONE 128B aligned
 *   qh vector (4 x 32B) + n_blks x 128B qs vectors -> n_blks x 256 linear u8 [0..31].
 *   100% PIC-clean: all bitmask vectors constructed in registers (zero .rodata loads).
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_unpack_q5_k_u8_v81
    .type  q4_hvx_unpack_q5_k_u8_v81, @function
q4_hvx_unpack_q5_k_u8_v81:
{
    p0 = cmp.gtu(r3, #0)
    if (!p0.new) jumpr:nt r31
    r4 = #4
    r5 = #-32
}
{
    r6 = #-64
    r7 = #32
    r8 = ##0x01010101
}
{
    r9 = ##0x02020202
    r10 = ##0x04040404
}
{
    r11 = ##0x08080808
    v20 = vsplat(r8)
    v21 = vsplat(r9)
}
{
    r12 = ##0x0F0F0F0F
    r13 = ##0x10101010
}
{
    v22 = vsplat(r10)
    v23 = vsplat(r11)
}
{
    v25:24 = vshuff(v21, v20, r5)  /* v24 = [0x01x32, 0x02x32, ...] */
    v2 = vmem(r2+#0)               /* qh[0..127] (4 blocks x 32B) */
}
{
    v27:26 = vshuff(v23, v22, r5)  /* v26 = [0x04x32, 0x08x32, ...] */
    v22 = vsplat(r12)              /* 0x0F */
    v23 = vsplat(r13)              /* 0x10 */
}
{
    v21:20 = vshuff(v26, v24, r6)  /* v20 = [0x01x32, 0x02x32, 0x04x32, 0x08x32] */
    v0 = #0
}
{
    v21.h = vasl(v20.h, r4)        /* v21 = [0x10x32, 0x20x32, 0x40x32, 0x80x32] */
    loop0(.Lq5k_loop, r3)
}
    .falign
.Lq5k_loop:
{
    v4 = vmem(r1++#1)
    v11:10 = vshuff(v2, v2, r5)    /* v10 = [q0, q0, q1, q1] */
}
{
    v5 = vand(v4, v22)
    v13:12 = vshuff(v10, v10, r6)  /* v12 = [q0 x 4] */
}
{
    v6.uh = vlsr(v4.uh, r4)
    v14 = vand(v12, v20)
    v15 = vand(v12, v21)
    v2 = vror(v2, r7)              /* advance next 32B qh block into [0..31] */
}
{
    v6 = vand(v6, v22)
    q0 = vcmp.gt(v14.ub, v0.ub)
}
{
    v9:8 = vshuff(v6, v5, r5)      /* low 4 bits: [lo0,hi0,lo1,hi1] | [lo2,hi2,lo3,hi3] */
    q1 = vcmp.gt(v15.ub, v0.ub)
    v14 = vmux(q0, v23, v0)
}
{
    v15 = vmux(q1, v23, v0)
    v8 = vor(v8, v14)
}
{
    v9 = vor(v9, v15)
    vmem(r0++#1) = v8
}
{
    vmem(r0++#1) = v9
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_unpack_q5_k_u8_v81, .-q4_hvx_unpack_q5_k_u8_v81


/* ---------------------------------------------------------------------------
 * void q4_hvx_unpack_q6_k_i8_v81(int8_t *dst_i8, const uint8_t *ql_128b,
 *                                const uint8_t *qh_128b, uint32_t n_blks);
 *   Unpacks n_blks (1..2) contiguous GGML Q6_K super-blocks from ONE 128B aligned
 *   qh vector (2 x 64B) + n_blks x 128B ql vectors -> n_blks x 256 signed i8 [-32..31].
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_unpack_q6_k_i8_v81
    .type  q4_hvx_unpack_q6_k_i8_v81, @function
q4_hvx_unpack_q6_k_i8_v81:
{
    p0 = cmp.gtu(r3, #0)
    if (!p0.new) jumpr:nt r31
    r4 = #4
    r5 = #-32
}
{
    r6 = #-64
    r7 = #64
    r8 = ##0x01010101
}
{
    r9 = ##0x04040404
    r10 = ##0x10101010
}
{
    r11 = ##0x40404040
    v20 = vsplat(r8)
    v21 = vsplat(r9)
}
{
    r12 = ##0x0F0F0F0F
    r13 = ##0x20202020
}
{
    v22 = vsplat(r10)
    v23 = vsplat(r11)
}
{
    v25:24 = vshuff(v21, v20, r5)  /* v24 = [0x01x32, 0x04x32, ...] */
    v2 = vmem(r2+#0)               /* qh[0..127] (2 blocks x 64B) */
    r14 = #1
}
{
    v27:26 = vshuff(v23, v22, r5)  /* v26 = [0x10x32, 0x40x32, ...] */
    v22 = vsplat(r12)              /* 0x0F */
    v23 = vsplat(r10)              /* 0x10 */
}
{
    v21:20 = vshuff(v26, v24, r6)  /* v20 = [0x01x32, 0x04x32, 0x10x32, 0x40x32] */
    v24 = vsplat(r13)              /* 0x20 (also = 32 for signed subtraction!) */
    v0 = #0
}
{
    v21.h = vasl(v20.h, r14)       /* v21 = [0x02x32, 0x08x32, 0x20x32, 0x80x32] */
    loop0(.Lq6k_loop, r3)
}
    .falign
.Lq6k_loop:
{
    v4 = vmem(r1++#1)
    v11:10 = vshuff(v2, v2, r5)    /* v10 = [h0, h0, h1, h1] */
}
{
    v5 = vand(v4, v22)
    v13:12 = vshuff(v10, v10, r6)  /* v12 = [h0 x 4], v13 = [h1 x 4] */
}
{
    v6.uh = vlsr(v4.uh, r4)
    v14 = vand(v12, v20)
    v15 = vand(v12, v21)
    v2 = vror(v2, r7)              /* advance next 64B qh block into [0..63] */
}
{
    v6 = vand(v6, v22)
    v16 = vand(v13, v20)
    v17 = vand(v13, v21)
    q0 = vcmp.gt(v14.ub, v0.ub)
}
{
    v9:8 = vshuff(v6, v5, r6)      /* v8 = [lo(a0),lo(c0),hi(a0),hi(c0)], v9 = n=1 */
    q1 = vcmp.gt(v15.ub, v0.ub)
    v14 = vmux(q0, v23, v0)
}
{
    q2 = vcmp.gt(v16.ub, v0.ub)
    v15 = vmux(q1, v24, v0)
    v8 = vor(v8, v14)
}
{
    q3 = vcmp.gt(v17.ub, v0.ub)
    v16 = vmux(q2, v23, v0)
    v8 = vor(v8, v15)
}
{
    v17 = vmux(q3, v24, v0)
    v8.b = vsub(v8.b, v24.b)       /* q - 32 */
    v9 = vor(v9, v16)
}
{
    v9 = vor(v9, v17)
    vmem(r0++#1) = v8
}
{
    v9.b = vsub(v9.b, v24.b)       /* q - 32 */
}
{
    vmem(r0++#1) = v9
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_unpack_q6_k_i8_v81, .-q4_hvx_unpack_q6_k_i8_v81


/* ---------------------------------------------------------------------------
 * void q4_hvx_unpack_iq4_xs_i8_v81(int8_t *dst_i8, const uint8_t *qs_128b,
 *                                  const int8_t *lut_128b, uint32_t n_blks);
 *   Zero-vgather vlut32 unpack for GGML IQ4_XS (1 super-block=128B qs) & IQ4_NL (8x16B).
 *   Deinterleaves 16B lo/hi halves per 32-elem sub-block via vshuff(#-16)!
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_unpack_iq4_xs_i8_v81
    .type  q4_hvx_unpack_iq4_xs_i8_v81, @function
q4_hvx_unpack_iq4_xs_i8_v81:
{
    p0 = cmp.gtu(r3, #0)
    if (!p0.new) jumpr:nt r31
    r4 = ##0x0F0F0F0F
    r5 = #4
}
{
    v3 = vmem(r2+#0)               /* 16B-replicated kvalues_iq4nl[128] */
    v2 = vsplat(r4)
    r6 = #-1
    r7 = #-16
}
{
    v1:0 = vshuff(v3, v3, r6)      /* duplicate bytes for vlut32 even/odd banks */
    r4 = #0
    loop0(.Liq4xs_loop, r3)
}
    .falign
.Liq4xs_loop:
{
    v4 = vmem(r1++#1)
}
{
    v5 = vand(v4, v2)
    v6.uh = vlsr(v4.uh, r5)
}
{
    v6 = vand(v6, v2)
    v7.b = vlut32(v5.b, v0.b, r4)
}
{
    v8.b = vlut32(v6.b, v0.b, r4)
}
{
    v11:10 = vshuff(v8, v7, r7)    /* linear 16B lo/hi interleaved per 32-elem group */
}
{
    vmem(r0++#1) = v10
}
{
    vmem(r0++#1) = v11
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_unpack_iq4_xs_i8_v81, .-q4_hvx_unpack_iq4_xs_i8_v81


/* ---------------------------------------------------------------------------
 * void q4_hvx_apply_signs_256_v81(int8_t *dst_256i8, const uint8_t *signs_128b,
 *                                 uint32_t signs_byte_off);
 *   In-place sign negation of 256 unsigned magnitude bytes (<= 127) using 32 packed
 *   sign bytes at signs_128b + signs_byte_off (bit j of signs[k] => negate dst[8k+j]).
 *   r0 = dst_256i8 (128B aligned), r1 = signs_128b (128B aligned), r2 = byte_off (0..96).
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_apply_signs_256_v81
    .type  q4_hvx_apply_signs_256_v81, @function
q4_hvx_apply_signs_256_v81:
{
    v10 = vmem(r1+#0)
    r3 = #-1
    r4 = #-2
    r5 = #-4
}
{
    v10 = vror(v10, r2)            /* signs[0..31] now in bytes [0..31] */
    r6 = ##0x08040201
    v0 = #0
}
{
    r7 = ##0x80402010
    v13:12 = vshuff(v10, v10, r3)  /* repeat x2 */
    v20 = vsplat(r6)
}
{
    v21 = vsplat(r7)
    v15:14 = vshuff(v12, v12, r4)  /* repeat x4 */
    v4 = vmem(r0+#0)
}
{
    v17:16 = vshuff(v14, v14, r5)  /* v16 = signs[0..15] x8, v17 = signs[16..31] x8 */
    v5 = vmem(r0+#1)
}
{
    v23:22 = vshuff(v21, v20, r5)  /* v22 = [0x01,0x02,0x04,0x08,0x10,0x20,0x40,0x80] x16 */
    v8.b = vsub(v0.b, v4.b)
    v9.b = vsub(v0.b, v5.b)
}
{
    v6 = vand(v16, v22)
    v7 = vand(v17, v22)
}
{
    q0 = vcmp.gt(v6.ub, v0.ub)
}
{
    q1 = vcmp.gt(v7.ub, v0.ub)
    v4 = vmux(q0, v8, v4)
}
{
    v5 = vmux(q1, v9, v5)
    vmem(r0+#0) = v4
}
{
    vmem(r0+#1) = v5
    jumpr r31
}
    .size q4_hvx_apply_signs_256_v81, .-q4_hvx_apply_signs_256_v81


/* ---------------------------------------------------------------------------
 * void q4_hvx_unpack_iq3_s_i8_v81(int8_t *dst_256i8_vtcm, const uint32_t *lut_vtcm,
 *                                 const uint8_t *qs_128b, uint32_t qs_byte_off,
 *                                 uint32_t qh_lo_u32, uint32_t qh_hi_u32);
 *   VTCM vgather.w unpack of 64 u32 grid entries (256 magnitude bytes) for BOTH:
 *     - IQ3_S:   lut=vtcm->luts.iq3s (512 x u32), qh = 8 bytes packed in (r4, r5)
 *     - IQ3_XXS: lut=vtcm->luts.iq3xxs (256 x u32), r4=0, r5=0 (m0 auto-clamped to 1023!)
 *   Zero scalar byte loops! dst_256i8_vtcm MUST reside in VTCM (128B aligned).
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_unpack_iq3_s_i8_v81
    .type  q4_hvx_unpack_iq3_s_i8_v81, @function
q4_hvx_unpack_iq3_s_i8_v81:
{
    v4 = vmem(r2+#0)
    r6 = #-4
    r7 = #-1
    r8 = or(r4, r5)
}
{
    v10 = vsplat(r4)               /* qh[0..3] */
    v11 = vsplat(r5)               /* qh[4..7] */
    p0 = cmp.eq(r8, #0)
    r9 = #2047
}
{
    if (p0) r9 = #1023             /* tight 1024B VTCM mask whenever qh==0 (IQ3_XXS!) */
    v13:12 = vshuff(v11, v10, r6)  /* v12[0..7] = qh[0..7] */
    r10 = ##0x08040201
}
{
    m0 = r9
    r11 = ##0x80402010
    v4 = vror(v4, r3)              /* v4[0..63] = qs[0..63] */
}
{
    v20 = vsplat(r10)
    v21 = vsplat(r11)
    v15:14 = vshuff(v12, v12, r7)  /* qh repeat x2 */
}
{
    r2 = #-2                       /* r2 dead after vmem; keep vshuff Rt in r0..r7 */
    r13 = ##0x01010101
    v0 = #0
}
{
    v17:16 = vshuff(v14, v14, r2)  /* qh repeat x4 */
    v24 = vsplat(r13)              /* 0x01 */
    r14 = #8
    r15 = #2
}
{
    v13:12 = vshuff(v16, v16, r6)  /* v12[0..63] = qh[ib32] repeated x8 */
    v7:6.uh = vzxt(v4.ub)          /* qs even/odd u16 */
}
{
    v9:8 = vshuff(v7, v6, r2)      /* v8 = linear qs[0..63] as u16 (1 permute/pkt) */
}
{
    v23:22 = vshuff(v21, v20, r6)  /* v22 = [0x01..0x80] x16 */
}
{
    v12 = vand(v12, v22)
}
{
    q0 = vcmp.gt(v12.ub, v0.ub)
}
{
    v12 = vmux(q0, v24, v0)        /* hi_bit[0..63] in {0, 1} */
}
{
    v7:6.uh = vzxt(v12.ub)
}
{
    v11:10 = vshuff(v7, v6, r2)    /* v10 = linear hi_bit[0..63] as u16 */
}
{
    v10.h = vasl(v10.h, r14)       /* hi_bit << 8 (0 or 256) */
}
{
    v8 = vor(v8, v10)              /* idx[0..63] in [0..511] */
}
{
    v8.h = vasl(v8.h, r15)         /* byte_off[0..63] = idx * 4 */
}
{
    v7:6.uw = vzxt(v8.uh)
}
{
    v9:8 = vshuff(v7, v6, r6)      /* v8 = off[0..31] u32, v9 = off[32..63] u32 */
}
{
    vtmp.w = vgather(r1, m0, v8.w).w
    vmem(r0+#0) = vtmp.new
}
{
    vtmp.w = vgather(r1, m0, v9.w).w
    vmem(r0+#1) = vtmp.new
}
{
    jumpr r31
}
    .size q4_hvx_unpack_iq3_s_i8_v81, .-q4_hvx_unpack_iq3_s_i8_v81


/* ---------------------------------------------------------------------------
 * void q4_hvx_vgather_u64_i8_v81(int8_t *dst_256i8_vtcm, const uint32_t *lut_lo_vtcm,
 *                                const uint32_t *lut_hi_vtcm, uint32_t lut_mask,
 *                                const uint32_t *off_32_u32, uint32_t *tmp_256_vtcm);
 *   Gathers 32 split-u32 64-bit IQ grid entries -> 256 linear bytes (IQ2_S/XS/XXS, IQ1_M/S).
 *   Both dst_256i8_vtcm and tmp_256_vtcm MUST be 128B aligned in VTCM!
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_vgather_u64_i8_v81
    .type  q4_hvx_vgather_u64_i8_v81, @function
q4_hvx_vgather_u64_i8_v81:
{
    m0 = r3
    v4 = vmem(r4+#0)               /* 32 x u32 byte offsets */
    r6 = #-4
}
{
    vtmp.w = vgather(r1, m0, v4.w).w
    vmem(r5+#0) = vtmp.new
}
{
    vtmp.w = vgather(r2, m0, v4.w).w
    vmem(r5+#1) = vtmp.new
}
{
    v6 = vmem(r5+#0)
}
{
    v7 = vmem(r5+#1)
}
{
    v9:8 = vshuff(v7, v6, r6)      /* interleave [lo0, hi0, lo1, hi1, ...] */
}
{
    vmem(r0+#0) = v8
}
{
    vmem(r0+#1) = v9
    jumpr r31
}
    .size q4_hvx_vgather_u64_i8_v81, .-q4_hvx_vgather_u64_i8_v81


/* ===========================================================================
 * Stage-4 Fused Full-Row Harmony TILE32 HVX Kernels (#136 #1 — 0 spills!)
 *   Eliminates per-256B call overhead, VTCM scratch round-trips, AND scalar
 *   FP16 scale decodes on W4_G64, W6_G64, Q8_G64, W3_G64, W2_G64!
 * =========================================================================== */

/* ---------------------------------------------------------------------------
 * void q4_hvx_dot_t32_w4_g64_v81(const uint8_t *qr_128b, const int8_t *xq_128b,
 *                                uint32_t n_chunks256, int32_t *out_dots);
 *   In-register W4 unpack + paired interleaved vrmpy & g64 reduction (0 scratch I/O!).
 *   Writes 4 * n_chunks256 exact int32 group-64 unsigned-by-signed dot products.
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_dot_t32_w4_g64_v81
    .type  q4_hvx_dot_t32_w4_g64_v81, @function
q4_hvx_dot_t32_w4_g64_v81:
{
    p0 = cmp.gtu(r2, #0)
    if (!p0.new) jumpr:nt r31
    r8 = ##0x0F0F0F0F
}
{
    v2 = vsplat(r8)
    r4 = #32
    r5 = #16
    r6 = #8
}
{
    r7 = #4
    r8 = #0
    r9 = #64
}
{
    loop0(.Lt32_w4_loop, r2)
}
    .falign
.Lt32_w4_loop:
{
    v4 = vmem(r0++#1)              /* 128B packed nibbles (256 W4 weights) */
}
{
    v12 = vmem(r1++#1)             /* x[0..127] */
    v5 = vand(v4, v2)              /* lo nibbles [0..127] */
    v6.uh = vlsr(v4.uh, r7)        /* hi nibbles >> 4 */
}
{
    v13 = vmem(r1++#1)             /* x[128..255] */
    v6 = vand(v6, v2)              /* hi nibbles [128..255] */
    v8.w = vrmpy(v5.ub, v12.b)     /* g0 (0..15) & g1 (16..31) */
}
{
    v9.w = vrmpy(v6.ub, v13.b)     /* g2 (0..15) & g3 (16..31) */
    v10 = vror(v8, r4)
}
{
    v8.w = vadd(v8.w, v10.w)
    v11 = vror(v9, r4)
}
{
    v9.w = vadd(v9.w, v11.w)
    v10 = vror(v8, r5)
}
{
    v8.w = vadd(v8.w, v10.w)
    v11 = vror(v9, r5)
}
{
    v9.w = vadd(v9.w, v11.w)
    v10 = vror(v8, r6)
}
{
    v8.w = vadd(v8.w, v10.w)
    v11 = vror(v9, r6)
}
{
    v9.w = vadd(v9.w, v11.w)
    v10 = vror(v8, r7)
}
{
    v8.w = vadd(v8.w, v10.w)
    v11 = vror(v9, r7)
}
{
    v9.w = vadd(v9.w, v11.w)
}
{
    r10 = vextract(v8, r8)
}
{
    r11 = vextract(v8, r9)
}
{
    r12 = vextract(v9, r8)
}
{
    r13 = vextract(v9, r9)
}
{
    memw(r3+#0) = r10
    memw(r3+#4) = r11
}
{
    memw(r3+#8) = r12
    memw(r3+#12) = r13
    r3 = add(r3, #16)
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_dot_t32_w4_g64_v81, .-q4_hvx_dot_t32_w4_g64_v81


/* ---------------------------------------------------------------------------
 * void q4_hvx_dot_t32_w6_g64_v81(const uint8_t *l4_128b, const uint8_t *h2_128b,
 *                                const int8_t *xq_128b, uint32_t n_chunks512,
 *                                int32_t *out_dots);
 *   In-register W6 unpack (256B lo4 + 128B hi2 -> 512 weights = 8 g64 dots).
 *   0 VTCM scratch stores/loads, 0 spills, 0 frame bytes!
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_dot_t32_w6_g64_v81
    .type  q4_hvx_dot_t32_w6_g64_v81, @function
q4_hvx_dot_t32_w6_g64_v81:
{
    p0 = cmp.gtu(r3, #0)
    if (!p0.new) jumpr:nt r31
    r8 = ##0x0F0F0F0F
}
{
    r14 = r4                       /* r14 = out_dots (free r4..r7 for vror!) */
    v2 = vsplat(r8)                /* 0x0F */
    r9 = ##0x30303030
}
{
    v3 = vsplat(r9)                /* 0x30 */
    r4 = #32
    r5 = #16
    r6 = #8
}
{
    r7 = #4
    r8 = #0
    r9 = #64
    r15 = #2
}
{
    loop0(.Lt32_w6_loop, r3)
}
    .falign
.Lt32_w6_loop:
{
    v4 = vmem(r0++#1)              /* lo4 seg 0, 1 */
}
{
    v5 = vmem(r0++#1)              /* lo4 seg 2, 3 */
}
{
    v10 = vmem(r1++#1)             /* hi2 seg 0..3 */
}
{
    v16 = vand(v4, v2)             /* seg0 lo */
    v20.h = vasl(v10.h, r7)        /* hi[1:0] -> [5:4] */
    v17.uh = vlsr(v4.uh, r7)       /* seg1 lo */
    v12 = vmem(r2++#1)             /* x0 */
}
{
    v20 = vand(v20, v3)
    v17 = vand(v17, v2)
    v21.h = vasl(v10.h, r15)       /* hi[3:2] -> [5:4] */
    v13 = vmem(r2++#1)             /* x1 */
}
{
    v16 = vor(v16, v20)            /* seg0 complete */
    v21 = vand(v21, v3)
    v18 = vand(v5, v2)             /* seg2 lo */
}
{
    v17 = vor(v17, v21)            /* seg1 complete */
    v22 = vand(v10, v3)            /* hi[5:4] */
    v19.uh = vlsr(v5.uh, r7)       /* seg3 lo */
    v8.w = vrmpy(v16.ub, v12.b)    /* g0, g1 */
}
{
    v18 = vor(v18, v22)            /* seg2 complete */
    v19 = vand(v19, v2)
    v23.uh = vlsr(v10.uh, r15)     /* hi[7:6] -> [5:4] */
    v9.w = vrmpy(v17.ub, v13.b)    /* g2, g3 */
}
{
    v23 = vand(v23, v3)
    v24 = vror(v8, r4)
    v12 = vmem(r2++#1)             /* x2 */
}
{
    v19 = vor(v19, v23)            /* seg3 complete */
    v8.w = vadd(v8.w, v24.w)
    v25 = vror(v9, r4)
    v13 = vmem(r2++#1)             /* x3 */
}
{
    v9.w = vadd(v9.w, v25.w)
    v24 = vror(v8, r5)
}
{
    v8.w = vadd(v8.w, v24.w)
    v25 = vror(v9, r5)
}
{
    v9.w = vadd(v9.w, v25.w)
    v24 = vror(v8, r6)
}
{
    v8.w = vadd(v8.w, v24.w)
    v25 = vror(v9, r6)
}
{
    v9.w = vadd(v9.w, v25.w)
    v24 = vror(v8, r7)
}
{
    v8.w = vadd(v8.w, v24.w)
    v25 = vror(v9, r7)
}
{
    v9.w = vadd(v9.w, v25.w)
    v26.w = vrmpy(v18.ub, v12.b)   /* g4, g5 */
}
{
    r10 = vextract(v8, r8)
}
{
    r11 = vextract(v8, r9)
}
{
    r12 = vextract(v9, r8)
}
{
    r13 = vextract(v9, r9)
}
{
    memw(r14+#0) = r10
    memw(r14+#4) = r11
    v27.w = vrmpy(v19.ub, v13.b)   /* g6, g7 */
    v24 = vror(v26, r4)
}
{
    memw(r14+#8) = r12
    memw(r14+#12) = r13
    v26.w = vadd(v26.w, v24.w)
    v25 = vror(v27, r4)
}
{
    v27.w = vadd(v27.w, v25.w)
    v24 = vror(v26, r5)
}
{
    v26.w = vadd(v26.w, v24.w)
    v25 = vror(v27, r5)
}
{
    v27.w = vadd(v27.w, v25.w)
    v24 = vror(v26, r6)
}
{
    v26.w = vadd(v26.w, v24.w)
    v25 = vror(v27, r6)
}
{
    v27.w = vadd(v27.w, v25.w)
    v24 = vror(v26, r7)
}
{
    v26.w = vadd(v26.w, v24.w)
    v25 = vror(v27, r7)
}
{
    v27.w = vadd(v27.w, v25.w)
}
{
    r10 = vextract(v26, r8)
}
{
    r11 = vextract(v26, r9)
}
{
    r12 = vextract(v27, r8)
}
{
    r13 = vextract(v27, r9)
}
{
    memw(r14+#16) = r10
    memw(r14+#20) = r11
}
{
    memw(r14+#24) = r12
    memw(r14+#28) = r13
    r14 = add(r14, #32)
}:endloop0
{
    jumpr r31
}
    .size q4_hvx_dot_t32_w6_g64_v81, .-q4_hvx_dot_t32_w6_g64_v81


/* ---------------------------------------------------------------------------
 * float q4_hvx_scale_dot_g64_32_v81(const int32_t *dots_128b, const int32_t *xsum_128b,
 *                                   const uint16_t *sr_128b, const float *xd_128b,
 *                                   int32_t bias_c, uint32_t n_vec32_and_hi);
 *   Vectorized 0-ULP NON-FTZ IEEE-754 FP16-scale decode (0x3F000000 Sterbenz subnormals,
 *   no vmpy.hf FTZ!) + 0-ULP magic int32->f32 (|v| < 2^22) + NG-ISA-11-safe .sf accum/reduce!
 *   - r0 = dots_128b (32*n int32, 128B aligned)
 *   - r1 = xsum_128b (32*n int32, 128B aligned; ignored when bias_c == 0)
 *   - r2 = sr_128b   (128B-aligned FP16 scale vector base)
 *   - r3 = xd_128b   (32*n float, 128B aligned)
 *   - r4 = bias_c    (0 => dots, else 2*dots - bias_c*xsum; e.g. 3,7,15,63)
 *   - r5 = (sr_hi_half << 31) | n_vec32  (n_vec32 == 1 w/ hi in {0,1}, or even n_vec32 w/ hi==0)
 * --------------------------------------------------------------------------- */
    .p2align 5
    .globl q4_hvx_scale_dot_g64_32_v81
    .type  q4_hvx_scale_dot_g64_32_v81, @function
q4_hvx_scale_dot_g64_32_v81:
{
    r8 = clrbit(r5, #31)           /* n_vec32 */
    p2 = tstbit(r5, #31)           /* sr_hi_half */
    p1 = cmp.gtu(r4, #0)           /* bias_c != 0 */
    v0 = #0                        /* IEEE-754 +0.0f (.sf accumulator — NG-ISA-11 safe!) */
}
{
    p0 = cmp.gtu(r8, #0)
    if (!p0.new) jumpr:nt r31
    if (!p0.new) r0 = #0
    r9 = ##0x4B400000              /* 12582912.0f = 1.5 * 2^23 (0-ULP |i32| < 2^22) */
}
{
    v15 = vsplat(r9)               /* magic int32->sf bias */
    r10 = ##0x00008000             /* FP16 sign mask */
    r6 = #-4                       /* vshuff word interleave (r0..r7) */
}
{
    v16 = vsplat(r10)
    r12 = ##0x00007FFF             /* FP16 exp+man mask */
    r7 = #16                       /* sign shift 15 -> 31 */
}
{
    v17 = vsplat(r12)
    r13 = ##0x00000400             /* FP16 min normal exp_man */
    r9 = #13                       /* normal shift 10 -> 23 */
}
{
    v18 = vsplat(r13)
    r14 = ##0x0001C000             /* (127 - 15) << 10 = 112 << 10 */
}
{
    v19 = vsplat(r14)
    r15 = ##0x3F000000             /* 0.5f: LSB = 2^-24 (0-ULP Sterbenz FP16 subnormal!) */
}
{
    v20 = vsplat(r15)
    r11 = lsr(r8, #1)              /* n_pairs of 32 groups (64 groups = 128B sr) */
}
{
    v14 = vsplat(r4)               /* low/even halfword == bias_c */
    p0 = cmp.gtu(r11, #0)
    if (!p0.new) jump:nt .Lsd_tail1
}
{
    loop0(.Lsd_pair_loop, r11)
}
    .falign
.Lsd_pair_loop:
{
    v2 = vmem(r2++#1)              /* 64 FP16 scales */
}
{
    v4 = vmem(r0++#1)              /* dots[0..31] */
    v9:8.uw = vzxt(v2.uh)          /* v8 = even h, v9 = odd h */
}
{
    v5 = vmem(r0++#1)              /* dots[32..63] */
    v11:10 = vshuff(v9, v8, r6)    /* v10 = h[0..31], v11 = h[32..63] (u32) */
}
    /* Exact 0-ULP non-FTZ FP16->FP32 decode for BOTH v10 (lo 32) and v11 (hi 32) */
{
    v21 = vand(v10, v16)           /* sign lo */
    v22 = vand(v10, v17)           /* em lo */
    v25 = vand(v11, v16)           /* sign hi */
    v26 = vand(v11, v17)           /* em hi */
}
{
    q0 = vcmp.gt(v18.w, v22.w)     /* subnormal/zero lo */
    q1 = vcmp.gt(v18.w, v26.w)     /* subnormal/zero hi */
    v21.w = vasl(v21.w, r7)        /* sign lo << 16 */
    v25.w = vasl(v25.w, r7)        /* sign hi << 16 */
}
{
    v23.w = vadd(v22.w, v19.w)     /* em lo + 0x1C000 */
    v27.w = vadd(v26.w, v19.w)     /* em hi + 0x1C000 */
    v24 = vor(v22, v20)            /* 0.5f + man_lo * 2^-24 */
    v28 = vor(v26, v20)            /* 0.5f + man_hi * 2^-24 */
}
{
    v23.w = vasl(v23.w, r9)        /* norm lo << 13 */
    v27.w = vasl(v27.w, r9)        /* norm hi << 13 */
}
{
    v24.qf32 = vsub(v24.sf, v20.sf)
    v28.qf32 = vsub(v28.sf, v20.sf)
}
{
    v24.sf = v24.qf32
}
{
    v28.sf = v28.qf32
    v10 = vmux(q0, v24, v23)
}
{
    v11 = vmux(q1, v28, v27)
    v10 = vor(v10, v21)            /* exact IEEE sw[0..31] */
}
{
    v11 = vor(v11, v25)            /* exact IEEE sw[32..63] */
    if (!p1) jump .Lsd_pair_nobias
}
{
    v6 = vmem(r1++#1)              /* xsum[0..31] */
    v4.w = vadd(v4.w, v4.w)
    v5.w = vadd(v5.w, v5.w)
}
{
    v7 = vmem(r1++#1)              /* xsum[32..63] */
    v6.w = vmpyie(v6.w, v14.uh)
}
{
    v7.w = vmpyie(v7.w, v14.uh)
    v4.w = vsub(v4.w, v6.w)
}
{
    v5.w = vsub(v5.w, v7.w)
}
.Lsd_pair_nobias:
{
    v12 = vmem(r3++#1)             /* xd[0..31] */
    v4.w = vadd(v4.w, v15.w)
    v5.w = vadd(v5.w, v15.w)
}
{
    v13 = vmem(r3++#1)             /* xd[32..63] */
    v4.qf32 = vsub(v4.sf, v15.sf)
    v5.qf32 = vsub(v5.sf, v15.sf)
}
{
    v4.sf = v4.qf32
    v10.qf32 = vmpy(v10.sf, v12.sf)
}
{
    v5.sf = v5.qf32
    v11.qf32 = vmpy(v11.sf, v13.sf)
}
{
    v10.sf = v10.qf32
}
{
    v11.sf = v11.qf32
    v12.qf32 = vmpy(v10.sf, v4.sf)
}
{
    v12.sf = v12.qf32
    v13.qf32 = vmpy(v11.sf, v5.sf)
}
{
    v13.sf = v13.qf32
    v21.qf32 = vadd(v0.sf, v12.sf) /* NG-ISA-11 safe pure-.sf accumulation! */
}
{
    v0.sf = v21.qf32
}
{
    v21.qf32 = vadd(v0.sf, v13.sf)
}
{
    v0.sf = v21.qf32
}:endloop0
.Lsd_tail1:
{
    p0 = tstbit(r8, #0)
    if (!p0.new) jump:nt .Lsd_reduce
}
{
    v2 = vmem(r2+#0)               /* 64 FP16 scales */
}
{
    v4 = vmem(r0+#0)               /* dots[0..31] */
    v9:8.uw = vzxt(v2.uh)
}
{
    v12 = vmem(r3+#0)              /* xd[0..31] */
    v11:10 = vshuff(v9, v8, r6)    /* v10 = lo h[0..31], v11 = hi h[32..63] */
}
{
    if (!p2) jump .Lsd_t1_sel_done
}
{
    v10 = v11                      /* select hi 32 halfwords if odd K=2048 row */
}
.Lsd_t1_sel_done:
    /* Exact 0-ULP non-FTZ FP16->FP32 decode for single selected 32-lane vector v10 */
{
    v21 = vand(v10, v16)           /* sign */
    v22 = vand(v10, v17)           /* exp+man */
}
{
    q0 = vcmp.gt(v18.w, v22.w)     /* subnormal/zero mask */
    v21.w = vasl(v21.w, r7)        /* sign << 16 */
    v23.w = vadd(v22.w, v19.w)     /* em + 0x1C000 */
    v24 = vor(v22, v20)            /* 0.5f + man * 2^-24 */
}
{
    v23.w = vasl(v23.w, r9)        /* norm << 13 */
    v24.qf32 = vsub(v24.sf, v20.sf)
}
{
    v24.sf = v24.qf32
}
{
    v10 = vmux(q0, v24, v23)
}
{
    v10 = vor(v10, v21)            /* exact IEEE sw[0..31] */
    if (!p1) jump .Lsd_t1_nobias
}
{
    v6 = vmem(r1+#0)               /* xsum[0..31] */
    v4.w = vadd(v4.w, v4.w)
}
{
    v6.w = vmpyie(v6.w, v14.uh)
}
{
    v4.w = vsub(v4.w, v6.w)
}
.Lsd_t1_nobias:
{
    v4.w = vadd(v4.w, v15.w)
    v10.qf32 = vmpy(v10.sf, v12.sf)
}
{
    v4.qf32 = vsub(v4.sf, v15.sf)
    v10.sf = v10.qf32
}
{
    v4.sf = v4.qf32
}
{
    v12.qf32 = vmpy(v10.sf, v4.sf)
}
{
    v12.sf = v12.qf32
}
{
    v21.qf32 = vadd(v0.sf, v12.sf)
}
{
    v0.sf = v21.qf32
}
.Lsd_reduce:
    /* v0 is ALREADY normalized IEEE-754 .sf (NG-ISA-11 safe: zero 0x400000e9 sentinel!). */
{
    r6 = #64
}
{
    v1 = vror(v0, r6)
    r6 = #32
}
{
    v0.qf32 = vadd(v0.sf, v1.sf)
}
{
    v0.sf = v0.qf32
}
{
    v1 = vror(v0, r6)
    r6 = #16
}
{
    v0.qf32 = vadd(v0.sf, v1.sf)
}
{
    v0.sf = v0.qf32
}
{
    v1 = vror(v0, r6)
    r6 = #8
}
{
    v0.qf32 = vadd(v0.sf, v1.sf)
}
{
    v0.sf = v0.qf32
}
{
    v1 = vror(v0, r6)
    r6 = #4
}
{
    v0.qf32 = vadd(v0.sf, v1.sf)
}
{
    v0.sf = v0.qf32
}
{
    v1 = vror(v0, r6)
    r6 = #0
}
{
    v0.qf32 = vadd(v0.sf, v1.sf)
}
{
    v0.sf = v0.qf32
}
{
    r0 = vextract(v0, r6)
}
{
    jumpr r31
}
    .size q4_hvx_scale_dot_g64_32_v81, .-q4_hvx_scale_dot_g64_32_v81
