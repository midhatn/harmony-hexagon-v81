## Static Hexagon v81 Assembly Audit — `PASS`

- **Target:** `tests\stage4_c1\libq4_dsp_skel_arm1_hc.so`
- **ELF Architecture:** Hexagon v81 confirmed (Flags=0x81 , V81) (`OK`)
- **Functions parsed:** 229

### Hot Kernel Families

| Family | Status | Symbols | HW Loops | `vmem` | `vgather` | `vrmpy/mpy` | `mxmem:deep` | Inner Spills (Vec) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `hvx_dequant_iq` | **PASS** | 22 | 14 | 89 | 5 | 14 | 0 | 0 (0) |
| `hmx_gemm_v81` | **PASS** | 9 | 17 | 12 | 0 | 0 | 5 | 0 (0) |
| `hvx_elem_v81` | **PASS** | 9 | 9 | 33 | 0 | 87 | 0 | 0 (0) |

### Audited Hot Functions

| Function | Src | Status | Pkts | Insns/Pkt | Frame (B) | HW Loops | Dual-vmem | `l2fetch` | Inner Spills |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `q4_hmx_fill_bias_per_ch` | ELF | **PASS** | 133 | 2.50 | 0 | 0 | 0 | 0 | 0 |
| `q4_hmx_fill_bias_scale` | ELF | **PASS** | 17 | 2.24 | 0 | 0 | 0 | 0 | 0 |
| `q4_hmx_gemm_32x32_hf_v81` | .S | **PASS** | 7 | 1.14 | 0 | 0 | 0 | 0 | 0 |
| `q4_hmx_gemm_32xK_hf_nop_v81` | .S | **PASS** | 20 | 1.60 | 0 | 1 | 0 | 0 | 0 |
| `q4_hmx_gemm_32xK_hf_v81` | .S | **PASS** | 13 | 2.46 | 0 | 1 | 0 | 0 | 0 |
| `q4_hmx_pack_col_Kx64_hf_v81` | .S | **PASS** | 11 | 1.64 | 0 | 1 | 0 | 0 | 0 |
| `q4_hmx_pack_row_32xK_hf_v81` | .S | **PASS** | 10 | 2.30 | 0 | 2 | 0 | 0 | 0 |
| `q4_hmx_prep_w_worker` | ELF | **PASS** | 654 | 2.15 | 896 | 11 | 0 | 0 | 0 |
| `q4_hmx_unpack_out_32x64_hf_v81` | .S | **PASS** | 7 | 1.86 | 0 | 1 | 0 | 0 | 0 |
| `q4_hvx_apply_signs_256_v81` | .S | **PASS** | 12 | 2.42 | 0 | 0 | 0 | 0 | 0 |
| `q4_hvx_dot_bf16_bf16_v81` | .S | **PASS** | 32 | 1.47 | 0 | 1 | 0 | 0 | 0 |
| `q4_hvx_dot_bf16_f32_v81` | .S | **PASS** | 32 | 1.47 | 0 | 1 | 0 | 0 | 0 |
| `q4_hvx_dot_f16_f16_v81` | .S | **PASS** | 28 | 1.39 | 0 | 1 | 0 | 0 | 0 |
| `q4_hvx_dot_f32_f32_v81` | .S | **PASS** | 30 | 1.60 | 0 | 1 | 0 | 0 | 0 |
| `q4_hvx_dot_i8_g16_octs_v81` | .S | **PASS** | 23 | 1.65 | 0 | 1 | 0 | 0 | 0 |
| `q4_hvx_dot_i8_g32_quads_v81` | .S | **PASS** | 20 | 1.45 | 0 | 1 | 0 | 0 | 0 |
| `q4_hvx_dot_i8_g64_pairs_v81` | .S | **PASS** | 38 | 1.61 | 0 | 1 | 0 | 0 | 0 |
| `q4_hvx_dot_i8_i8_nop_v81` | .S | **PASS** | 23 | 1.17 | 0 | 1 | 0 | 0 | 0 |
| `q4_hvx_dot_i8_i8_v81` | .S | **PASS** | 20 | 1.70 | 0 | 1 | 0 | 0 | 0 |
| `q4_hvx_dot_t32_w4_g64_v81` | .S | **PASS** | 24 | 1.92 | 0 | 1 | 0 | 0 | 0 |
| `q4_hvx_dot_t32_w6_g64_v81` | .S | **PASS** | 43 | 2.21 | 0 | 1 | 0 | 0 | 0 |
| `q4_hvx_dot_u8_g32_quads_v81` | .S | **PASS** | 20 | 1.45 | 0 | 1 | 0 | 0 | 0 |
| `q4_hvx_dot_u8_g64_pairs_v81` | .S | **PASS** | 17 | 1.53 | 0 | 1 | 0 | 0 | 0 |
| `q4_hvx_dot_u8_i8_v81` | .S | **PASS** | 20 | 1.70 | 0 | 1 | 0 | 0 | 0 |
| `q4_hvx_fwht64_f32_v81` | .S | **PASS** | 54 | 2.15 | 0 | 1 | 0 | 0 | 0 |
| `q4_hvx_hc_mix4_f32_v81` | .S | **PASS** | 245 | 1.50 | 0 | 1 | 0 | 0 | 0 |
| `q4_hvx_rmsnorm_scale_f32_v81` | .S | **PASS** | 8 | 1.62 | 0 | 1 | 0 | 0 | 0 |
| `q4_hvx_rmsnorm_scale_p1_f32_v81` | .S | **PASS** | 12 | 1.67 | 0 | 1 | 0 | 0 | 0 |
| `q4_hvx_scale_dot_g64_32_v81` | .S | **PASS** | 77 | 1.90 | 0 | 1 | 0 | 0 | 0 |
| `q4_hvx_stream_read_nt_v81` | .S | **PASS** | 12 | 2.00 | 0 | 1 | 0 | 0 | 0 |
| `q4_hvx_stream_read_v81` | .S | **PASS** | 15 | 2.00 | 0 | 1 | 0 | 1 | 0 |
| `q4_hvx_sum_sq_f32_v81` | .S | **PASS** | 31 | 1.45 | 0 | 1 | 0 | 0 | 0 |
| `q4_hvx_unpack_iq3_s_i8_v81` | .S | **PASS** | 24 | 1.92 | 0 | 0 | 0 | 0 | 0 |
| `q4_hvx_unpack_iq4_xs_i8_v81` | .S | **PASS** | 12 | 1.83 | 0 | 1 | 0 | 0 | 0 |
| `q4_hvx_unpack_iq4nl_i8_v81` | .S | **PASS** | 9 | 1.89 | 0 | 0 | 0 | 0 | 0 |
| `q4_hvx_unpack_q4_0_blk_i8_v81` | .S | **PASS** | 12 | 1.75 | 0 | 1 | 0 | 0 | 0 |
| `q4_hvx_unpack_q4_0_i8_v81` | .S | **PASS** | 11 | 1.82 | 0 | 1 | 0 | 0 | 0 |
| `q4_hvx_unpack_q4_k_u8_v81` | .S | **PASS** | 9 | 1.78 | 0 | 1 | 0 | 0 | 0 |
| `q4_hvx_unpack_q5_k_u8_v81` | .S | **PASS** | 21 | 2.38 | 0 | 1 | 0 | 0 | 0 |
| `q4_hvx_unpack_q6_k_i8_v81` | .S | **PASS** | 23 | 2.70 | 0 | 1 | 0 | 0 | 0 |
| `q4_hvx_unpack_tile32_w2_u8_v81` | .S | **PASS** | 9 | 2.11 | 0 | 0 | 0 | 0 | 0 |
| `q4_hvx_unpack_tile32_w3_u8_v81` | .S | **PASS** | 14 | 2.71 | 0 | 0 | 0 | 0 | 0 |
| `q4_hvx_unpack_tile32_w4_f16_magic_v81` | .S | **PASS** | 16 | 2.56 | 0 | 0 | 0 | 0 | 0 |
| `q4_hvx_unpack_tile32_w4_u8_v81` | .S | **PASS** | 7 | 1.57 | 0 | 0 | 0 | 0 | 0 |
| `q4_hvx_unpack_tile32_w6_u8_v81` | .S | **PASS** | 13 | 2.54 | 0 | 0 | 0 | 0 | 0 |
| `q4_hvx_vec_add_f32_v81` | .S | **PASS** | 8 | 1.25 | 0 | 1 | 0 | 0 | 0 |
| `q4_hvx_vec_axpy_f32_v81` | .S | **PASS** | 7 | 1.71 | 0 | 1 | 0 | 0 | 0 |
| `q4_hvx_vgather_u32_v81` | .S | **PASS** | 5 | 1.60 | 0 | 1 | 0 | 0 | 0 |
| `q4_hvx_vgather_u64_i8_v81` | .S | **PASS** | 9 | 1.44 | 0 | 0 | 0 | 0 | 0 |
| `q4_hvx_xnor_popcnt_w1_v81` | .S | **PASS** | 24 | 1.46 | 0 | 1 | 0 | 0 | 0 |
