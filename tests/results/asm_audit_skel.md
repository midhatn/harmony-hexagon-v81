## Static Hexagon v81 Assembly Audit — `PASS`

- **Target:** `dsp\build\libq4_dsp_skel.so`
- **ELF Architecture:** Hexagon v81 confirmed (Flags=0x81 , V81) (`OK`)
- **Functions parsed:** 81

### Hot Kernel Families

| Family | Status | Symbols | HW Loops | `vmem` | `vgather` | `vrmpy/mpy` | `mxmem:deep` | Inner Spills (Vec) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `hvx_dequant_iq` | **PASS** | 3 | 3 | 9 | 1 | 2 | 0 | 0 (0) |
| `hmx_gemm_v81` | **PASS** | 2 | 2 | 4 | 0 | 0 | 1 | 0 (0) |
| `hvx_elem_v81` | **PASS** | 6 | 5 | 13 | 0 | 8 | 0 | 0 (0) |

### Audited Hot Functions

| Function | Src | Status | Pkts | Insns/Pkt | Frame (B) | HW Loops | Dual-vmem | `l2fetch` | Inner Spills |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `q4_hmx_gemm_32x32_hf_v81` | .S | **PASS** | 7 | 1.14 | 0 | 0 | 0 | 0 | 0 |
| `q4_hmx_pack_row_32xK_hf_v81` | .S | **PASS** | 11 | 2.09 | 0 | 2 | 0 | 0 | 0 |
| `q4_hvx_dot_bf16_bf16_v81` | .S | **PASS** | 24 | 1.67 | 0 | 1 | 0 | 0 | 0 |
| `q4_hvx_dot_f16_f16_v81` | .S | **PASS** | 21 | 1.52 | 0 | 1 | 0 | 0 | 0 |
| `q4_hvx_dot_i8_i8_v81` | .S | **PASS** | 20 | 1.70 | 0 | 1 | 0 | 0 | 0 |
| `q4_hvx_fwht64_f32_v81` | .S | **PASS** | 1 | 1.00 | 0 | 0 | 0 | 0 | 0 |
| `q4_hvx_rmsnorm_scale_f32_v81` | .S | **PASS** | 8 | 1.62 | 0 | 1 | 0 | 0 | 0 |
| `q4_hvx_stream_read_v81` | .S | **PASS** | 15 | 2.00 | 0 | 1 | 0 | 1 | 0 |
| `q4_hvx_sum_sq_f32_v81` | .S | **PASS** | 25 | 1.60 | 0 | 1 | 0 | 0 | 0 |
| `q4_hvx_unpack_q4_0_i8_v81` | .S | **PASS** | 10 | 2.00 | 0 | 1 | 0 | 0 | 0 |
| `q4_hvx_vec_add_f32_v81` | .S | **PASS** | 8 | 1.25 | 0 | 1 | 0 | 0 | 0 |
| `q4_hvx_vgather_u32_v81` | .S | **PASS** | 5 | 1.60 | 0 | 1 | 0 | 0 | 0 |

### Advisory / SM8850 Errata Warnings

- dma_engine.c: uDMA code lacks `qurt_mem_cache_clean(..., FLUSH_INVALIDATE, DCACHE)` — ensure descriptors are flushed before reusing dstate=0 (#25)
- ELF has DT_NEEDED libs ['libgcc.so'] — link with -nodefaultlibs + static libgcc/libm for Android 16 (#25)
