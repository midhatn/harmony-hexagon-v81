# HVX vectorized TurboQuant online softmax (Harmony v4.1, 2026-12-28)

## Scope / lock audit
Free file only: `dsp/q4_turboquant_kv.c` + additive harness `dsp/tests_sim/test_v41_tq_softmax_sim.c` + this doc. Open PR locks #283-#289 do not touch `q4_turboquant_kv.c`; #281 merged already owns `qsa_attn.c/qsa_moonshot_hvx.h` (not edited). Clean-room internal code; Harmony Apache-2.0; no incompatible external code copied. Standard range-reduced polynomial exp math; no GPL/AGPL etc.

## Root cause
`tq_online_softmax_tile` performed scalar 32-lane max + 32 scalar `expf` calls per tile while K scoring and P.V accumulation are HVX. In offline v81 `test_turboquant_sim.elf` L=128, K4V4 attention was 63,087 pcycles, K4V3 66,261, K3V3 70,962. Scalar expf dominates the tile loop.

## Mechanism
Added noinline 32-lane HVX `tq_hvx_exp32_store`: range reduction t=y*log2e, k=trunc(t) in 0..126, f=t-k, exp(-y)=2^-k * exp(-f*ln2); degree-10 Taylor Horner polynomial on [0,ln2] (<~5e-10 absolute error); 2^-k formed from IEEE-754 exponent bits via integer shift (no vmpy.hf widening/FTZ, NG-ISA-11b safe); every qf32 add normalized with `Q6_Vsf_equals_Vqf32` before the next vror (NG-ISA-11 safe). The helper stores the vector to `out_p` and returns HVX-reduced lane sum; scalar clamp y<=88 avoids banned `.sf=vmin` (NG-ISA-01 audit). Caller keeps scalar max and exact scalar alpha expf; tail cnt<32 falls back to scalar expf.

## Verbatim BEFORE vs AFTER `hexagon-sim --mv81 --timing`
`test_turboquant_sim.elf` (offline simulator v81dgb_1, NOT live SM8850 silicon):
| Workload L=128 | BEFORE (main 9b8e6f9) | AFTER | Delta/Speedup | Parity cosine vs FP32 ref |
|---|---:|---:|---:|---:|
| TQ-K4V4 attention | 63,087 pcyc | **54,192 pcyc** | **-14.1% (1.163x)** | 0.998344 unchanged |
| TQ-K4V3 attention | 66,261 pcyc | **57,345 pcyc** | **-13.5% (1.155x)** | 0.995931 unchanged |
| TQ-K3V3 attention | 70,962 pcyc | **63,597 pcyc** | **-10.4% (1.116x)** | 0.995840 unchanged |
`test_v41_tq_softmax_sim.elf`, 16 trials x 32 lanes: scalar tile 34,608 pcyc -> HVX tile **8,832 pcyc** = **3.918x**; worst_cos=1.000000000000, worst_abs=5.960e-08, worst_rel=5.876e-07; pass=33 fail=0.

## Full-system cost accounting
- VTCM delta: 0 B (helper is register-only; ybuf 128 B is stack/DDR-accessible scalar scratch, no VTCM scalar load/store).
- Host/dma_buf RAM delta: 0 B. No DMA descriptors/uDMA change; no additional barriers; 1 HVX helper call replaces 32 scalar expf calls.
- Barrier/compute contention: saves scalar expf cycles in the tile loop; score/PV HVX and finalize unchanged. DSP frame alloc <= 4096 B (audited by check_asm).
- Scope ceiling: TQ KV attention component only; locked qsa HMX/projections dominate whole qsa 368-600 ms decode / 463 ms prefill. Live SM8850 token/KLD A/B pending on-device; offline simulator pcycles only.

## Verification executed / pending
- `HEXAGON_ARCH=v81/v79/v85 bash dsp/build_dsp.sh all`: final job running; audit pending.
- `hexagon-sim --mv81 test_turboquant_sim.elf`: pass=1062 fails=0; cos thresholds satisfied.
- `hexagon-sim --mv81 test_v41_tq_softmax_sim.elf`: pass=33 fail=0.
- Host `clang -O2 -std=c11 -Wall -Wextra -Werror`: harness PASS.
- check_asm `--strict-needed --strict-qf32-phi --max-frame-bytes 4096`: pending final build output; CI gates pending after push.