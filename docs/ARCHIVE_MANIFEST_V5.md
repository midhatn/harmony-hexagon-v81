<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Copyright (c) 2026 Harmony Contributors -->

# Harmony v5.0 Archive Manifest (Phase 0 Track 5.0-0A / Tier-A9)

This manifest records the exact pre-archive inventory, byte sizes, and SHA-256 digests
of the historical v3/v4 research, benchmark, and legacy web trees archived and removed
from `main` in **Engine PR-1b** (following PR-1 `#462` merge `ce0248f`).

- **Snapshot Base Commit:** `80d322e0614e7d5310ae198e5f7c044722a016af` (`harmony-hexagon-v81` pre-v5.0)
- **Recovery:** Every archived directory remains permanently retrievable from git history
  via `git checkout 80d322e0614e7d5310ae198e5f7c044722a016af -- <path>`.
- **PR-1b Decoupling Actions Completed:**
  1. Relocated `hw_quant/v3/fnt_ref.h`, `hw_quant/v4/fitq_ref.h`, and
     `hw_quant/v4/fitq2_ref.h` into `include/` and updated all `#include` paths.
  2. Relocated the 7 self-contained Python helper/plan modules imported by `hw_quant/v7/`
     into `hw_quant/v7/_compat/` so all `hw_quant/v7/` unit suites run with zero external
     legacy directory dependencies.
  3. Updated `src/build_host.sh`, `tests/run_asan_ubsan_gate.sh`, and
     `tests/run_static_analysis_gate.sh` to emit a minimal loopback HTML stub into
     `web_index_hex.h` when `web/index.html` is absent.
  4. Removed `hw_quant/{v3,v4,v5,v6,dflash2_v5}`, `probe/`, `bench_scaling/`, and `web/`.

## Summary by Directory

| Directory | Files | Total Bytes | Combined Tree SHA-256 |
|---|---:|---:|---|
| `hw_quant/v3/` | 10 | 273,178 | `e6bec40d8ae6587b7b4a9272bb7b573c50041531517322728b43fc43e8de0320` |
| `hw_quant/v4/` | 19 | 1,277,985 | `180c1d34e3aa278452f68caa0de1535f541336dea7dd1d4f197e16b003544bd2` |
| `hw_quant/v5/` | 14 | 1,739,479 | `4b7abf544384dee03958fe079036c89da50bd368441d35eec0e28826d985f701` |
| `hw_quant/v6/` | 25 | 2,425,555 | `406cf2c89d5114d5eb11f0a519cecb34ef0f22f769f99863e1c9388f0e61d3c2` |
| `hw_quant/dflash2_v5/` | 18 | 930,429 | `46d2128671249e0962ff182106d473d8e5d8aa49e632f57f31ab81064b435fd7` |
| `probe/` | 29 | 805,933 | `78e2c757ae52e3f940829bb238ff372b1d1d81b54863ddb1ad1d99c41405d348` |
| `bench_scaling/` | 5 | 163,699 | `5de90ea024a3ab8cc4f2a599956af6fd6ea099d068ff9713614a2545043fca0e` |
| `web/` | 1 | 52,139 | `d0453cbdfc2b824633ee364a9112dda87717a8d97de65db7f3a46c71ba53e761` |
| **Total** | **121** | **7,668,397** | — |

## Per-File SHA-256 Inventory

### `hw_quant/v3/` (10 files)

| File | Bytes | SHA-256 |
|---|---:|---|
| `hw_quant/v3/colab_v35_probes.py` | 40,202 | `499f6bcf4b1df5e9317c4a6126ac05a934fef3870a1e687408b2a99e9eddcc14` |
| `hw_quant/v3/colab_v3_encode_40l.py` | 38,850 | `f836c7e58138dc87ef6461379b0d98531e7a2bb58ab28d5b7b27dd63be311981` |
| `hw_quant/v3/colab_v3_eval_kld.py` | 33,033 | `6011a7bbdce0e3234fa95918d40c9b6b38a5316d28602d4d1e4c6035b33eac96` |
| `hw_quant/v3/colab_v3_pilot.py` | 25,049 | `1c79ef6662fb70e4f5f5327d27e5944f5dea6a6e3e6923312767a8ab1640d3d3` |
| `hw_quant/v3/fnt_codecs.py` | 47,518 | `eedb0d0e38f080cc449085a6b524d126110a04a920988233551531aa8aab670c` |
| `hw_quant/v3/fnt_ref.h` | 13,774 | `93c74b46826f47af4409957bef90da381fc73a081c28806a862003f8801fc07d` |
| `hw_quant/v3/merge_v3_q4rm.py` | 34,828 | `39576efcdb3e974a7f63e732b63ed4b1d6bf7d84d77646cef05e71f19416210e` |
| `hw_quant/v3/out_v35_zipf/v35_eval_zipf12g_q8.json` | 4,595 | `ba5e9f6743004742f64ccad1ceb2164c3967940619ed9ff2df923fed4b4a468d` |
| `hw_quant/v3/SPEC_FNT_HVX_V3.md` | 11,774 | `15dd34a0af9bdb2be28133a57232357bfd645446c4920141d2e41a966a23d403` |
| `hw_quant/v3/v3_pilot_report_a100.json` | 23,555 | `67edce4b980009c65ef6c5a1083226bf09214076e34d15254de6a609914202f4` |

### `hw_quant/v4/` (19 files)

| File | Bytes | SHA-256 |
|---|---:|---|
| `hw_quant/v4/colab_v4_encode_ram95g.py` | 51,962 | `6f36a3637abbccf9cbf1c2d41833dee43152d53fbc82f176b74b8861d629e1be` |
| `hw_quant/v4/colab_v4_fitq_pilot.py` | 16,434 | `7dccfbfdf14004b023fc6206d159c25549bef999e253833953543a126e046b70` |
| `hw_quant/v4/colab_v4_v104_driver.py` | 101,031 | `32feaf27ca4f019c486ca19844a3d86525e0cbf213c66d1e848610e3fda479fb` |
| `hw_quant/v4/eval_engram_q4_ceiling.py` | 53,512 | `2d0e5484c1831a0d3773605bd43d790cd89cb5ff2f01ed9be1688f6a928b5dbf` |
| `hw_quant/v4/export_ac_dense_sidecars.py` | 112,047 | `f80e3c92db60728fe31159001da7fecc28ffff24490b9d825247804bfc42deae` |
| `hw_quant/v4/fitq2_ref.h` | 35,090 | `a02d5b410c42110f9af7bc9031502d21ad9ac4a17c199c2d29f788cd59d238bf` |
| `hw_quant/v4/fitq_ref.h` | 8,183 | `74b81506cbd0f2fd28e11167eabe9f69f19a9af86af7ce670ea761d14c6431ea` |
| `hw_quant/v4/fitq_syav_codecs.py` | 37,854 | `20123a3bbd9b10dd71fd8ba5965650b9b52f7b049e4b8decf09d22c2bd877808` |
| `hw_quant/v4/fitq_upstream_bench.json` | 25,670 | `94945befd5f8cddc0645883e8b5697139d24d9fa9cefa5df310ee4008f0758e2` |
| `hw_quant/v4/kvarn_k4v2_ceiling_report.json` | 422,298 | `07cfd040d67c0b579439189b0efb20e82d3b50fc6031ac9cebd05eba8c954da8` |
| `hw_quant/v4/lm_head_w1_ceiling_report.json` | 112,896 | `37ce321044d7574297263c2cc91fd33f74cd8fe19a56d789f3d85e737a8b9984` |
| `hw_quant/v4/merge_v4_fitq_q4rm.py` | 85,958 | `40eda44d21b48fcfc62b042239db17c0b42112f9180e2fe0911f2c79eebe27d5` |
| `hw_quant/v4/rco_fitq_gate.py` | 54,016 | `cdfb0b6eca17b145980f78c0454280411a23316901a8d42000d54e56ba870bce` |
| `hw_quant/v4/SPEC_FITQ_V4.md` | 16,521 | `300cb22b594e954094453cab85755286a1b64f8fb5ff8f08b2cea042fd88818f` |
| `hw_quant/v4/test_kvarn_k4v2_ceiling.py` | 71,273 | `fb9dce318900d7b603c08eabbe72b2a01af8f8a6302371b00311ba4563bd6ede` |
| `hw_quant/v4/test_lm_head_w1_ceiling.py` | 43,685 | `82b372732af2c6c142094ba075c70144b73ab6d997a9e31f22cb690427d4427d` |
| `hw_quant/v4/v4_fitq_pilot_report.json` | 11,998 | `02443f46a37fb4664606af989b38235ee9c76e2b05cfb8fb76e3e306621665a3` |
| `hw_quant/v4/v4_fitq_pilot_report_clean.json` | 12,123 | `addcb6b3a1ad83b5992b1dd76e8e8248e1421e8f8b783ed2bb6b837c2d092bc0` |
| `hw_quant/v4/V4_RAM95G_MANIFEST.json` | 5,434 | `2ed024ab29ae50888c908a33020ca53c4678b65deaae822005e9cf3e417e4d0b` |

### `hw_quant/v5/` (14 files)

| File | Bytes | SHA-256 |
|---|---:|---|
| `hw_quant/v5/auto_width_map_v5a.json` | 1,327,304 | `d441042a7fddd9b4f351765c07f7b6a169e4e9a5d25e814c15a6746845a908f2` |
| `hw_quant/v5/build_swift_v5a_overlay.py` | 46,091 | `e069f39a152a8fc32c8fd825ef74063f8b46f58130af530364d4cdf82ac41b8b` |
| `hw_quant/v5/gate4_dflash2_v5_ceiling.py` | 91,082 | `11b5f4c384af525a8f0a1b9f15b607d6521d62a584fc8e124d7ecb731572383c` |
| `hw_quant/v5/patch_fitq_ac_v100.py` | 29,658 | `a112e0850e580a714fa76463c19d9d79e616dfd948dd75a89dc1d3924c2ef73a` |
| `hw_quant/v5/plan_v5a_width_map.py` | 44,666 | `5898a559b883f85934c395f040706b18a501a29967248834ce1bf047a87a5e77` |
| `hw_quant/v5/routing_oracle_ceiling.json` | 25,914 | `1b77f9e15c49df809bb8cf623f45a8ebb94b4e6a81f1959d3b6bbde8fec1ff29` |
| `hw_quant/v5/run_v5a_post_stage3_colab.sh` | 17,053 | `1f7cc7ccc55691e0cc4018315fd2d2504c3665ae907b6de89a8b3a30211507b2` |
| `hw_quant/v5/tap_ceiling_report.json` | 13,180 | `c36b8253ad93b617c455d8c9ce384a9008fd4bdf20863151bf1ca5cfe162e9ea` |
| `hw_quant/v5/test_gate4_unit.py` | 17,104 | `dfa5c8f72a12751427b784719ef54f70be347761a5cc5cbddbd298758fce8872` |
| `hw_quant/v5/test_pack_dflash2_v5_gsq.py` | 10,093 | `695d5046d292cec49910510d783431474ddc3af00d9f123ae0456e0b4e1b1892` |
| `hw_quant/v5/test_patch_fitq_ac_v100.py` | 21,907 | `43eff57d7cbfc02dd883bb00b4409844e7171c8ca8af3d3265cb4a190e61070b` |
| `hw_quant/v5/test_v5a_plan.py` | 9,445 | `9de94953892a70725be5fad6bb59b3b075175d17b3f1b154902f8b96b005b825` |
| `hw_quant/v5/v5a_plan_report.json` | 77,789 | `bd2cf54c5a259011b94f5289b3a8ca1b6cbb7f24927331be5e869b294c77abd4` |
| `hw_quant/v5/wise_ft_report.json` | 8,193 | `1bd7c3d10a15fad92bf97d44493acf991756bb3ad888c6bb3621b1a4f8b8b60e` |

### `hw_quant/v6/` (25 files)

| File | Bytes | SHA-256 |
|---|---:|---|
| `hw_quant/v6/auto_width_map_v6.json` | 351,723 | `28fe7206c3557d0ffb55897019d68c4203f002f1d0bee96c58fffc801ee1aee2` |
| `hw_quant/v6/auto_width_map_v6b_fitq.json` | 1,329,521 | `0c0c41ba0a2929c2f199dc548718931ec9b5ddd17de24599475fcebd4366672b` |
| `hw_quant/v6/avx512_vnni_pack.c` | 20,385 | `8939ba6b55b67dedd28cf1599043367eba8f92de0516e7ff806d1adf2c86bb83` |
| `hw_quant/v6/avx512_vnni_pack.py` | 9,403 | `13722e722ec8d5cc87666cd10b3aa1764c27f2cda722e2575ffcf3cc554cd968` |
| `hw_quant/v6/build_monotonic_plus_v6b.py` | 27,967 | `4ea02a75dcb039fb0991a9d1ad6d6cfeb314c6e78c8d796ecc5a906da7f3cf0a` |
| `hw_quant/v6/build_v6b_calib.py` | 29,078 | `5cb2ed0874375d54e653e1b42f3521d5937ca568009e732e584ac40d3b87a68f` |
| `hw_quant/v6/kv_tail_ceiling_gate.py` | 85,672 | `9a9cdcce5f0c8f6c83b5eb68c1e0bd60272bf71632a961aac9fcb2a59f1f8b75` |
| `hw_quant/v6/patch_fitq_ac_ws2_8xv100.py` | 91,344 | `928061ee85fc024331555cf8dcd7ba21e4b0b617235f08917d59db57dc76d32c` |
| `hw_quant/v6/plan_v6_width_map.py` | 28,624 | `a43d213a64e043922b78d8676b299c08df3f81d147776e5bb2d2c0096fbab7b9` |
| `hw_quant/v6/plan_v6b_width_map.py` | 28,344 | `cb78453edd6dd3a9880ef2a1e39af3296e8a8a4c305efd544440ccb88754092c` |
| `hw_quant/v6/repack_v5a_to_v6e.py` | 38,541 | `490ce86beb267665bacb7d38189362c91c34918a6df27a17c7d452724017e635` |
| `hw_quant/v6/run_v6b_a100_master.sh` | 27,569 | `944c7265e59d48b8ad17af71032c73c960d83bfddd3909dc585aca75e98db9fd` |
| `hw_quant/v6/run_v6b_ws2_8xv100.sh` | 34,984 | `0a2cfa8b1cb4bab7192c0d0064b2f923e16781044012ba3db80853346d5c7ca4` |
| `hw_quant/v6/sglang_hc_prefetch_gate.py` | 49,607 | `fae34d784e0de31de7f5cf1095c5e389491248a2abf2b74d9faba499f96d3a71` |
| `hw_quant/v6/SPEC_HARMONY_V6.md` | 8,201 | `926fa0845da3eace6b1d767155574824f06240c6ba2f673381c51d0ab420c33f` |
| `hw_quant/v6/test_kv_tail_ceiling_gate.py` | 29,764 | `c0a82026146ff9fc3f2af38963f1e35c33bdc02a34d537b533a54622aaa4e5c2` |
| `hw_quant/v6/test_sglang_hc_prefetch_gate.py` | 10,664 | `91d9ecd45b2614d2bf7995184ac9d92f4c109e2d66095b58140c553cc5f9e886` |
| `hw_quant/v6/test_v6_plan.py` | 17,658 | `8354cf6f91fd07a3beff899fd861b33cccd40501df221b889283bc71d1d9e65a` |
| `hw_quant/v6/test_v6b_kit.py` | 14,713 | `f8fbdbfacbf182c22216b545cdbff6fa62b7c6307d7fb7d64e1cce20e8c6b187` |
| `hw_quant/v6/test_v6b_ws2_kit.py` | 40,037 | `789a8dfb71fb854ce3dc6354ef7d67b2e310e24dd45ac8249db7b8d9b4fe3b2a` |
| `hw_quant/v6/test_w17cs064_lmhead_gate.py` | 10,337 | `5aa538f4cc313466efe850a2c294bd46ff11dff185116ce33ecaecf2a9e57f37` |
| `hw_quant/v6/v6_plan_report.json` | 37,905 | `d50515460932c79f029ef6bc007f11e11dc011cce5c08b79f6ff22865e7ab2e2` |
| `hw_quant/v6/v6b_dense_repack_map.json` | 58,551 | `34b70ab8072d241ba27980136ace9825d784a562fc0686ac9f86ecd398816965` |
| `hw_quant/v6/v6b_plan_report.json` | 2,182 | `216d7ba5ee40b8d8382b6e65538d8bde245d06588d7da279f839d4277c8b7563` |
| `hw_quant/v6/w17cs064_lmhead_gate.py` | 42,781 | `c8c85a524640ebad2d082e32fed1fc0307af08d79b623246707a45506dbd8387` |

### `hw_quant/dflash2_v5/` (18 files)

| File | Bytes | SHA-256 |
|---|---:|---|
| `hw_quant/dflash2_v5/astra_1cut_ceiling_gate.py` | 79,269 | `0d6cc256c625a37432ed132fae3fa4f8a035dce0c1cba7d38a0ede843faf4045` |
| `hw_quant/dflash2_v5/dflash2_v6b_align.py` | 54,332 | `5d6b817eb3d899271ad904b82ec8e5ef895af912684927e57a579ff2bc878641` |
| `hw_quant/dflash2_v5/DFLY2_AUDIT_NOTE.md` | 15,289 | `e9a0be0cb3d65f181abffd52046f9914d298d08f2ffa8cbe25eda1a91a5d4f8f` |
| `hw_quant/dflash2_v5/dfly2_shortlist_gate.py` | 40,796 | `4ffb0c967535dc502e981152ee4b29b36adb8ab57e30c0a9b1ae3bab981cf206` |
| `hw_quant/dflash2_v5/draft_vocab_pruning_ceiling.py` | 47,237 | `3eaab6404c10df3af86044a6e94e067b419bf209a0fe68873361cdffd279455b` |
| `hw_quant/dflash2_v5/draft_vocab_pruning_ceiling_report.json` | 71,538 | `75d67a65dc227f9ce953a42576810e201d9f95220bde450aa7467442653b824d` |
| `hw_quant/dflash2_v5/eagle3_dflash_v8.py` | 87,880 | `32125ef9dfd0d331531983fc79c0e85e936ed4fcd8cdaa61d63434e49899c318` |
| `hw_quant/dflash2_v5/fitq2_teacher.py` | 85,794 | `d271c15bfde209f5a1de43613d5935cc0d0b65d8828fbd8328b162f63a1cbce0` |
| `hw_quant/dflash2_v5/pack_dfly2_q4d.py` | 64,651 | `1baf16a764788ec5a3930c564834dfcc15143e672df7b67963a13cb09953123d` |
| `hw_quant/dflash2_v5/soup_dflash2_checkpoints.py` | 4,552 | `cd145ef885b16d1538e4d8e73cff07c0b2a3061defc61d112c559f3829b13b8c` |
| `hw_quant/dflash2_v5/test_astra_1cut_ceiling_gate.py` | 12,627 | `318a922c1b457d86206fef774fb442e11e505d25bc8ffebd2519154d4c009c20` |
| `hw_quant/dflash2_v5/test_codistill_dryrun.py` | 49,615 | `1b774a69054c778579a751ccc616f29f30cd710c4301bc2583b83fe3ba130e81` |
| `hw_quant/dflash2_v5/test_dfly2_kit.py` | 23,038 | `d638fa829142423b92f985394fbbe9026c29185c34fbc014b7479a755cc75435` |
| `hw_quant/dflash2_v5/test_draft_vocab_pruning.py` | 8,333 | `82c4e8eb3eecf5f07b239b2ed3b1198c504b85098dab5eeaf8a906c5df16a37d` |
| `hw_quant/dflash2_v5/test_eagle3_dflash_v8.py` | 31,282 | `a1df6e84332e2afaea149cd516635dd50a4a797ac0d3bb3d125721ca5feaea0a` |
| `hw_quant/dflash2_v5/test_v6b_dflash2_align.py` | 36,287 | `6a4aea20a99e7b5affe207feddba728904a729c7ff57de501abcb3affac066cf` |
| `hw_quant/dflash2_v5/test_v7_dflash2_fitq2_bilingual.py` | 52,949 | `6e66412aad305ea5f398dc0d1c0e0641c903ee962fbac3304a3da51eebd87809` |
| `hw_quant/dflash2_v5/train_codistill_v5.py` | 164,960 | `b86f8ff435abaadef02f30ac6e0480afe0972eb1d34c6518a4bddcb10c6ea079` |

### `probe/` (29 files)

| File | Bytes | SHA-256 |
|---|---:|---|
| `probe/build_dma40_probe.sh` | 4,529 | `7221882687d8f82aa28c33ac3b1c225c2bf05a068c2ca83b972918eeade98d27` |
| `probe/build_probe.sh` | 6,483 | `62a836e6fb1e8ff85af5310404eb633899e6b4922a08d3acb67c06c51849edd4` |
| `probe/dma40_qos_host.c` | 36,716 | `8e2d8f3b8a3af86968d20a977ca3d45a04b33a5e846095f8c1784e50530ae2e8` |
| `probe/dma40_qos_probe.idl` | 3,588 | `8723d730180acebe198b490f26db5eb05112f3bd06086da53181aa78fb5fd1e8` |
| `probe/dma40_qos_skel.c` | 23,504 | `5da0a3d053a94d2f0d609c22a306aebb57769ce677b878884935f7b1a28aa08c` |
| `probe/hmx_bs_s2_s3_sim/bench_bs_s2_qsa.c` | 60,137 | `3411f4722ff41947d1ad34d8a541537c240c23a1ceb4a14e78c905811a0b9cb5` |
| `probe/hmx_bs_s2_s3_sim/bench_bs_s3_w8a8.c` | 35,446 | `9babad8a8d3b5be4d375c1b3f53a931d0a12abba6750140f75178e7939b593af` |
| `probe/hmx_bs_s2_s3_sim/bs_hmx_kernels.h` | 5,342 | `c26806e73c6aa0b035005f502cbccf878c42d11c82e57800e962640e4508e7e6` |
| `probe/hmx_bs_s2_s3_sim/bs_hmx_kernels.S` | 34,239 | `3d6eaf112ff2a7100bb6aaa242ebd7452bc2c87cb45ff2c34007bb91e9e93568` |
| `probe/hmx_bs_s2_s3_sim/GATE_BS_S2_S3_REPORT.md` | 16,871 | `90d154991f91bec0340e536dbce4601da2bf47203b8a6e485914d536c3e622d1` |
| `probe/hmx_bs_s2_s3_sim/run_sim.sh` | 3,866 | `5a60434596d9cd1a06006bb1b67e78a8cbbf3883412686d74e8df73dcd15767f` |
| `probe/hmx_extra.S` | 3,385 | `8bac3af603e222467b7067552b097cd4e8bac31bcdec6f2d4d57fc6f6a92fd52` |
| `probe/hmx_v5a_dense_sim/bench_v5a_dense.c` | 62,280 | `cf3da025e67d621dd8bc894ad9432624c6a63949289c42ed16952545f4c787ba` |
| `probe/hmx_v5a_dense_sim/GATE_V5A_DENSE_REPORT.md` | 26,596 | `094ae00db6ba38ba51b17b8cb4e5ec16fc9e45bf4311ea1ea9760c2d331debd5` |
| `probe/hmx_v5a_dense_sim/run_v5a_sim.sh` | 4,237 | `4b9c5e8954f0a49b8a66a78ed714ae10951d44e6f8786bd23789afb058f8fa09` |
| `probe/hmx_v5a_dense_sim/v5a_hmx_kernels.h` | 5,279 | `7820bd8e6e9fc8dd6cdf839821aca2baf198c0227837279ee716149d60392568` |
| `probe/hmx_v5a_dense_sim/v5a_hmx_kernels.S` | 31,488 | `755373974c748919c4f671923cda142926dc89f5759897e66e784924708c470d` |
| `probe/hvx_bw.S` | 9,065 | `cc55656585f4485484184e717caee38b1b77ea6caa9103ba2d95acdf09bc1392` |
| `probe/HW_GATE_REPORT.md` | 56,407 | `78e41e18627e081e2d59fdbcb0db384aa7e61b24a6e16529bc46d57aceec0e97` |
| `probe/map_udma_probe.c` | 9,124 | `f1a5caf54b50c43ad5e46546be394b2e91da5face83730d4a4a04ee95dd5ba3e` |
| `probe/npu_probe.idl` | 3,358 | `da6f3c248660f401d1fa602490ecd25d248bdc43f1015986eb1142b391edb406` |
| `probe/npu_probe_host.c` | 30,218 | `67c2fa1b257585e71b0b55e7f9d8a0925ce9e2db10c2a57eff98a73e6b86ef3f` |
| `probe/npu_probe_skel.c` | 58,628 | `29069270556bb035db7ebd43894403b55b3e0dd4c4fdb493812983948aa4b32d` |
| `probe/sme_probe.c` | 9,094 | `dd8495e2f50cafc1d9b941d0caee4d10c21f727238f086b8177d0a44372ed81d` |
| `probe/soc_noc_bench.c` | 28,205 | `c40cac1f32e18b24677011a66c32e21439b40a4fbdbc5c2b91f30c5f7092f52d` |
| `probe/tier2_hybrid_probe.c` | 141,614 | `b562579d6fd676145a516fb2570e61788a478e981fef54498d8595258e6a6818` |
| `probe/two_pass_moe_gate/REPORT.md` | 35,474 | `03cfb58bd9632c840c4d56d1560a8024ed62205254dc05c962807f10325beece` |
| `probe/wave14_v09_gate/REPORT.md` | 22,428 | `3efcae764c437d0ceba7ccc9785544b3322b897bbbbdb9e65322705d2eaf67e1` |
| `probe/wave15_v10_gate/REPORT.md` | 38,332 | `87c299b6c84b6325edf2e345348e173da1ae36c24029a6ce07683eda2f5bf4e7` |

### `bench_scaling/` (5 files)

| File | Bytes | SHA-256 |
|---|---:|---|
| `bench_scaling/bench_harmony_scaling.c` | 84,251 | `932981b96f31a9064c152cdac47c466ec90e455f6f6207642631ecd87acb3d9a` |
| `bench_scaling/build_and_run.sh` | 1,972 | `afbc9e0b1d2dcbd65f09989e0e90952ef943e9e3dd069fc51532cac5fd63d35b` |
| `bench_scaling/render_report.py` | 8,543 | `b2579ae7aa64162488fc6871f41fcb44279eca7df7c2e86e9022501c5b7dac19` |
| `bench_scaling/results.json` | 39,853 | `f72de46bfcb90709d439a6b509d03dcb6bde602a580e2e884b7f5be134e1aff8` |
| `bench_scaling/SCALING_REPORT.md` | 29,080 | `f9ab114a71edaf266311002ee03249bcb8c24bca71d8c515fead2275c92b31ac` |

### `web/` (1 files)

| File | Bytes | SHA-256 |
|---|---:|---|
| `web/index.html` | 52,139 | `93b432fec5e547ec12f7f4191008665deb4407f48e225022d3463f537453350c` |

