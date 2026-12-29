# Matched-Control, Multi-Seed, Compiled-Grammar, and Calibration Artifact Manifest

This document summarizes the single-GPU matched controls, 3-seed variance runs, compiled-grammar latency measurements, Stage-2 confidence calibration evaluations, and bidirectional SHA-256 artifact digests stored under `experiments/phase13_v12/`.

## 1. Summary of Artifact Groups

- **4B MCP Floor-Protected AR+GBNF QAT Control (`NVIDIA A100-SXM4-40GB`):** `ar_gbnf_qat_w4a16` reaches `95.17%` E2E (`94.63%` Non-Esc, `84.00%` Abstain, `95.83%` Tool-ID, `98.72%` Arg EM, `6.89%` pairwise flip) under floor-protected Stage-3C hyperparameters (`lr=5e-6`, `T=2.0`, `epochs_3c=1`, `ptq_valid_floor`, `bf16_sr_full`), compared with `97.17%` E2E (`96.85%` Non-Esc, `100.00%` Abstain, `98.33%` Tool-ID, `95.64%` Arg EM, `2.17%` pairwise flip) for `4B PSD QAT` (`p=0.0712` on E2E).
- **Official BFCL v4 Stage-2 Budget Alignment (`NVIDIA A100-SXM4-40GB`, `N=476`, `schema_disjoint`):** Aligning Stage-3B argument budget lifts `0.3B PSD QAT` to `37.61%` (`0.00 pp` 4-bit drop vs. BF16; paired McNemar `p=0.6353` vs. 8-epoch `AR+GBNF QAT` `38.66%`) and lifts `4B PSD QAT` to `60.08%` (vs. 6-epoch `AR+GBNF QAT` `59.87%` and 4-epoch baseline `AR+GBNF` `64.92%` BF16 / `65.55%` PTQ).
- **0.3B MCP 3-Seed Variance Study (`seed in {42, 43, 44}`, `NVIDIA A100-SXM4-40GB`):** Across 3 seeds (`N=1,800` total evaluations), macro-mean W4A16 QAT E2E is `71.78 ± 6.02%` (PSD) vs. `72.00 ± 6.44%` (AR+GBNF); AR+GBNF leads the paired McNemar test pooled over seeds `{43, 44}` (`75.50%` vs. `69.92%`, `b10=149, b01=216, p=0.0005`; `{43, 44}` Non-Esc is `77.69%` vs. `77.41%`, `p=0.9073`), while PSD has higher 3-seed macro-mean Non-Esc (`78.95 ± 6.06%` vs. `75.68 ± 3.34%`), Tool-ID (`82.67 ± 2.91%` vs. `77.78 ± 7.90%`), and Abstain (`98.44%` vs. `79.11%`), with `1.49x` lower pairwise flips (`10.59%` vs. `15.84%`).
- **Matched-GPU 0.3B Component and Training Ablations (`A100` and `L4`):** Removing counterfactual deletion (`cf=0.0`) lowers GUI abstention from `100.00%` to `0.00%`, and freezing Stage 1 during Stage-3B/3C degrades MCP QAT on both A100 (`65.67%` vs. `75.50%`) and L4 (`69.17%` QAT / `64.67%` PTQ vs. `70.67%` BF16), whereas single-seed 0.3B deltas for unit-RMSNorm, boundary margin, and BF16 KL anchor fall within single-seed variance (`±7.56 pp`).
- **Compiled C++ `xgrammar==0.2.9` Micro-Benchmark (`NVIDIA A100-SXM4-40GB`):** Compiled FSM bitmasking reduces per-token AR CPU mask overhead by `3.13x` on MCP and `4.30x` on GUI (`2.31–2.33` saved-token break-even), giving `4B` warm E2E projected speedups of `1.21x` (MCP), `2.03x` (GUI), and `3.52x` (0-token abstain).
- **Training-Free Stage-2 Joint Confidence Calibration:** Combining Stage-1 pointer/route probability with Stage-2 constrained token likelihood reduces within-PSD `4B` BFCL v4 QAT ECE by `7.46x` (`0.3431 -> 0.0460`, `Err@0.9 37.24% -> 5.63%`, `Cov@<=5% 0.00% -> 27.10%` under `seq_prod`), while `geom_mean` yields higher strict `Cov@<=1%` tail coverage (`7.77%` vs. `4.41%` at `4B`; `11.00%` vs. `2.83%` at `0.3B`).

## 2. Programmatically Verified SHA-256 Artifact Manifest

Every `.json` artifact under `experiments/phase13_v12/` is listed below with its `hashlib.sha256` digest from disk and verified bidirectionally by `tests/test_training_and_grammar_bench.py::test_experiment_sha256_manifest_matches_disk`.

| Artifact (Repo-Relative Path) | Bytes | SHA-256 (Full 64-Hex) |
|---|---:|---|
| `experiments/phase13_v12/a100_session_ledger.json` | 930 | `27450bec7bbab1b9dfaa9f8b6307e694ed488ae3935756ea5b3fea6d1564cd84` |
| `experiments/phase13_v12/l4_ctrl_session_ledger.json` | 247 | `770e00595231e1b1d16e5faf0a3f89489eb4eacd22cbb169c415bd5d51fd91ae` |
| `experiments/phase13_v12/l4_part2_session_ledger.json` | 896 | `79ee7fdaef9e685d2e101950f93a026c707bae3736b89b9799f9b4f23a9132cb` |
| `experiments/phase13_v12/l4_session_ledger.json` | 1342 | `bc43f106be16ad510aa6f04e4787cf49e71cd840eef363b7e9bd184c6e1e7e38` |
| `experiments/phase13_v12/route_b1_a100_track1/a2_no_margin/results_summary.json` | 21248 | `791a375b0ea3045b97e3eca30b604ccc18342a5dc4f197c1e381152065ec03ab` |
| `experiments/phase13_v12/route_b1_a100_track1/a2_no_rms/results_summary.json` | 21252 | `033b5fd0ec80d5e5934724b72334f3df5c6b59681a7f00349e8ec07418fd3d29` |
| `experiments/phase13_v12/route_b1_a100_track1/a2_route_first/results_summary.json` | 21282 | `d09bfd99cdbe80d03f3544d6d6e9a957b6bccf5d2ff879b0c7e99a8cd94e7e20` |
| `experiments/phase13_v12/route_b1_a100_track1/a3_freeze_stage1/results_summary.json` | 49717 | `3d25c0068d2e01dbc35676c5052f953e9524e972dab63775c998f5a0dc3150c8` |
| `experiments/phase13_v12/route_b1_a100_track1/a3_no_kl_anchor/results_summary.json` | 49354 | `168dfd7b77a015906168f1342d11949f79b449be106d3a59a5f968b0afa8ba0d` |
| `experiments/phase13_v12/route_b2_a100_3seed/seed43_ar_qat/results_summary.json` | 37833 | `48f1963903392347ca60676c04e99bc1231126e9b33680df473bf0eb1dc322d7` |
| `experiments/phase13_v12/route_b2_a100_3seed/seed43_psd/results_summary.json` | 61066 | `1b6fd60e28910ab4268e70f7e7ae90ce41db097d3765c9c1e90a08bbacbbe430` |
| `experiments/phase13_v12/route_b2_a100_3seed/seed44_ar_qat/results_summary.json` | 37873 | `10cefa86d64efe36c953e4efed2896d1670cd5278b3165a5febd78f472ec5b90` |
| `experiments/phase13_v12/route_b2_a100_3seed/seed44_psd/results_summary.json` | 61056 | `38215b085f1d1ca3870c471b5652d1d632e45cfb040e2178fd449fb4ce9ed57c` |
| `experiments/phase13_v12/route_b3_a100_bfcl/mnn_pocket_03b_bfcl_v12_ar_8ep_ctrl/results_summary.json` | 41539 | `dfccce2cd11e040ae4a8ab782f914d071acf127afac0d0924750c2510dc3544f` |
| `experiments/phase13_v12/route_b3_a100_bfcl/qwen3_4b_bfcl_v12_s2_aligned/results_summary.json` | 94658 | `e82dc0cdbba437c634c5c502a60b45b88369d05d6c27a845d36dfb4b797eee2d` |
| `experiments/phase13_v12/route_b_a100_session_ledger.json` | 3996 | `3ed8e0024e84691b5ea4d66b00e50df4fd74b988fb93f29c068bbd0e9c504011` |
| `experiments/phase13_v12/stage2_confidence_ablation_03b_mcp.json` | 2270 | `b70ffc3f8a916ce7c6359220c37898d2b52f27ee4e238bdc7edb0d73cfcc4863` |
| `experiments/phase13_v12/track1_03b_ablations/a2_lower_bound/results_summary.json` | 13643 | `e3c1ee999113a5796e8142b6d22619e1eb2f5419a991d6b66da59e83a5795a4c` |
| `experiments/phase13_v12/track1_03b_ablations/a2_no_margin/results_summary.json` | 13510 | `2790d60947f4106f3268a57f8e51029649281c1b1d059a054645b9921e990038` |
| `experiments/phase13_v12/track1_03b_ablations/a2_no_rms/results_summary.json` | 13487 | `fb8267b00ad3dd1d21642df9eea59fc435a91d264d0cfaa2dee4fb3d25f7c7a6` |
| `experiments/phase13_v12/track1_03b_ablations/a2_route_first/results_summary.json` | 13671 | `17383a2aeb096715260ae2334c1ced713b6f624a1fb50371c87dca114151e268` |
| `experiments/phase13_v12/track1_03b_ablations/a3_freeze_stage1/results_summary.json` | 44307 | `33b5da972c10254ab67a9bbb38fa61c473a3ddff56393d6fe1becd43315375b7` |
| `experiments/phase13_v12/track1_03b_ablations/a3_no_kl_anchor/results_summary.json` | 44129 | `710b13967c74ef7ec55e9cecc0cdd87056c9641bf0efed7a6f3030f152fe4e0b` |
| `experiments/phase13_v12/track1_03b_ablations/a4_cf000_shuffle_off/results_summary.json` | 13610 | `0fa703df0e9ee920baaa7c5855a1c72aa2c3db467692768099d233d584861dce` |
| `experiments/phase13_v12/track1_03b_ablations/l4_probe.json` | 532 | `0ba875fbc7a59f2026a9d88a1b9c9f6da128fc345138078d217a0b145721d616` |
| `experiments/phase13_v12/track2_03b_bfcl_s2_aligned/mnn_pocket_03b_bfcl_v12_s2_aligned/results_summary.json` | 62301 | `aa117a07a582a6752b3b2c06501882587a29307494841884939ee47513c56457` |
| `experiments/phase13_v12/track3_4b_mcp_ar_qat_plana/qwen3_4b_mcp_ar_qat/results_summary.json` | 35955 | `998c10dc4660bf4503458ab04d01e1782b1e141b43743005d6956f5a1d11c946` |
| `experiments/phase13_v12/track4_compiled_grammar_bench/compiled_grammar_benchmark.json` | 24987 | `18976749ab6070dd48745bda93d1341e557fbb16e8f8182b7a06a77735baecc5` |
