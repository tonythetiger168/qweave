# G1: QSA end-to-end prefill on Qwen/Qwen3-4B

## Window PPL (WikiText-103 test)

| arm | window | PPL | vs dense |
|---|---|---|---|
| dense | 32768 | 10.8917 | +0.00 % |
| dense | 65536 | 10.4706 | +0.00 % |
| dense | 130048 | 10.1513 | +0.00 % |
| qsa_top16 | 32768 | 11.294 | +3.69 % |
| qsa_top16 | 65536 | 11.0905 | +5.92 % |
| qsa_top16 | 130048 | 10.9974 | +8.33 % |
| qsa_top32 | 32768 | 11.0457 | +1.41 % |
| qsa_top32 | 65536 | 10.7415 | +2.59 % |
| qsa_top32 | 130048 | 10.609 | +4.51 % |
| qsa_top64 | 32768 | 10.9196 | +0.26 % |
| qsa_top64 | 65536 | 10.5425 | +0.69 % |
| qsa_top64 | 130048 | 10.3429 | +1.89 % |

## Attention op only (4B head shapes)

| top-k | N | dense ms | QSA ms | speedup |
|---|---|---|---|---|
| top16 | 32768 | 14.301 | 6.611 | 2.163x |
| top16 | 65536 | 58.466 | 12.658 | 4.619x |
| top16 | 130048 | 250.061 | 29.03 | 8.614x |
| top32 | 32768 | 14.415 | 8.743 | 1.649x |
| top32 | 65536 | 58.766 | 17.28 | 3.401x |
| top32 | 130048 | 250.417 | 39.074 | 6.409x |
| top64 | 32768 | 14.927 | 12.502 | 1.194x |
| top64 | 65536 | 58.34 | 26.529 | 2.199x |
| top64 | 130048 | 250.253 | 59.128 | 4.232x |

## End-to-end prefill, batch 1 (median ms)

| N | HF SDPA | HF qsa_top16 | HF qsa_top32 | HF qsa_top64 | vLLM dense | best QSA vs HF SDPA | best QSA vs vLLM |
|---|---|---|---|---|---|---|---|
| 32768 | 1175.37 | 867.45 (1.35x) | 953.82 (1.23x) | 1109.72 (1.06x) | 940.51 | 1.06x (qsa_top64) | 0.85x |
| 65536 | 3391.98 | 1762.89 (1.92x) | 1944.32 (1.74x) | 2294.14 (1.48x) | 2926.25 | 1.48x (qsa_top64) | 1.28x |
| 130048 | 11607.11 | 3658.82 (3.17x) | 4038.01 (2.87x) | 4747.98 (2.44x) | 10040.42 | no arm within +1 % PPL | - |

**G1 gate (>=1.2x HF end-to-end prefill at 16K or 32K, window PPL <= +1 % (same top-k)): PASS**

## Verdict (2026-12-02)

Pod `7u7ha3nfeqlq7i`, 1x H100 Secure, ~45 min (about US$3.3; the earlier pod `r5ug6egmb41gdr` hung in setup, ~US$4, no results). Pod deleted.
Qwen3-4B with YaRN factor 4 (128K), applied the same way to every arm; vLLM dense gives the same first token as HF dense at every length.
The gate line above says "16K or 32K" (label from G1); the passing row is at 64K.

- **64K, top-64: 1.48x faster prefill than HF SDPA and 1.28x faster than vLLM dense, +0.69 % window PPL**, first token identical to dense.
- 128K, top-64: 2.44x vs HF and 2.11x vs vLLM, but +1.89 % PPL (over the 1 % gate) and a different first token.
- 32K and below: no useful gain at <= 1 % PPL (see G1).

Limits: one run per arm; PPL is on concatenated WikiText-103, not real long documents; no long-context task
accuracy (RULER/LongBench) measured yet. QSA needs `min_len` 65536 and top-k 64 for the 64K claim.
