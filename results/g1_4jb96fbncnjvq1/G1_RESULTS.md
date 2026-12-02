# G1: QSA end-to-end prefill on Qwen/Qwen3-4B

## Window PPL (WikiText-103 test)

| arm | window | PPL | vs dense |
|---|---|---|---|
| dense | 16384 | 10.6838 | +0.00 % |
| dense | 32768 | 10.3589 | +0.00 % |
| qsa_top8 | 16384 | 11.1811 | +4.65 % |
| qsa_top8 | 32768 | 11.0435 | +6.61 % |
| qsa_top16 | 16384 | 10.8624 | +1.67 % |
| qsa_top16 | 32768 | 10.6584 | +2.89 % |

## Attention op only (4B head shapes)

| top-k | N | dense ms | QSA ms | speedup |
|---|---|---|---|---|
| top8 | 8192 | 0.874 | 2.359 | 0.37x |
| top8 | 16384 | 3.461 | 3.128 | 1.107x |
| top8 | 32768 | 14.239 | 5.104 | 2.79x |
| top16 | 8192 | 0.87 | 2.563 | 0.339x |
| top16 | 16384 | 3.338 | 3.846 | 0.868x |
| top16 | 32768 | 14.214 | 6.37 | 2.231x |

## End-to-end prefill, batch 1 (median ms)

| N | HF SDPA | HF qsa_top16 | HF qsa_top8 | vLLM dense | best QSA vs HF SDPA | best QSA vs vLLM |
|---|---|---|---|---|---|---|
| 8192 | 197.9 | 201.04 (0.98x) | 204.31 (0.97x) | 139.61 | no arm within +1 % PPL | - |
| 16384 | 463.75 | 455.73 (1.02x) | 438.92 (1.06x) | 344.66 | no arm within +1 % PPL | - |
| 32768 | 1174.21 | 867.5 (1.35x) | 822.63 (1.43x) | 939.26 | no arm within +1 % PPL | - |

**G1 gate (>=1.2x HF end-to-end prefill at 16K or 32K, window PPL <= +1 % (same top-k)): FAIL**

## Verdict (2026-12-02)

Pod `4jb96fbncnjvq1`, 1x H100 80GB HBM3 Secure, ~33 min, about US$2.5; pod deleted.

- The QL3 result does not carry over to Qwen3-4B. Top-16 costs +1.67 % PPL at 16K and +2.89 % at 32K
  (QL3 on 0.6B: +0.96 %). Top-8 costs +4.7 % / +6.6 %.
- End to end, QSA gives nothing at 16K (1.02-1.06x) and 1.35-1.43x at 32K against HF SDPA.
- vLLM's dense prefill is faster than HF + QSA at 8K and 16K, and only 8-14 % slower at 32K. Against the
  server most people use, the 32K gain is about 1.08x at a 2.9 % PPL cost.
- At 4B head shapes (32 q heads) the top-16 kernel is slower than dense at 16K (0.87x); it only wins at 32K.

So "QSA makes Qwen3-4B prefill faster" is not a claim we can ship. The only untested regime is 64K+
(YaRN), where attention dominates prefill more.
