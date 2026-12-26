# G1c: QSA inside vLLM, Qwen/Qwen3-4B

## Kernel check (N=4173, top-4, vs dense masked reference)

- fa4: max abs err 0.01562, OK
- flex: max abs err 0.01562, OK

## Attention op only (4B head shapes, ms; dense = vLLM FlashAttention causal)

| N | dense_vllm_fa_ms | dense_fa_version | dense_fa4_ms | select_top32_ms | fa4_top32_ms | fa4_top32_x | flex_top32_ms | flex_top32_x | select_top64_ms | fa4_top64_ms | fa4_top64_x | flex_top64_ms | flex_top64_x |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 32768 | 12.979 | 3 | 14.085 | 1.818 | 5.17 | 2.51 | 8.345 | 1.555 | 1.635 | 7.51 | 1.728 | 12.455 | 1.042 |
| 65536 | 52.61 | 3 | 55.358 | 3.541 | 11.397 | 4.616 | 17.201 | 3.059 | 3.358 | 16.882 | 3.116 | 26.076 | 2.018 |
| 130048 | 207.06 | 3 | 222.63 | 7.654 | 24.232 | 8.545 | 38.853 | 5.329 | 7.508 | 37.283 | 5.554 | 59.009 | 3.509 |

## End-to-end prefill in vLLM 0.34.0, batch 1, QSA top-64 (median ms)

| N | vLLM dense (1 step) | vLLM+QSA fa4 | vLLM+QSA flex | G1b vLLM default | G1b HF+QSA64 | first token = dense | top-5 overlap | QSA layer calls |
|---|---|---|---|---|---|---|---|
| 32768 | 934.98 | 708.72 (1.32x) | 852.46 (1.10x) | 940.51 | 1109.72 | yes,yes | 5/5,5/5 | 180,180 |
| 65536 | 2890.1 | 1444.23 (2.00x) | 1801.18 (1.60x) | 2926.25 | 2294.14 | yes,yes | 5/5,5/5 | 180,180 |
| 130048 | 9733.36 | 2921.18 (3.33x) | 3740.07 (2.60x) | 10040.42 | 4747.98 | NO,NO | 4/5,4/5 | 180,180 |

- Greedy 32 tokens after a 65536-token prompt, fa4: 3/32 tokens equal to dense (first divergence ends the match being meaningful).
- Greedy 32 tokens after a 65536-token prompt, flex: 4/32 tokens equal to dense (first divergence ends the match being meaningful).

Window PPL for QSA top-64 (HF, same selection, G1b): 32K +0.26 %, 64K +0.69 %, 127K +1.89 %

**G1c gate (>= 1.2x vs vLLM dense end-to-end at 64K with the G1b top-64 (+0.69 % PPL)): PASS**

## Verdict (2026-12-11)

Pod `6szvq1n2adv3cz`, 1x H100 Secure, about 12 min. An earlier pod `osxee9jjucdpfj` (~12 min) gave the same kernel numbers
but its e2e stage died on a flashinfer sampler JIT build (fixed with `VLLM_USE_FLASHINFER_SAMPLER=0`). Both pods terminated; total about US$2.

- **QSA inside vLLM, top-64, FA4 block-sparse kernel: 2.00x faster prefill than vLLM dense at 64K (1444 vs 2890 ms), 1.32x at 32K, 3.33x at 128K.**
- Window PPL for this selection (G1b, HF): +0.26 % at 32K, +0.69 % at 64K, +1.89 % at 128K. First token equals dense at 32K and 64K, not at 128K.
- Same engine, same settings for both arms (whole prompt in one prefill step); vLLM dense here matches G1b's default-config vLLM within 3 %.
- The QSA path ran in all 36 layers for every timed call (180 = 36 x 5).
- Caveat: greedy text after a 64K prompt diverges from dense after 2 tokens (then stays on-topic). PPL is on WikiText; long-context task accuracy (RULER / LongBench, "G2") is still unmeasured, so a public claim should say "prefill speed at +0.7 % PPL", not "same answers".
