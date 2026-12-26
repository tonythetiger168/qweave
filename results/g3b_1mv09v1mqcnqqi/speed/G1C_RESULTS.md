# G1c: QSA inside vLLM, openai/gpt-oss-20b

## Kernel check (N=4173, top-4, vs dense masked reference)

- fa4: max abs err 0.01562, OK
- flex: max abs err 0.01562, OK
- fa4_sinks: max abs err 0.01562, OK
- flex_sinks: max abs err 0.01562, OK

## Attention op only (4B head shapes, ms; dense = vLLM FlashAttention causal)

| N | dense_vllm_fa_ms | dense_fa_version | dense_fa4_ms | select_top64_ms | fa4_top64_ms | fa4_top64_x | flex_top64_ms | flex_top64_x |
|---|---|---|---|---|---|---|---|---|
| 32768 | 16.149 | 3 | 18.021 | 2.113 | 10.826 | 1.492 | 13.817 | 1.169 |
| 65536 | 66.864 | 3 | 74.485 | 4.882 | 23.263 | 2.874 | 31.08 | 2.151 |

## End-to-end prefill in vLLM 0.34.0, batch 1, QSA top-64 (median ms)

| N | vLLM dense (1 step) | vLLM+QSA fa4:mean:512:128 | vLLM+QSA fa4:mean:512:256 | G1b vLLM default | G1b HF+QSA64 | first token = dense | top-5 overlap | QSA layer calls |
|---|---|---|---|---|---|---|---|
| 32768 | 650.72 | 642.03 (1.01x) | 695.84 (0.94x) | 940.51 | 1109.72 | yes,yes | 5/5,5/5 | 60,60 |
| 65536 | 1727.89 | 1348.01 (1.28x) | 1624.61 (1.06x) | 2926.25 | 2294.14 | NO,yes | 4/5,5/5 | 60,60 |


Window PPL for QSA top-64 (HF, same selection, G1b): 32K +0.26 %, 64K +0.69 %, 127K +1.89 %

**G1c gate (>= 1.2x vs vLLM dense end-to-end at 64K with the G1b top-64 (+0.69 % PPL)): PASS**
