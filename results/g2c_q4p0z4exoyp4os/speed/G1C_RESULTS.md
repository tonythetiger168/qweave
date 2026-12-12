# G1c: QSA inside vLLM, Qwen/Qwen3-4B

## End-to-end prefill in vLLM 0.34.0, batch 1, QSA top-64 (median ms)

| N | vLLM dense (1 step) | vLLM+QSA fa4:mean:2048 | vLLM+QSA fa4:mean:512 | G1b vLLM default | G1b HF+QSA64 | first token = dense | top-5 overlap | QSA layer calls |
|---|---|---|---|---|---|---|---|
| 32768 | 941.12 | 754.03 (1.25x) | 738.96 (1.27x) | 940.51 | 1109.72 | yes,yes | 5/5,5/5 | 180,180 |
| 65536 | 2902.95 | 1575.46 (1.84x) | 1485.4 (1.95x) | 2926.25 | 2294.14 | yes,yes | 5/5,5/5 | 180,180 |


Window PPL for QSA top-64 (HF, same selection, G1b): 32K +0.26 %, 64K +0.69 %, 127K +1.89 %

**G1c gate (>= 1.2x vs vLLM dense end-to-end at 64K with the G1b top-64 (+0.69 % PPL)): PASS**
