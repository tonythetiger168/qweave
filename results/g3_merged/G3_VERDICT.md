# G3: QSA on a second base model, openai/gpt-oss-20b (2026-12-13)

gpt-oss-20b: MoE (mxfp4), 24 layers alternating 128-token sliding window / full attention,
learned attention sinks, 64 q / 8 kv heads, head dim 64. QSA runs on the 12 full-attention
layers only (sinks passed to FA4 `learnable_sink`; kernel check with sinks OK, max abs err 0.016 bf16).
vLLM 0.34.0, 1x H100 SXM, batch 1, dense 512-token question tail in every QSA arm.

| QSA top-k | prefill 32K vs vLLM dense | prefill 64K vs vLLM dense | RULER-style mean, 33K | 65K |
|---|---|---|---|---|
| 64 (Qwen3-4B default)  | 1.13x | 1.46x | -4.8 pt | -13.0 pt |
| 128                    | 1.01x | 1.28x | -0.85 pt | -3.05 pt |
| 256                    | 0.94x | 1.06x | +0.2 pt | +0.25 pt |

(Qwen3-4B, top-64: 1.27x @32K, 1.95x @64K, +0.4 / -3.0 pt.)

Reading: QSA carries over to a different family, but with a smaller margin. Top-128 gives the
same accuracy cost as the Qwen3-4B claim (about -3 pt at 64K, mostly niah_multivalue) for 1.28x
at 64K, and nothing at 32K. Likely reasons: half the layers are already sliding-window (cheap),
the MoE FFN is a bigger share of prefill time, and the 12 full layers carry all long-range recall,
so they tolerate less sparsity (top-64 loses 24 pt on multikey at 65K).

Speed: pods 2q7xv9anvgzlnu (top-64) and 1mv09v1mqcnqqi (top-128/256), dense measured on both
(650-658 ms @32K, 1728-1732 ms @64K). Accuracy: dense + top-64 from 2q7xv9anvgzlnu, top-128/256 from
1mv09v1mqcnqqi on the identical 200 prompts (seed 0, checked). Scores recomputed with the
thousands-separator fix (gpt-oss writes "6,088,743"). Both pods terminated; total about US$3.7.
