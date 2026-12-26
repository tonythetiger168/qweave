# G2: long-context accuracy, Qwen/Qwen3-4B, vLLM 0.34.0, QSA top-64 (min_len 32768)

Score = fraction of required answers found (RULER-style), or MC accuracy (LongBench v2). Same prompts, greedy, for both arms.

| length | task | n | dense | fa4:mean:512 | fa4:maxk:0 | fa4:maxk:512 | fa4:mean:2048 | fa4:mean:512 - dense | fa4:maxk:0 - dense | fa4:maxk:512 - dense | fa4:mean:2048 - dense |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 33000 | niah_multikey | 25 | 100.0 | 100.0 | 80.0 | 100.0 | 100.0 | +0.0 | -20.0 | +0.0 | +0.0 |
| 33000 | niah_multivalue | 25 | 75.0 | 70.0 | 68.0 | 66.0 | 71.0 | -5.0 | -7.0 | -9.0 | -4.0 |
| 33000 | niah_single | 25 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | +0.0 | +0.0 | +0.0 | +0.0 |
| 33000 | vt | 25 | 33.6 | 40.0 | 24.0 | 39.2 | 35.2 | +6.4 | -9.6 | +5.6 | +1.6 |
| 65000 | niah_multikey | 25 | 92.0 | 92.0 | 72.0 | 84.0 | 92.0 | +0.0 | -20.0 | -8.0 | +0.0 |
| 65000 | niah_multivalue | 25 | 71.0 | 60.0 | 60.0 | 57.0 | 59.0 | -11.0 | -11.0 | -14.0 | -12.0 |
| 65000 | niah_single | 25 | 100.0 | 100.0 | 96.0 | 100.0 | 100.0 | +0.0 | -4.0 | +0.0 | +0.0 |
| 65000 | vt | 25 | 25.6 | 24.8 | 15.2 | 28.0 | 22.4 | -0.8 | -10.4 | +2.4 | -3.2 |

- dense: wall 448.1 s for 200 prompts, QSA layer calls 0
- fa4:mean:512: wall 293.4 s for 200 prompts, QSA layer calls 7200, kernel fa4
- fa4:maxk:0: wall 317.9 s for 200 prompts, QSA layer calls 7200, kernel fa4
- fa4:maxk:512: wall 324.9 s for 200 prompts, QSA layer calls 7200, kernel fa4
- fa4:mean:2048: wall 305.4 s for 200 prompts, QSA layer calls 7200, kernel fa4

Mean QSA - dense per length (pt): {"fa4:mean:512": {"33000": 0.35, "65000": -2.95}, "fa4:maxk:0": {"33000": -9.15, "65000": -11.35}, "fa4:maxk:512": {"33000": -0.85, "65000": -4.9}, "fa4:mean:2048": {"33000": -0.6, "65000": -3.8}}

**G2 gate (RULER-style mean score drop (QSA - dense) <= 2 pt at 32K and 64K): FAIL**

## Verdict (2026-12-12)

Dense arm and the first three QSA arms from pod `en36xhf8fl8t13` (G2b); `fa4:mean:2048` from pod `q4p0z4exoyp4os` on the identical 200 prompts (seed 0, checked).
Both pods terminated; G2b + G2c about US$3.8.

- **Fix that works: dense attention for the last 512 prompt tokens (the question), block-mean scoring kept** (`fa4:mean:512`):
  33K +0.4 pt (even with dense), 65K -3.0 pt vs dense. Before the fix (G2): -11 / -15 pt.
- Remaining loss is one task: listing all 4 values of one key at 65K (-11 pt). Single needle, multi-key and variable tracking match dense.
- Max-key block scoring does not help (-9 / -11 pt without the tail, worse than mean with the tail). A bigger tail (2048) is no better than 512.
- Speed with the fix (speed/G1C_RESULTS.md): 1.27x at 32K, **1.95x at 64K** vs vLLM dense (tail 2048: 1.25x / 1.84x).
- Gate (<= 2 pt mean drop at 32K and 64K) still FAILS at 64K by about 1 pt; n = 25 per task, so +-5 pt noise per task.
