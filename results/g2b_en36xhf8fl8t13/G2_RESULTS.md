# G2: long-context accuracy, Qwen/Qwen3-4B, vLLM 0.34.0, QSA top-64 (min_len 32768)

Score = fraction of required answers found (RULER-style), or MC accuracy (LongBench v2). Same prompts, greedy, for both arms.

| length | task | n | dense | fa4:mean:512 | fa4:maxk:0 | fa4:maxk:512 | fa4:mean:512 - dense | fa4:maxk:0 - dense | fa4:maxk:512 - dense |
|---|---|---|---|---|---|---|---|---|---|
| 33000 | niah_multikey | 25 | 100.0 | 100.0 | 80.0 | 100.0 | +0.0 | -20.0 | +0.0 |
| 33000 | niah_multivalue | 25 | 75.0 | 70.0 | 68.0 | 66.0 | -5.0 | -7.0 | -9.0 |
| 33000 | niah_single | 25 | 100.0 | 100.0 | 100.0 | 100.0 | +0.0 | +0.0 | +0.0 |
| 33000 | vt | 25 | 33.6 | 40.0 | 24.0 | 39.2 | +6.4 | -9.6 | +5.6 |
| 65000 | niah_multikey | 25 | 92.0 | 92.0 | 72.0 | 84.0 | +0.0 | -20.0 | -8.0 |
| 65000 | niah_multivalue | 25 | 71.0 | 60.0 | 60.0 | 57.0 | -11.0 | -11.0 | -14.0 |
| 65000 | niah_single | 25 | 100.0 | 100.0 | 96.0 | 100.0 | +0.0 | -4.0 | +0.0 |
| 65000 | vt | 25 | 25.6 | 24.8 | 15.2 | 28.0 | -0.8 | -10.4 | +2.4 |

- dense: wall 448.1 s for 200 prompts, QSA layer calls 0
- fa4:mean:512: wall 293.4 s for 200 prompts, QSA layer calls 7200, kernel fa4
- fa4:maxk:0: wall 317.9 s for 200 prompts, QSA layer calls 7200, kernel fa4
- fa4:maxk:512: wall 324.9 s for 200 prompts, QSA layer calls 7200, kernel fa4

Mean QSA - dense per length (pt): {"fa4:mean:512": {"33000": 0.35, "65000": -2.95}, "fa4:maxk:0": {"33000": -9.15, "65000": -11.35}, "fa4:maxk:512": {"33000": -0.85, "65000": -4.9}}

**G2 gate (RULER-style mean score drop (QSA - dense) <= 2 pt at 32K and 64K): FAIL**
