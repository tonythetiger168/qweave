# G2: long-context accuracy, openai/gpt-oss-20b, vLLM 0.34.0, QSA top-64 (min_len 32768)

Score = fraction of required answers found (RULER-style), or MC accuracy (LongBench v2). Same prompts, greedy, for both arms.

| length | task | n | dense | fa4:mean:512 | fa4:mean:512:128 | fa4:mean:512:256 | fa4:mean:512 - dense | fa4:mean:512:128 - dense | fa4:mean:512:256 - dense |
|---|---|---|---|---|---|---|---|---|---|
| 33000 | niah_multikey | 25 | 100.0 | 96.0 | 100.0 | 100.0 | -4.0 | +0.0 | +0.0 |
| 33000 | niah_multivalue | 25 | 96.0 | 84.0 | 95.0 | 96.0 | -12.0 | -1.0 | +0.0 |
| 33000 | niah_single | 25 | 100.0 | 100.0 | 100.0 | 100.0 | +0.0 | +0.0 | +0.0 |
| 33000 | vt | 25 | 29.6 | 26.4 | 27.2 | 30.4 | -3.2 | -2.4 | +0.8 |
| 65000 | niah_multikey | 25 | 96.0 | 72.0 | 96.0 | 100.0 | -24.0 | +0.0 | +4.0 |
| 65000 | niah_multivalue | 25 | 92.0 | 72.0 | 83.0 | 89.0 | -20.0 | -9.0 | -3.0 |
| 65000 | niah_single | 25 | 100.0 | 100.0 | 100.0 | 100.0 | +0.0 | +0.0 | +0.0 |
| 65000 | vt | 25 | 32.0 | 24.0 | 28.8 | 32.0 | -8.0 | -3.2 | +0.0 |

- dense: wall 279.5 s for 200 prompts, QSA layer calls 0
- fa4:mean:512: wall 220.2 s for 200 prompts, QSA layer calls 2400, kernel fa4
- fa4:mean:512:128: wall 239.9 s for 200 prompts, QSA layer calls 2400, kernel fa4
- fa4:mean:512:256: wall 267.8 s for 200 prompts, QSA layer calls 2400, kernel fa4

Mean QSA - dense per length (pt): {"fa4:mean:512": {"33000": -4.8, "65000": -13.0}, "fa4:mean:512:128": {"33000": -0.85, "65000": -3.05}, "fa4:mean:512:256": {"33000": 0.2, "65000": 0.25}}

**G2 gate (RULER-style mean score drop (QSA - dense) <= 2 pt at 32K and 64K): PASS ['fa4:mean:512:256']**
