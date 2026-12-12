# G2: long-context accuracy, Qwen/Qwen3-4B, vLLM 0.34.0, QSA top-64 (min_len 32768)

Score = fraction of required answers found (RULER-style), or MC accuracy (LongBench v2). Same prompts, greedy, for both arms.

| length | task | n | dense | fa4 | QSA - dense | same answer |
|---|---|---|---|---|---|---|
| 128000 | niah_multikey | 15 | 86.7 | 60.0 | -26.7 pt | 60 % |
| 128000 | niah_multivalue | 15 | 70.0 | 50.0 | -20.0 pt | 33 % |
| 128000 | niah_single | 15 | 100.0 | 93.3 | -6.7 pt | 93 % |
| 128000 | vt | 15 | 21.3 | 9.3 | -12.0 pt | 47 % |
| 33000 | niah_multikey | 40 | 97.5 | 80.0 | -17.5 pt | 78 % |
| 33000 | niah_multivalue | 40 | 79.4 | 72.5 | -6.9 pt | 48 % |
| 33000 | niah_single | 40 | 100.0 | 90.0 | -10.0 pt | 90 % |
| 33000 | vt | 40 | 34.0 | 24.0 | -10.0 pt | 40 % |
| 65000 | niah_multikey | 40 | 97.5 | 62.5 | -35.0 pt | 65 % |
| 65000 | niah_multivalue | 40 | 71.2 | 60.0 | -11.3 pt | 45 % |
| 65000 | niah_single | 40 | 100.0 | 92.5 | -7.5 pt | 92 % |
| 65000 | vt | 40 | 25.5 | 21.0 | -4.5 pt | 60 % |
| lb | longbench | 60 | 18.3 | 25.0 | +6.7 pt | 80 % |

- dense: wall 1634.3 s for 440 prompts, QSA layer calls 0
- fa4: wall 807.9 s for 440 prompts, QSA layer calls 15840, kernel fa4

Mean QSA - dense per length (pt): {'128000': -16.33, '33000': -11.09, '65000': -14.56, 'lb': 6.67}

**G2 gate (RULER-style mean score drop (QSA - dense) <= 2 pt at 32K and 64K): FAIL**

## Verdict (2026-12-11)

Pod `eiit6iedzj66sl`, 1x H100 Secure, about 60 min (an earlier pod `v072k0qka90a00` was stopped by hand during setup, ~20 min). Both terminated; G2 total about US$6.

**FAIL. QSA top-64 (block-mean q.k selection) loses long-context retrieval**: mean -11 pt at 33K, -15 pt at 65K, -16 pt at 128K.
Worst is multi-key needle retrieval (-17.5 pt at 33K, -35 pt at 65K): with 4 similar needles, a mean-pooled 128-token block
score often does not pick the block holding the asked-for key. Window PPL (+0.69 % at 64K) did not show this.
LongBench v2 (60 items, 33K-127K tokens): dense 18 %, QSA 25 %, both at or below chance (25 %) for a 4B model, so it says nothing either way.

So the G1c 2.0x prefill speed is **not shippable as "same quality"**. Likely fixes to try (CPU work first): dense attention for the
last query blocks (the question), max- instead of mean-pooled block scoring, and a larger top-k at the cost of speed.
