"""
E4: magic state cultivation (S proxy) under uniform and per-platform noise.

Sweeps the inject + cultivate stage at d = 3 (and d = 5, keep rate only at
low p) over uniform depolarizing noise p, then runs d = 3 under each platform
profile from phase2_noise/noise_profiles.py.

Run from the project root:
    python scripts/e4_cultivation.py [out.json] [--quick] [--workers N]
"""

import json, sys, time
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, ".")
from phase2_noise.cultivation import cultivation_circuit, sample_cultivation
from phase2_noise.noise_profiles import PROFILES


def run(job):
    d, p, shots, seed = job
    prof = PROFILES[p] if isinstance(p, str) else p
    t0 = time.time()
    r = sample_cultivation(cultivation_circuit(d, prof), shots, seed=seed)
    r["p"] = p
    r["seconds"] = round(time.time() - t0, 1)
    return r


def split(d, p, shots, seed, parts):
    per = shots // parts
    return [(d, p, per, seed * 1000 + k) for k in range(parts)]


def merge(rows):
    out = dict(rows[0])
    out["shots"] = sum(r["shots"] for r in rows)
    out["kept"] = sum(r["kept"] for r in rows)
    out["errors"] = sum(r["errors"] for r in rows)
    out["seconds"] = round(sum(r["seconds"] for r in rows), 1)
    out["keep_rate"] = out["kept"] / out["shots"]
    out["ler"] = out["errors"] / out["kept"] if out["kept"] else float("nan")
    e = out["errors"]
    out["ler_err"] = (e ** 0.5 / out["kept"]) if e else 3.0 / out["kept"]
    out["attempts_per_success"] = 1 / out["keep_rate"] if out["keep_rate"] else float("inf")
    return out


def main():
    args = sys.argv[1:]
    quick = "--quick" in args
    workers = int(args[args.index("--workers") + 1]) if "--workers" in args else 4
    out_path = next((a for a in args if a.endswith(".json")), "e4_cultivation.json")
    scale = 0.01 if quick else 1.0

    plan = [  # (d, p, shots)
        (3, 0.002, 20_000_000), (3, 0.0015, 40_000_000), (3, 0.001, 200_000_000),
        (3, 0.0005, 200_000_000),
        (5, 0.001, 4_000_000), (5, 0.0005, 4_000_000),
    ] + [(3, key, 40_000_000) for key in PROFILES]

    jobs, keys = [], []
    for i, (d, p, n) in enumerate(plan):
        js = split(d, p, max(int(n * scale), workers), 7 + i, workers)
        jobs += js
        keys += [i] * len(js)
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(run, jobs))
    rows = []
    for i in range(len(plan)):
        r = merge([res[k] for k in range(len(res)) if keys[k] == i])
        rows.append(r)
        print(f"d={r['d']} p={r['p']!s:>18}  keep={r['keep_rate']:.4f}  "
              f"errors={r['errors']:>4} / {r['kept']:>10}  LER={r['ler']:.2e} +- {r['ler_err']:.1e}",
              flush=True)
    with open(out_path, "w") as f:
        json.dump(rows, f, indent=1)
    print("wrote", out_path)


if __name__ == "__main__":
    main()
