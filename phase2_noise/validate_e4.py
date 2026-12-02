"""
Phase E4 validation suite: magic state cultivation (S proxy).

[1] Colour codes: d=3 is [[7,1,3]], d=5 is [[19,1,5]] (brute-force distance)
[2] Noiseless cultivation circuit keeps every shot with no logical error
[3] Fault distance at d=3 is 3 with flagged stabilizers (no 1 or 2 faults
    pass post-selection and flip the logical), and only 2 without flags
[4] d=3 at uniform p=0.1%: keep rate ~54%, logical error below 2e-5
[5] Quantinuum Helios profile: d=3 cultivation keeps more shots than Willow
"""

import sys, time

sys.path.insert(0, ".")   # run from project root

from phase2_noise.cultivation import (color_code, code_distance, cultivation_circuit,
                                      sample_cultivation, fault_distance, check_matrix,
                                      _gf2_rank)
from phase2_noise.noise_profiles import PROFILES

PASS = True
def check(name, cond, detail=""):
    global PASS
    s = "PASS" if cond else "FAIL"
    if not cond: PASS = False
    print(f"  [{s}] {name} {detail}")


t0 = time.time()
print("=" * 70); print("[1] Colour codes"); print("=" * 70)
for d, n_exp in ((3, 7), (5, 19)):
    n, plaqs, _ = color_code(d)
    H = check_matrix(n, plaqs)
    k = n - 2 * _gf2_rank(H)
    dist = code_distance(n, plaqs)
    check(f"d={d}: [[{n},{k},{dist}]]", n == n_exp and k == 1 and dist == d)

print("=" * 70); print("[2] Noiseless circuit"); print("=" * 70)
for d in (3, 5):
    r = sample_cultivation(cultivation_circuit(d, 0.0), 2000, seed=1)
    check(f"d={d}: keep 100%, 0 errors", r["keep_rate"] == 1.0 and r["errors"] == 0,
          f"(keep {r['keep_rate']:.3f})")

print("=" * 70); print("[3] Fault distance (exhaustive over 1 and 2 faults)"); print("=" * 70)
fd = fault_distance(cultivation_circuit(3, 0.001), 2)
check("d=3 with flags: no 1- or 2-fault logical error", fd == 3, f"(fault distance >= {fd})")
fd0 = fault_distance(cultivation_circuit(3, 0.001, flags=False), 2)
check("d=3 without flags: a 2-fault logical error exists (hook)", fd0 == 2, f"({fd0})")

print("=" * 70); print("[4] d=3, uniform p = 0.1%"); print("=" * 70)
r = sample_cultivation(cultivation_circuit(3, 0.001), 3_000_000, seed=5)
check("keep rate in [0.45, 0.65]", 0.45 <= r["keep_rate"] <= 0.65, f"({r['keep_rate']:.3f})")
check("logical error per kept shot < 2e-5", r["ler"] < 2e-5,
      f"({r['errors']} / {r['kept']})")

print("=" * 70); print("[5] Platform profiles"); print("=" * 70)
rh = sample_cultivation(cultivation_circuit(3, PROFILES["quantinuum_helios"]), 200_000, seed=6)
rw = sample_cultivation(cultivation_circuit(3, PROFILES["google_willow"]), 200_000, seed=6)
check("Helios keeps more shots than Willow", rh["keep_rate"] > rw["keep_rate"],
      f"({rh['keep_rate']:.3f} vs {rw['keep_rate']:.3f})")

print(f"\n{'ALL PASS' if PASS else 'SOME FAILED'} in {time.time() - t0:.1f}s")
sys.exit(0 if PASS else 1)
