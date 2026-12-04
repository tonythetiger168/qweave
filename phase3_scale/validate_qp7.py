"""
QP7 validation: Shor resource estimator (RSA-2048, ECC-256) and the
post-quantum comparison.

[1] eps(d) model matches qweave's own surface-code simulation at p = 0.1%
    (d = 5, 7 from the stored fit; d = 3 re-simulated live with Stim)
[2] Reference machine reproduces Gidney 2025 for RSA-2048
    (calibrated: physical qubits within 5%, runtime under one week)
[3] ECC-256 cross-check against Google 2026 (not calibrated): qubits within
    1.5x of < 500k, runtime no faster than published and within 12x
[4] Monotonic: better hardware never needs more qubits; today's Willow
    noise needs several million qubits for RSA-2048
[5] Post-quantum side: Grover on AES-128 takes > 1e6 years even at one
    reaction time per iteration; ML-KEM / ML-DSA / SLH-DSA are not Shor targets
"""

import sys, time

sys.path.insert(0, ".")   # run from project root

from phase3_scale.shor_estimate import (REFERENCE, PLATFORMS, ATTACKS, PUBLISHED,
                                        estimate, noise_needed, grover_years, PQC_STATUS)

PASS = True
def check(name, cond, detail=""):
    global PASS
    s = "PASS" if cond else "FAIL"
    if not cond: PASS = False
    print(f"  [{s}] {name} {detail}")


t0 = time.time()
rsa, ecc = ATTACKS["rsa2048"], ATTACKS["ecc256"]

print("=" * 70); print("[1] Surface-code error model at p = 0.1%"); print("=" * 70)
for d, sim in ((5, 2.92e-5), (7, 2.74e-6)):
    m = REFERENCE.eps(d)
    check(f"eps({d}) model {m:.3g} vs simulated {sim:.3g}", abs(m / sim - 1) < 0.2)
try:
    from phase2_noise.noise_profiles import NoiseProfile
    from phase2_noise.surface_code import rotated_memory_z_circuit, logical_error_rate, per_round
    res = logical_error_rate(rotated_memory_z_circuit(3, 9, NoiseProfile.uniform(1e-3)),
                             400_000, seed=3)
    e3 = per_round(res['ler'], 9)
    check(f"eps(3) live Stim {e3:.3g} vs model {REFERENCE.eps3:.3g}",
          abs(e3 / REFERENCE.eps3 - 1) < 0.15, f"({res['errors']} errors)")
except ImportError as exc:
    print(f"  [SKIP] live d=3 simulation needs stim + pymatching ({exc})")

print("=" * 70); print("[2] RSA-2048 vs Gidney 2025 (calibration point)"); print("=" * 70)
e = estimate(rsa, REFERENCE)
pub = PUBLISHED["rsa2048"]
check(f"physical qubits {e.physical_qubits:,.0f} vs {pub['physical_qubits']:,}",
      abs(e.physical_qubits / pub["physical_qubits"] - 1) < 0.05, f"(d={e.d})")
check(f"runtime {e.runtime_str()} < 1 week", e.runtime_days < pub["days_max"])
check(f"P(fail) {e.p_fail:.3f} within budget", e.feasible)

print("=" * 70); print("[3] ECC-256 vs Google 2026 (cross-check, not calibrated)"); print("=" * 70)
e = estimate(ecc, REFERENCE)
pub = PUBLISHED["ecc256"]
check(f"physical qubits {e.physical_qubits:,.0f} within 1.5x of < {pub['physical_qubits_max']:,}",
      e.physical_qubits < 1.5 * pub["physical_qubits_max"], f"(d={e.d})")
mins = e.runtime_s / 60
check(f"runtime {mins:.0f} min is conservative and within 12x of {pub['minutes']} min",
      pub["minutes"][0] <= mins <= 12 * pub["minutes"][1])

print("=" * 70); print("[4] Hardware trends"); print("=" * 70)
prev = None
ok = True
for s in (1.0, 0.7, 0.5, 0.3, 0.2):
    q = estimate(rsa, PLATFORMS["google_willow"].scaled(s)).physical_qubits
    ok &= prev is None or q <= prev
    prev = q
check("Willow noise x1 -> x0.2: qubits never increase", ok)
w = estimate(rsa, PLATFORMS["google_willow"])
check(f"RSA-2048 at today's Willow noise needs {w.physical_qubits / 1e6:.1f}M qubits (> 3M)",
      w.feasible and w.physical_qubits > 3e6, f"(d={w.d})")
s = noise_needed(rsa, PLATFORMS["google_willow"])
check(f"Willow needs noise x{s} for < 1M qubits (between x0.1 and x0.5)",
      s is not None and 0.1 <= s <= 0.5)
h = estimate(rsa, PLATFORMS["quantinuum_helios"])
check(f"Helios fits in {h.physical_qubits / 1e6:.2f}M qubits but takes {h.runtime_str()}",
      h.physical_qubits < 1e6 and h.runtime_days > 365)

print("=" * 70); print("[5] Post-quantum side"); print("=" * 70)
y = grover_years(128)
check(f"Grover AES-128 lower bound {y:.3g} years > 1e6", y > 1e6)
pq = [r for r in PQC_STATUS if r["scheme"].startswith(("ML-KEM", "ML-DSA", "SLH-DSA"))]
check("ML-KEM, ML-DSA, SLH-DSA listed and not Shor targets",
      len(pq) == 3 and not any(r["broken_by_shor"] for r in pq))

print("=" * 70)
print(f"QP7 validation {'PASSED' if PASS else 'FAILED'} in {time.time() - t0:.1f}s")
sys.exit(0 if PASS else 1)
