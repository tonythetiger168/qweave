"""
QP7: fault-tolerant resource estimator for Shor-type attacks on RSA and ECC,
and why post-quantum cryptography (ML-KEM, ML-DSA, SLH-DSA) is not exposed.

The model is deliberately small and every constant is written down:

  logical error per patch per cycle   eps(d) = eps3 * Lambda ** (-(d - 3) / 2)
  time per Toffoli                    max(c_tof * d * cycle, reaction)
  total failure                       Q * cycles * eps(d) <= budget
  physical qubits                     kappa * Q * d**2        (compact layout)
                                      2 (d+1)**2 * Q * 1.25   (plain layout)

eps3 and Lambda come from qweave's own surface-code simulations (E3, and the
uniform p = 0.1% point in docs/QP7_PQC_RESOURCES.md), not from a formula.
kappa and c_tof are calibrated once, to Gidney 2025 (arXiv:2505.15917):
RSA-2048 with 1399 logical qubits and 6.5e9 Toffolis on a 0.1% / 1 us /
10 us-reaction machine needs 897,864 physical qubits and under a week.
Everything else (ECC-256, every hardware platform) is extrapolation from that
single calibration point, so treat the numbers as order-of-magnitude.
"""

from dataclasses import dataclass, replace
from typing import Dict, List, Optional
import math


# ----------------------------------------------------------------------------
# Surface-code inputs: per-cycle logical error at d = 3 and suppression Lambda
# ----------------------------------------------------------------------------

@dataclass(frozen=True)
class QECPoint:
    name: str
    eps3: float          # logical error per cycle per patch at d = 3
    lam: float           # Lambda = eps_d / eps_{d+2}
    cycle_us: float      # surface-code cycle time
    reaction_us: float   # measure -> decode -> feed-forward latency
    note: str = ""

    def eps(self, d: int) -> float:
        return self.eps3 * self.lam ** (-(d - 3) / 2)

    def scaled(self, s: float) -> "QECPoint":
        """Physical error rates multiplied by s (s < 1 is better hardware).

        Standard below-threshold scaling: eps3 ~ p**2 and Lambda ~ 1/p.
        Approximate; re-run the E3 simulation for a real number."""
        return replace(self, name=f"{self.name} (noise x{s:g})",
                       eps3=self.eps3 * s ** 2, lam=self.lam / s)


# Uniform p = 0.1% (Gidney's assumption), simulated with qweave's rotated
# surface-code memory + PyMatching, 3d rounds: eps3 = 2.43e-4 (2M shots),
# eps5 = 2.92e-5 (4M), eps7 = 2.74e-6 (2M, 115 errors); geometric-mean Lambda 9.4.
REFERENCE = QECPoint("uniform p=0.1% (Gidney 2025 assumptions)",
                     eps3=2.43e-4, lam=9.4, cycle_us=1.0, reaction_us=10.0,
                     note="qweave simulation, see docs/QP7_PQC_RESOURCES.md")

# eps3 and Lambda from docs/E3_NOISE_PROFILES.md (qweave simulation of each
# platform's published gate numbers). Cycle times: superconducting from
# noise_profiles.py; trapped ions and neutral atoms are ASSUMED at 1 ms, an
# order-of-magnitude figure for a full QEC round with shuttling / readout.
PLATFORMS: Dict[str, QECPoint] = {
    "google_willow": QECPoint("Google Willow", 5.6e-3, 2.11, 1.1, 10.0,
                              "Lambda checked against Nature 638, 920 (2.14)"),
    "ibm_heron": QECPoint("IBM Heron r2", 3.8e-3, 2.64, 2.5, 10.0,
                          "heavy-hex: Lambda is an upper bound"),
    "quantinuum_h2": QECPoint("Quantinuum H2", 1.3e-4, 11.3, 1000.0, 1000.0,
                              "cycle time assumed 1 ms"),
    "quantinuum_helios": QECPoint("Quantinuum Helios", 6.7e-5, 19.0, 1000.0, 1000.0,
                                  "cycle time assumed 1 ms"),
    "ionq_forte": QECPoint("IonQ Forte", 1.9e-3, 2.86, 1000.0, 1000.0,
                           "cycle time assumed 1 ms"),
    "neutral_atom": QECPoint("Neutral atoms", 3.5e-3, 2.18, 1000.0, 1000.0,
                             "cycle time assumed 1 ms; erasure not modelled"),
}


# ----------------------------------------------------------------------------
# Algorithms: logical qubits and Toffoli count, from the published papers
# ----------------------------------------------------------------------------

@dataclass(frozen=True)
class Attack:
    name: str
    logical_qubits: int
    toffolis: float
    source: str


ATTACKS: Dict[str, Attack] = {
    "rsa2048": Attack("RSA-2048 (Shor, factoring)", 1399, 6.5e9,
                      "Gidney, arXiv:2505.15917 (2025)"),
    "ecc256": Attack("ECC P-256 / secp256k1 (Shor, discrete log)", 1200, 9.0e7,
                     "Google Quantum AI 2026 low-qubit variant (~1200 logical, "
                     "~90M Toffoli; published as a ZK proof of the compiled circuit)"),
}

# Published end-to-end numbers, used only as cross-checks.
PUBLISHED = {
    "rsa2048": dict(physical_qubits=897_864, days_max=7.0,
                    source="Gidney 2025: 897,864 qubits, < 1 week"),
    "ecc256": dict(physical_qubits_max=500_000, minutes=(9, 23),
                   source="Google 2026: < 500k qubits, minutes"),
}


# ----------------------------------------------------------------------------
# Layout constants (calibrated to Gidney 2025, see module docstring)
# ----------------------------------------------------------------------------

C_TOF = 2.5        # cycles per Toffoli, in units of d (lattice-surgery CCZ)
BUDGET = 0.1       # allowed probability that a run fails
KAPPA = 0.763      # physical qubits per logical per d**2, compact (yoked) layout
                   # = 897,864 / (1399 * 29**2), Gidney's count at our chosen d
PLAIN_ROUTING = 1.25


@dataclass
class Estimate:
    attack: str
    platform: str
    d: int
    physical_qubits: float
    physical_qubits_plain: float
    runtime_s: float
    p_fail: float
    feasible: bool

    @property
    def runtime_days(self) -> float:
        return self.runtime_s / 86400

    def runtime_str(self) -> str:
        s = self.runtime_s
        if s < 3600: return f"{s / 60:.0f} min"
        if s < 86400 * 2: return f"{s / 3600:.1f} h"
        if s < 86400 * 365 * 2: return f"{s / 86400:.1f} days"
        return f"{s / 86400 / 365:.3g} years"


def estimate(attack: Attack, qec: QECPoint, budget: float = BUDGET,
             d_max: int = 151, kappa: float = KAPPA, c_tof: float = C_TOF) -> Estimate:
    """Smallest odd distance whose total failure probability is within budget."""
    last = None
    for d in range(3, d_max + 1, 2):
        t_tof_us = max(c_tof * d * qec.cycle_us, qec.reaction_us)
        runtime_us = attack.toffolis * t_tof_us
        cycles = runtime_us / qec.cycle_us
        p_fail = attack.logical_qubits * cycles * qec.eps(d)
        last = Estimate(attack.name, qec.name, d,
                        kappa * attack.logical_qubits * d ** 2,
                        2 * (d + 1) ** 2 * attack.logical_qubits * PLAIN_ROUTING,
                        runtime_us * 1e-6, p_fail, p_fail <= budget)
        if p_fail <= budget:
            return last
    return last   # not feasible below d_max (Lambda too close to 1)


def noise_needed(attack: Attack, qec: QECPoint, max_qubits: float = 1e6) -> Optional[float]:
    """Largest noise scale s (relative to qec) that fits under max_qubits
    (compact layout), or None if it already fits at s = 1. Runtime is not a
    target here: on slow-cycle hardware it is set by the cycle time, not noise."""
    if estimate(attack, qec).physical_qubits <= max_qubits:
        return None
    for s in [x / 100 for x in range(99, 0, -1)]:
        e = estimate(attack, qec.scaled(s))
        if e.feasible and e.physical_qubits <= max_qubits:
            return s
    return 0.0


# ----------------------------------------------------------------------------
# Post-quantum side: what a quantum computer does NOT break
# ----------------------------------------------------------------------------

def grover_years(key_bits: int, reaction_us: float = 10.0) -> float:
    """Lower bound on a Grover key search: 2**(k/2) strictly sequential
    iterations, generously costed at ONE reaction time each (a real AES oracle
    is thousands of Toffoli layers deep). Parallel machines only gain sqrt."""
    return 2 ** (key_bits / 2) * reaction_us * 1e-6 / (86400 * 365)


PQC_STATUS: List[dict] = [
    dict(scheme="RSA-2048", kind="key exchange / signature", broken_by_shor=True,
         note="factoring: see estimate"),
    dict(scheme="ECDH / ECDSA P-256, secp256k1, Ed25519", kind="key exchange / signature",
         broken_by_shor=True, note="discrete log: see estimate"),
    dict(scheme="ML-KEM-768 (FIPS 203, Kyber)", kind="key exchange", broken_by_shor=False,
         note="module lattices; best quantum attacks are lattice sieving with a "
              "small speedup; NIST category 3"),
    dict(scheme="ML-DSA-65 (FIPS 204, Dilithium)", kind="signature", broken_by_shor=False,
         note="module lattices; NIST category 3"),
    dict(scheme="SLH-DSA (FIPS 205, SPHINCS+)", kind="signature", broken_by_shor=False,
         note="hash-based; quantum attack is Grover on the hash only"),
    dict(scheme="AES-128 / AES-256", kind="symmetric", broken_by_shor=False,
         note="Grover only; see grover_years()"),
]


def report(platforms=None) -> str:
    """Markdown tables for the docs."""
    platforms = platforms or PLATFORMS
    out = []
    for key, atk in ATTACKS.items():
        out.append(f"\n### {atk.name}: {atk.logical_qubits} logical qubits, "
                   f"{atk.toffolis:.2g} Toffolis\n")
        out.append("| hardware | d | physical qubits (compact) | (plain) | runtime | P(fail) |")
        out.append("|---|---|---|---|---|---|")
        for q in [REFERENCE] + list(platforms.values()):
            e = estimate(atk, q)
            if not e.feasible:
                out.append(f"| {q.name} | > 151 | not feasible | | | |")
                continue
            out.append(f"| {q.name} | {e.d} | {e.physical_qubits / 1e6:.2f}M | "
                       f"{e.physical_qubits_plain / 1e6:.2f}M | {e.runtime_str()} | "
                       f"{e.p_fail:.2g} |")
    return "\n".join(out)


if __name__ == "__main__":
    print(report())
    for name, q in PLATFORMS.items():
        s = noise_needed(ATTACKS["rsa2048"], q)
        if s is None:
            print(f"{name}: RSA-2048 already fits under 1M qubits")
        else:
            e = estimate(ATTACKS["rsa2048"], q.scaled(s))
            print(f"{name}: RSA-2048 under 1M qubits needs noise x{s:g} "
                  f"(d={e.d}, runtime {e.runtime_str()})")
    print(f"Grover AES-128 lower bound: {grover_years(128):.3g} years")
