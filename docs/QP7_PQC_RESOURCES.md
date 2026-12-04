# QP7: When does a quantum computer break RSA and ECC? (and why PQC doesn't care)

This is the QP7 resource estimator from `docs/QUANTUM_RESEARCH_PLAN_2026.md`, aimed at the post-quantum cryptography question: how many physical qubits and how much time a Shor attack on RSA-2048 and 256-bit elliptic curves needs on each hardware profile qweave already models, and what that means for the NIST post-quantum standards.

- `phase3_scale/shor_estimate.py`: the estimator (`python phase3_scale/shor_estimate.py` prints the tables below).
- `phase3_scale/validate_qp7.py`: 14 checks, in CI.

## Headline

- **At Gidney's assumptions (0.1% gate error, 1 µs cycle), RSA-2048 takes about 0.9M qubits and 5.5 days, and ECC-256 about 0.57M qubits and 1.6 hours.** The RSA number is the calibration point. The ECC number is a cross-check against Google's 2026 estimate (under 500k qubits, minutes): qubits agree within 15%, and our runtime is about 4 to 10 times slower because the model doesn't add the extra magic-state factories Google uses.
- **At today's Willow noise, RSA-2048 needs about 8.8M qubits (d = 91).** Λ = 2.11 is too close to 1. Willow's gate errors need to come down about 4x (noise x0.23) before RSA-2048 fits under a million qubits.
- **Trapped ions have the noise but not the speed.** Helios fits RSA-2048 into 0.47M qubits, but at an assumed 1 ms QEC cycle it takes about 11 years, and ECC-256 about 50 days.
- **ECC falls first.** It needs about 70x fewer Toffolis than RSA, so it is the first real target. That's why signatures (ECDSA, Ed25519) need replacing as urgently as key exchange.
- **Post-quantum schemes aren't on this chart.** ML-KEM (FIPS 203), ML-DSA (FIPS 204) and SLH-DSA (FIPS 205) have no Shor-style attack. Grover on AES-128 needs 2^64 strictly sequential iterations: even at one 10 µs reaction time per iteration, that's 5.9 million years.

## Model

Every constant is in `shor_estimate.py`:

| quantity | formula / value | source |
|---|---|---|
| logical error per patch per cycle | ε(d) = ε3 · Λ^-(d-3)/2 | qweave surface-code simulations |
| time per Toffoli | max(2.5 · d · cycle, reaction time) | calibrated, lattice-surgery CCZ |
| code distance | smallest odd d with Q · cycles · ε(d) ≤ 0.1 | |
| physical qubits (compact) | 0.763 · Q · d² | calibrated to Gidney's 897,864 (yoked storage) |
| physical qubits (plain) | 2(d+1)² · Q · 1.25 | unoptimised surface-code layout |

Error inputs:
- **Reference (uniform p = 0.1%)**, simulated for this doc with qweave's rotated surface-code memory and PyMatching (3d rounds): ε3 = 2.43e-4 (2M shots), ε5 = 2.92e-5 (4M), ε7 = 2.74e-6 (2M shots, 115 errors), Λ = 9.4.
- **Platforms**: ε3 and Λ from E3 (`docs/E3_NOISE_PROFILES.md`). Superconducting cycle times are from `noise_profiles.py`. Trapped-ion and neutral-atom cycles are **assumed at 1 ms**, an order-of-magnitude figure. Runtime on those platforms scales linearly with it.

Algorithms:
- RSA-2048: 1399 logical qubits, 6.5e9 Toffolis (Gidney, arXiv:2505.15917, 2025).
- ECC-256: about 1200 logical qubits, about 90M Toffolis (Google Quantum AI, 2026, low-qubit variant; published as a zero-knowledge proof of the compiled circuit, not the circuit itself).

## Results

### RSA-2048 (Shor, factoring): 1399 logical qubits, 6.5e+09 Toffolis

| hardware | d | physical qubits (compact) | (plain) | runtime | P(fail) |
|---|---|---|---|---|---|
| uniform p=0.1% (Gidney 2025 assumptions) | 29 | 0.90M | 3.15M | 5.5 days | 0.036 |
| Google Willow | 91 | 8.84M | 29.60M | 18.8 days | 0.062 |
| IBM Heron r2 | 69 | 5.08M | 17.14M | 32.4 days | 0.073 |
| Quantinuum H2 | 27 | 0.78M | 2.74M | 13.9 years | 0.018 |
| Quantinuum Helios | 21 | 0.47M | 1.69M | 10.8 years | 0.099 |
| IonQ Forte | 63 | 4.24M | 14.33M | 32.5 years | 0.055 |
| Neutral atoms | 85 | 7.71M | 25.87M | 43.8 years | 0.09 |

### ECC P-256 / secp256k1 (Shor, discrete log): 1200 logical qubits, 9e+07 Toffolis

| hardware | d | physical qubits (compact) | (plain) | runtime | P(fail) |
|---|---|---|---|---|---|
| uniform p=0.1% (Gidney 2025 assumptions) | 25 | 0.57M | 2.03M | 1.6 h | 0.032 |
| Google Willow | 79 | 5.71M | 19.20M | 5.4 h | 0.057 |
| IBM Heron r2 | 59 | 3.19M | 10.80M | 9.2 h | 0.095 |
| Quantinuum H2 | 23 | 0.48M | 1.73M | 59.9 days | 0.024 |
| Quantinuum Helios | 19 | 0.33M | 1.20M | 49.5 days | 0.02 |
| IonQ Forte | 55 | 2.77M | 9.41M | 143.2 days | 0.038 |
| Neutral atoms | 73 | 4.88M | 16.43M | 190.1 days | 0.098 |

### Noise needed for RSA-2048 under 1M qubits (compact layout)

| platform | noise scale needed | d | runtime at that point |
|---|---|---|---|
| Google Willow | x0.23 | 29 | 6.0 days |
| IBM Heron r2 | x0.29 | 29 | 13.6 days |
| Quantinuum H2 / Helios | already fits | 27 / 21 | 14 / 11 years |
| IonQ Forte | x0.33 | 29 | 15 years |
| Neutral atoms | x0.25 | 29 | 15 years |

Noise scaling uses the standard below-threshold rule (ε3 ∝ p², Λ ∝ 1/p). That's an approximation; re-run `scripts/e3_platform_lambda.py` on a scaled profile for a real number.

## Post-quantum status

| scheme | role | Shor target? | quantum attack |
|---|---|---|---|
| RSA-2048 | key exchange, signature | yes | factoring, above |
| ECDH / ECDSA P-256, secp256k1, Ed25519 | key exchange, signature | yes | discrete log, above |
| ML-KEM-768 (FIPS 203) | key exchange | no | lattice sieving, small quantum speedup; NIST category 3 |
| ML-DSA-65 (FIPS 204) | signature | no | same, NIST category 3 |
| SLH-DSA (FIPS 205) | signature | no | Grover on the hash only |
| AES-128 / AES-256 | symmetric | no | Grover: > 5.9M years for AES-128 (lower bound) |

## What this does not show

- **One calibration point.** κ and the 2.5 d cycles per Toffoli are fitted to Gidney 2025. Every other row is an extrapolation, so read it as order of magnitude.
- **Platform caveats from E3 carry over.** Leakage, crosstalk, heavy-hex routing (Heron) and atom loss aren't modelled, so platform numbers are optimistic.
- **Ion and atom cycle times are assumed.** IonQ's own blueprint (39M Toffolis, 19,397 qubits, 25.7 days for ECC-256) assumes a different architecture and faster per-Toffoli time than our 1 ms cycle.
- **Not a timeline.** It says what a machine needs, not when one will exist. "Harvest now, decrypt later" means data encrypted today with RSA or ECDH is already exposed to that future machine, which is the argument for moving to ML-KEM now.

## Sources

- Gidney, *How to factor 2048 bit RSA integers with less than a million noisy qubits*, arXiv:2505.15917 (2025).
- Google Quantum AI, ECC-256 resource estimate (2026), summarised at https://postquantum.com/quantum-threat-crypto/resource-estimates-blockchain-cryptography/
- IonQ, *The first full-stack blueprint for breaking 256-bit elliptic curve signatures*: https://www.ionq.com/blog/the-first-full-stack-blueprint-for-breaking-256-bit-elliptic-curve-signatures
- NIST FIPS 203, 204, 205 (August 2024).
