# E4: Magic state cultivation benchmark (2026-12-02)

Why now: in November 2026 Q-CTRL reported magic state cultivation with lattice-surgery escape on IBM Nighthawk (arXiv:2611.22035, d = 5, T fidelity above 0.99 ten rounds after escape at about 5% retention). Google reported 0.9999(1) at 8% retention on its own hardware (arXiv:2512.13908). This adds a CPU benchmark of the same protocol to qweave, so we can put numbers next to those results.

Code:
- `phase2_noise/cultivation.py`: colour codes, the cultivation circuit, Monte Carlo sampling, and an exact low-order fault search.
- `phase2_noise/noise_profiles.py`: new `quantinuum_helios` profile.
- `scripts/e4_cultivation.py`: the sweep. Results are in `results/e4_cultivation/e4_cultivation.json`.

Checks: `phase2_noise/validate_e4.py` runs in CI in about 5 s. Everything ran on CPU (4 cores, about 16 CPU-minutes for the full sweep).

## What is simulated
This follows Gidney, Shutty and Jones, "Magic state cultivation" (arXiv:2409.17595, 2024), for the **inject + cultivate** stage.

1. **Injection.** A noisy, non-fault-tolerant encoder prepares the logical state in a triangular colour code ([[7,1,3]] at d = 3, [[19,1,5]] at d = 5). Every gate in it is noisy.
2. **Cultivation.** A stabilizer round, then a transversal logical check, repeated: 2 checks at d = 3 (one double-check) and 4 at d = 5. Each stabilizer ancilla has a flag qubit.
3. **Readout.** A noiseless round of stabilizers and logical measurement scores the output state.

Every measurement is post-selected. A shot is kept only if every detector, flag and check agrees, and the final stabilizers are clean. A kept shot is a logical error if the logical value is flipped.

**S proxy.** T gates aren't Clifford, so Stim can't run the real circuit. As in the paper, every T is replaced by S. The state |T> becomes |i>, and the H_XY check becomes a transversal Y check (S†, CX, S around one ancilla). The gate count and fault paths stay the same. Gidney et al. report that the true T circuit has about **2×** the logical error of the S proxy at d = 3. Read our numbers as S-proxy numbers.

**Noise.** Uniform depolarizing: every gate, reset, measurement and idle qubit in each layer fails with probability p. For device profiles, idle qubits use the profile's single-qubit rate. T1/T2 idling isn't included here, because the gate-time model doesn't need it at these depths.

## Results: uniform depolarizing noise, d = 3

| p | keep rate | attempts per kept state | logical error per kept state (S proxy) | errors / kept shots |
|---|---|---|---|---|
| 0.05% | 73.3% | 1.36 | 2.2e-7 ± 0.4e-7 | 32 / 146.5M |
| 0.10% | 53.7% | 1.86 | **1.9e-6 ± 0.1e-6** | 207 / 107.4M |
| 0.15% | 39.4% | 2.54 | 5.8e-6 ± 0.6e-6 | 91 / 15.8M |
| 0.20% | 28.9% | 3.46 | 1.6e-5 ± 0.2e-5 | 95 / 5.8M |

- **Scaling is p³.** The slope is 3.15 from 0.05% to 0.1% and 3.09 from 0.1% to 0.2%. This matches the exhaustive fault search: no single fault and no pair of faults passes post-selection with a wrong logical (`fault_distance`, validate_e4 [3]).
- **Comparison with published numbers.** At p = 0.1%, our S proxy gives 1.9e-6, or about **4e-6 after the 2× T correction**. Published d = 3 figures are about **3e-6** at the same noise. I took that figure from secondary citations, because arxiv.org is blocked from this environment, so check it against the paper before quoting. The two agree to within the precision of the T/S factor.
- **Keep rate is lower than the paper's.** Our injection is a generic graph-state encoder (12 two-qubit gates). The paper uses a purpose-built injection circuit with fewer gates. That changes the cost per kept state, not the error per kept state.

### Flags matter
Without flag qubits, the fault distance at d = 3 is only 2. A hook error in the last Z round puts a weight-2 Z error on the data. The Y check can't see it, because it has even weight. One more fault then completes a weight-3 logical. validate_e4 [3] checks both cases. The paper avoids this with its own circuit layout. Here, one flag per ancilla fixes it.

## Results: d = 5
Here, d = 5 injects straight into the [[19,1,5]] code. The paper grows from d = 3 instead, and we didn't build that step. The direct encoder has 62 noisy two-qubit gates, and each of the 4 checks is a serial chain of 19 CX, so most shots are discarded:

| p | keep rate | logical errors / kept |
|---|---|---|
| 0.05% | 10.2% | 0 / 406k (< 7e-6) |
| 0.10% | 1.0% | 0 / 41k (< 7e-5) |

With these keep rates, CPU sampling can't reach the paper's d = 5 regime, about 1e-9 end to end. Doing that needs the grow step plus importance sampling. This is the main gap. See the next steps.

## Results: platform profiles, d = 3 (S proxy)

| platform | keep rate | logical error per kept state |
|---|---|---|
| Google Willow | 49.3% | 4.1e-7 ± 1.4e-7 (8 errors) |
| IBM Heron r2 | 46.0% | 3.3e-7 ± 1.3e-7 (6) |
| Quantinuum H2 | 84.9% | < 9e-8 (0 in 34M) |
| **Quantinuum Helios** | **90.5%** | < 8e-8 (0 in 36M) |
| IonQ Forte | 53.2% | 2.4e-7 ± 1.1e-7 (5) |
| Neutral atoms | 34.6% | 1.6e-6 ± 0.3e-6 (22) |

At d = 5, IBM Heron r2 keeps 0.8% and Willow 1.1% (1M shots each, 0 errors). Q-CTRL kept about 5% at d = 5 on Nighthawk with a hardware-optimised circuit, against our 0.8% with a generic encoder. That gap is about what you'd expect between a generic encoder and a tuned one, not evidence that either result is wrong.

Caveats are the same as for E3:
- The profiles are public medians, not device calibrations.
- Leakage, crosstalk, and the slow cycle time of trapped ions aren't modelled.
- Heron's heavy-hex connectivity isn't modelled either. The colour code needs degree-3 couplings plus flags, so the Heron number assumes free routing.

## Quantinuum Helios profile
The profile uses arXiv:2511.05465 (2025): 1q 2.5e-5, 2q 7.9e-4, SPAM 4.8e-4, split evenly between preparation and measurement. In the E3 surface-code memory sweep (3d rounds, PyMatching), it gives:

| | ε3 | ε5 | ε7 | Λ |
|---|---|---|---|---|
| Quantinuum Helios | 6.7e-5 | 4.3e-6 | 1.9e-7 | **~19** (3→5: 15.5, 5→7: 22.8) |

The ε7 value rests on 16 errors in 4M shots, so Λ is rough. For comparison, H2 gives 11.3 in E3. The trapped-ion caveats from E3 apply: cycle time is ignored.

## Next steps
1. **The d = 3 → 5 grow step** (paper §3), so d = 5 keep rates match the paper. Add importance sampling (or the exact Pauli-propagation method of arXiv:2609.18922) to reach 1e-9.
2. **Escape to the surface code** with lattice surgery (Q-CTRL) or grafting (Gidney). This would reuse `surface_code.py` and PyMatching.
3. **A true T-gate check at d = 3** with the state-vector simulator from phase 1 (20 qubits fit), to measure the T/S factor ourselves instead of quoting 2×.
4. **An IBM Nighthawk profile** (square lattice, 120q), once IBM publishes median error rates.
