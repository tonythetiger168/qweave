# qweave

Quantum simulation suite plus **DiracLM**, qweave's quantum-inspired LLM line, with
every claim checked against a named baseline and measured results checked into the repo.

- **Quantum simulators:** state-vector (numpy + torch/CUDA + cuStateVec),
  Clifford/stabilizer with Pauli-frame sampling, MPS, trajectory noise,
  circuit IR + OpenQASM I/O.
- **Error correction:** detector error models, PyMatching, rotated surface code
  and IBM gross code with BP+OSD.
- **Algorithms:** VQE (sparse), QAOA, QPE / IPEA.
- **DiracLM (`phase4_llm/`):** quantum-inspired sparse attention for long prompts,
  an open GRPO training recipe, tensor-network / low-rank compression experiments and
  an open benchmark harness, all on Qwen3. See [DiracLM](#diraclm-v01-preview).

**Hardware project:** [quantum-rd-plan](https://github.com/tonythetiger168/quantum-rd-plan) ·
**License:** [Apache-2.0](LICENSE)

![Roadmap Demo](demo.gif)

---

## DiracLM v0.1-preview

DiracLM is the LLM line of qweave, built by bitstar Inc (Taiwan) on Qwen3. The v0.1
preview is about **speed**: faster long-prompt prefill and cheaper RL training, with
open code and reproducible benchmarks so anyone can check the numbers.

"Quantum-inspired" means classical methods borrowed from quantum physics (tensor
networks, entanglement diagnostics, annealing-style search) running on ordinary GPUs.
No quantum hardware is involved, and we make no quantum-advantage claim.

**Weights:** the Hugging Face link will be added here at release.

### Verified results

| Component | What it is | Result | Evidence |
|---|---|---|---|
| **QSA sparse attention** (quantum-inspired) | Top-k sparse attention for long-prompt prefill | **1.49× faster than FlashAttention (SDPA) at 16K context** with **+0.96% perplexity** (WikiText-103, Qwen3-0.6B); 3.47× at 32K | [QL results §3](docs/QL_RESULTS.md), run `vbhwminemznaek` in [`results/`](results/README.md) |
| **Fast GRPO recipe** (engineering, not quantum) | A lean GRPO loop with vLLM rollouts that skips zero-signal groups | Same recipe as TRL `GRPOTrainer`: **0.387 vs 1.178 H100-hours** for 200 steps (about 1/3), final GSM8K **68.8 vs 67.9** | [QL7 stage A1](results/nj4lu0outmhol3_ql7/README.md) |
| **End-to-end DiracLM-4B speed** | QSA in Qwen3-4B prefill, time to first token | _Pending: GPU check in progress; numbers will be added here_ | — |

Limits, stated up front:

- QSA numbers above are attention-kernel timings on 1× H100. QSA is slower than dense
  below ~16K tokens (0.62× at 8K), so it is meant for prompts of 16K tokens or more.
  It speeds up prefill only; decoding stays dense.
- The GRPO comparison is **one seed** per side on Qwen3-0.6B-Base / GSM8K. More seeds
  are needed before the 1/3 figure is settled. The saving comes from plain
  engineering, not from a quantum-inspired method; the annealing-based selection we
  tried for RL (QL7) did not pay off and is reported below as a negative result.
- Reasoning scores are not expected to change: QSA leaves short prompts and decoding
  untouched, and v0.1 ships no compressed weights.

---

## Status and latest results (2026-12-02)

All GPU numbers are from RunPod H100 80GB runs; raw reports are in
[`results/`](results/README.md). Negative results are kept on purpose.
Several phases are still in open pull requests, linked in the table.

### Quantum simulation and error correction

| Phase | What | Status | Headline result |
|---|---|---|---|
| I | State-vector, Clifford, MPS simulators | ✅ on `main` | All validation suites pass on CPU and H100 |
| II | Noise, DEM + PyMatching decoding | ✅ on `main` (fixed in [#1](https://github.com/tonythetiger168/qweave/pull/1)) | Decoder bug fixed: d=3 repetition code at p=0.1% goes from 2.0% (worse than undecoded 0.65%) to **0.00%**; 33/33 single faults decode correctly |
| III | VQE, QAOA, QPE/IPEA, backends | ✅ on `main` (GPU-host test fix in [#1](https://github.com/tonythetiger168/qweave/pull/1)) | 27 checks pass on CPU and H100 |
| E1 | Rotated surface code, gross code [[144,12,12]] with its circuit-level syndrome cycle, BP+OSD and Relay-BP | ✅ on `main` ([#7](https://github.com/tonythetiger168/qweave/pull/7), [#10](https://github.com/tonythetiger168/qweave/pull/10)) | Surface code matches Stim's generator (d=3: 0.0167 vs 0.0168), threshold ≈ 1.2%, Λ = 2.0 at p=0.5%. Gross code circuit-level pseudo-threshold ≈ 0.75% (published 0.8%). Relay-BP vs BP+OSD-CS7 at p=0.4%: 0/600 vs 6/600 failures, 121 vs 450 ms/shot on CPU |
| E5 | GPU state vector + GPU decoders | ✅ on `main` ([#8](https://github.com/tonythetiger168/qweave/pull/8)) | Torch SV correct on CUDA, ~129× numpy at n=26. cuStateVec backend: 9.4× torch at n=30, fits n=32. Batched GPU BP+OSD on the gross code (p=4%, 100k batch): **2.6 µs/shot** vs `ldpc` 32.7 and CUDA-Q QEC 6.2; for one syndrome at a time `ldpc` (14 µs) stays fastest |
| E2 | Pauli propagation engine, IBM 127-qubit kicked Ising | 🔄 [#11](https://github.com/tonythetiger168/qweave/pull/11) | Matches the exact light-cone values within 1e-3 at 5 steps on 127 qubits; at 20 steps converges for θh = π/8 but not yet for θh ≥ 0.2π |

### DiracLM research phases (Qwen3)

| Phase | What | Status | Headline result |
|---|---|---|---|
| QL1.5 | TN / low-rank compression + heal | ✅ measured, gate **not met** ([#1](https://github.com/tonythetiger168/qweave/pull/1)) | Raw TT/MPO is unusable on trained weights (PPL 21.7 → 7.5×10⁵). Activation-whitened low rank + distillation recovers 97–99% of the gap, but at −11% params MMLU drops 13 pt and GSM8K 34 pt |
| QL2 | Kernels + "quantum annealing" rank allocation | ✅ measured | Greedy is within 0.6–0.9% of optimal; simulated quantum annealing is 19–32% worse and ~2000× slower. Aligned low rank (r=384) is 1.14× dense, misaligned 0.39× |
| QL3 | Quantum-inspired sparse attention (QSA) | ✅ **gate passed** | 1.49× FlashAttention at 16K with +0.96% PPL; 3.47× at 32K (kernel only) |
| QL4 | Open benchmark harness | ✅ delivered | lm-eval + robustness suite; shows PPL hides reasoning collapse (in-domain heal: PPL better than dense, GSM8K 0.0) |
| QL5 | Knowledge-preserving compression (Qwen3-0.6B-Base) | 🔄 gate **FAIL** ([#4](https://github.com/tonythetiger168/qweave/pull/4)) | At −20% params: MMLU −8.7 pt [−9.5, −7.8], GSM8K −7.9 pt (gate −2 / −5); the dense control trained the same way does not drop |
| QL6 | Batch-1 decode speed | 🔄 gate **FAIL**, closed as negative ([#5](https://github.com/tonythetiger168/qweave/pull/5)) | Low rank is 0.80–0.95× dense at batch 1 (kernel-bound, not byte-bound); custom Triton low-rank kernels are worse (0.45× on 0.6B, 0.46× on 4B); 4B speculative decoding 0.61–0.81×; 32K prefill end to end 1.52× (needs 2×) |
| QL7 | RL at ≤0.75× GPU-hours (QUBO prompt / layer selection for GRPO) | ❌ QUBO route negative; fast GRPO loop kept (stage A1, fixes in [#19](https://github.com/tonythetiger168/qweave/pull/19)) | Measured ceilings ≈ 0.87× (prompts) and ≈ 0.97× (layers), so the QUBO levers cannot reach 0.75×. The plain GRPO loop reaches TRL's score at ≈ 0.33× TRL's GPU-hours (one seed): [stage A1](results/nj4lu0outmhol3_ql7/README.md) |
| H2H | Open GRPO recipe on MATH-500 / GPQA-Diamond / BBH | ✅ on `main` ([#14](https://github.com/tonythetiger168/qweave/pull/14)) | Qwen3-0.6B + 3.2 H100-hours of plain GRPO: MATH-500 55.8 → 64.4, BBH 43.6 → 46.8, GPQA-Diamond unchanged (one seed): [write-up](docs/H2H_FERMIQLLM.md) |

**Bottom line so far.** Tensor-network ideas only work on LLM weights after
activation-aware whitening, and even then small models lose knowledge and math
first, and low-rank layers do not speed up batch-1 decode on H100 even with custom
kernels. Quantum-inspired annealing loses to greedy on separable problems. The one
clear win is QSA sparse attention at long context, which is why it is the first
component DiracLM ships, next to the (non-quantum) fast GRPO loop. On the QEC side, qweave now
reproduces published surface-code and gross-code numbers and has a GPU decoder
faster than CUDA-Q QEC at large batch. Full write-ups:
[QL results](docs/QL_RESULTS.md), [surpass plan](docs/FERMIQLLM_SURPASS_PLAN.md),
[QL5 results](https://github.com/tonythetiger168/qweave/blob/claude/ql5-quality/docs/QL5_RESULTS.md),
[QL6 run plan + results](https://github.com/tonythetiger168/qweave/blob/claude/ql6-decode/docs/QL6_RUN_PLAN.md),
[E1 gross code](docs/E1_GROSS_CIRCUIT.md), [E5 GPU results](docs/E5_GPU_RESULTS.md).

### Plans
- [Simulator survey](docs/SURVEY.md) and [2025–2026 quantum research plan](docs/QUANTUM_RESEARCH_PLAN_2026.md) 
- [DiracLM / quantum LLM roadmap](docs/QUANTUM_LLM_ROADMAP.md), [QL7 run plan](docs/QL7_RUN_PLAN.md) and [FermiQLLM investigation](docs/FERMIQLLM_GLOBAL_INVESTIGATION.md)

---

## Simulators

| Simulator | Qubit scale | Memory | Best for |
|---|---|---|---|
| **State-vector** (numpy / torch CUDA / cuStateVec) | ~26 CPU, 30–32 on one H100 | O(2ⁿ) | General circuits, NISQ algorithms |
| **Clifford / stabilizer** | 1000+ | O(n²) | Error correction, surface codes |
| **MPS (tensor network)** | ~100 at low entanglement | O(n·χ²) | Low-entanglement systems |
| **Density matrix / trajectories** | ~12 exact, ~20+ by trajectories | O(4ⁿ) / O(2ⁿ) | Noise modeling, decoherence |

---

## Quick start

```bash
pip install -e .            # numpy + scipy core
pip install -e .[dev]       # + torch, stim, pymatching, qiskit-aer for cross-checks
```

```bash
qweave                      # run all simulator milestones
qweave --phase 1            # or: python __main__.py --phase 1
```

Validation suites (CI runs all of these, see `.github/workflows/ci.yml`):

```bash
python phase1_basic/validate_p0.py
```

```bash
python phase2_noise/validate_p0b.py
```

```bash
python phase3_scale/validate_p0c.py
```

```bash
python phase2_noise/validate_e1.py      # QEC: surface code threshold, gross code
```

```bash
python phase4_llm/validate_ql1.py       # DiracLM: TN compression engine
python phase4_llm/validate_ql7.py       # DiracLM: GRPO selection + QUBO solvers (CPU)
```

### Example: Bell state

```python
from phase1_basic.simulators import StateVectorSimulator

sim = StateVectorSimulator(n_qubits=2)
sim.h(0)
sim.cnot(0, 1)
sim.print_state()
# |00>: 0.707107
# |11>: 0.707107

counts = sim.measure_all(shots=1024)
# {'00': ~512, '11': ~512}
```

### Example: 1000-qubit Clifford circuit

```python
from phase1_basic.simulators import CliffordSimulator

sim = CliffordSimulator(n_qubits=1000)
sim.h(0)
for i in range(999):
    sim.cnot(i, i + 1)
```

### Example: VQE for H₂

```python
from phase3_scale.algorithms import VQE

vqe = VQE(n_qubits=2, n_layers=2)
ham = VQE.hydrogen_molecule_hamiltonian()
result = vqe.optimize(hamiltonian=ham, max_iter=100)
print(f"Ground state energy: {result['best_energy']:.6f} Ha")   # ~ -1.137 Ha
```

### GPU runs on RunPod

Each runner installs its dependencies, runs its stages under a time cap, uploads
reports to a Hugging Face dataset (env `HF_TOKEN`), then stops the pod. For
example, all QL1.5–QL4 phases on one H100 (from PR #1):

```bash
curl -sL https://raw.githubusercontent.com/tonythetiger168/qweave/claude/ql-all-phases/scripts/runpod_all_phases.sh | bash
```

---

## Project structure

```
qweave/
├── __main__.py              # CLI entry (same as the `qweave` console script)
├── phase1_basic/            # SV / Clifford / MPS simulators, circuit IR, backends, GPU backend
├── phase2_noise/            # noise channels, trajectories, DEM + PyMatching, surface code
├── phase3_scale/            # VQE, QAOA, QPE / IPEA, MPS canonical form, sparse VQE
├── phase4_llm/              # DiracLM: QSA attention, GRPO, TN layers, heal, eval
├── scripts/                 # RunPod GPU runners
├── results/                 # raw reports from the GPU runs (see results/README.md)
├── docs/                    # surveys, roadmaps, result write-ups
└── index.html               # interactive roadmap site
```

---

## Integration with the hardware roadmap

| Hardware milestone | Software validation |
|---|---|
| M1.3: single-qubit T1 > 100 µs | P2.1: amplitude damping with γ = 0.001 |
| M1.4: two-qubit gate fidelity > 99% | P2.4: process tomography |
| M2.3: first logical qubit (d=3 surface code) | P2.2 / E1: surface-code syndrome extraction and decoding |
| M2.4: 1,024-qubit engineering sample | P1.2: Clifford simulation of the full chip |
| M3.3: quantum LDPC code | E1: gross code [[144,12,12]] with BP+OSD |
| M3.4: 100+ logical qubits | P3.1–3.3: algorithm benchmarks |

---

## License

Apache License 2.0 — see [LICENSE](LICENSE). Copyright 2026 tony.
