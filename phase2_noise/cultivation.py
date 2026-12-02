"""
Phase E4: magic state cultivation (Clifford proxy)
===================================================
A CPU benchmark of the "inject + cultivate" stage of magic state cultivation
(Gidney, Shutty, Jones, arXiv:2409.17595, 2024).

Idea of cultivation: put a noisy |T> into a small colour code, then measure
the transversal logical operator that |T> is an eigenstate of (H_XY = T X T^dag)
several times, with stabilizer rounds in between. Any shot where a check or a
stabilizer disagrees is thrown away. What survives is a much cleaner |T>.

T gates are not Clifford, so Stim cannot simulate the real circuit. Like the
paper, we replace every T by S (the "S proxy"): |T> becomes |i> = S|+>, the
H_XY check becomes a transversal Y check built as S^dag, CX, S around an
ancilla. The circuit is then Clifford and has the same layout, gate count and
fault paths. Gidney et al. report that the true T circuit has roughly twice the
logical error of the S proxy at d = 3, so treat our numbers as that kind of
estimate.

What we build (per distance d = 3 or 5, triangular 6.6.6 colour code):

  1. injection   noisy non-fault-tolerant encoder of |i_L> (graph-state form,
                 every gate noisy), standing in for the paper's injection
  2. cultivate   repeat ``checks`` times:
                     stabilizer round (all X and Z plaquettes, one ancilla each)
                     logical check (ancilla, n x [S^dag, CX, S], MX)
                 then a last stabilizer round
  3. readout     a noiseless round of stabilizers and logical Y (the "perfect
                 final measurement" used to score the state)

Every noisy measurement is a detector and is post-selected (kept only if all
are 0). By default the final noiseless syndrome is post-selected too, and a
kept shot is a logical error if logical Y is flipped. (Option: decode the
final syndrome with a lookup table instead; see ``sample_cultivation``.)

Not modelled: the d = 3 -> d = 5 growth step (our d = 5 injects straight into
the d = 5 code, which discards more), and the escape to a large surface code.
"""

from dataclasses import dataclass
from itertools import combinations
from typing import Dict, List, Optional, Sequence, Tuple
import math
import numpy as np

from phase2_noise.noise_profiles import NoiseProfile


# ---------------------------------------------------------------------------
# colour code geometry
# ---------------------------------------------------------------------------

def color_code(d: int) -> Tuple[int, List[List[int]], List[Tuple[float, float]]]:
    """Triangular 6.6.6 colour code of odd distance d.

    Returns (n, plaquettes, coords). Each plaquette is both an X and a Z
    stabilizer. Built as the honeycomb dual of a triangular lattice patch:
    lattice points of colour 1 are plaquettes, the other points are qubits.
    """
    if d < 3 or d % 2 == 0:
        raise ValueError("distance must be odd and >= 3")
    L = 3 * (d - 1) // 2
    pts = [(a, b) for a in range(L + 1) for b in range(L + 1) if a + b <= L]
    col = lambda p: (p[0] - p[1]) % 3
    qubits = [p for p in pts if col(p) != 1]
    qi = {p: i for i, p in enumerate(qubits)}
    nb = [(1, 0), (1, -1), (0, -1), (-1, 0), (-1, 1), (0, 1)]   # cyclic order
    plaqs = []
    for p in pts:
        if col(p) == 1:
            s = [qi[(p[0] + dx, p[1] + dy)] for dx, dy in nb
                 if (p[0] + dx, p[1] + dy) in qi]
            if len(s) >= 4:
                plaqs.append(s)
    coords = [(a + b / 2, b * math.sqrt(3) / 2) for a, b in qubits]
    return len(qubits), plaqs, coords


def check_matrix(n: int, plaqs: List[List[int]]) -> np.ndarray:
    H = np.zeros((len(plaqs), n), dtype=np.uint8)
    for i, s in enumerate(plaqs):
        H[i, s] = 1
    return H


def _gf2_rank(M: np.ndarray) -> int:
    M = M.copy() % 2
    r = 0
    for c in range(M.shape[1]):
        piv = np.nonzero(M[r:, c])[0]
        if len(piv) == 0:
            continue
        M[[r, r + piv[0]]] = M[[r + piv[0], r]]
        rows = np.nonzero(M[:, c])[0]
        for i in rows:
            if i != r:
                M[i] ^= M[r]
        r += 1
        if r == M.shape[0]:
            break
    return r


def code_distance(n: int, plaqs: List[List[int]], max_w: int = 7) -> int:
    """Smallest weight of a nontrivial logical (brute force, X = Z for this CSS code)."""
    H = check_matrix(n, plaqs)
    r = _gf2_rank(H)
    for w in range(1, max_w + 1):
        for supp in combinations(range(n), w):
            v = np.zeros(n, dtype=np.uint8); v[list(supp)] = 1
            if np.any(H @ v % 2):
                continue
            # in the kernel; nontrivial iff not in the row space of H
            if _gf2_rank(np.vstack([H, v])) > r:
                return w
    return -1


def lookup_table(n: int, plaqs: List[List[int]], t: int) -> Dict[bytes, int]:
    """syndrome -> parity of a minimum-weight correction (weight <= t)."""
    H = check_matrix(n, plaqs)
    table: Dict[bytes, int] = {np.zeros(len(plaqs), np.uint8).tobytes(): 0}
    for w in range(1, t + 1):
        for supp in combinations(range(n), w):
            s = (H[:, list(supp)].sum(axis=1) % 2).astype(np.uint8).tobytes()
            table.setdefault(s, w % 2)
    return table


# ---------------------------------------------------------------------------
# circuit
# ---------------------------------------------------------------------------

@dataclass
class CultivationCircuit:
    circuit: "object"          # stim.Circuit
    d: int
    n_data: int
    n_qubits: int
    n_post: int                # detectors that are post-selected
    n_final: int               # final noiseless syndrome detectors (X then Z)
    plaqs: List[List[int]]


class _Builder:
    """Appends gates to a stim circuit with layer-by-layer idle noise."""

    def __init__(self, prof: NoiseProfile, n_qubits: int, idle: bool):
        import stim
        self.c = stim.Circuit()
        self.prof = prof
        self.nq = n_qubits
        self.idle = idle and prof.p1 > 0

    def layer(self, ops: List[Tuple[str, List[int]]]):
        """ops act on disjoint qubits; idle qubits get DEPOLARIZE1(p1)."""
        busy = set()
        p = self.prof
        for name, tg in ops:
            if not tg:
                continue
            busy.update(tg)
            if name in ("R", "RX"):
                self.c.append(name, tg)
                if p.p_reset > 0:
                    self.c.append("X_ERROR" if name == "R" else "Z_ERROR", tg, p.p_reset)
            elif name in ("M", "MX"):
                if p.p_meas > 0:
                    self.c.append("X_ERROR" if name == "M" else "Z_ERROR", tg, p.p_meas)
                self.c.append(name, tg)
            elif name in ("CX", "CZ", "CY"):
                self.c.append(name, tg)
                if p.p2 > 0:
                    self.c.append("DEPOLARIZE2", tg, p.p2)
            else:
                self.c.append(name, tg)
                if p.p1 > 0:
                    self.c.append("DEPOLARIZE1", tg, p.p1)
        if self.idle:
            rest = [q for q in range(self.nq) if q not in busy]
            if rest:
                self.c.append("DEPOLARIZE1", rest, self.prof.p1)
        self.c.append("TICK")


def _schedule_pairs(pairs: List[Tuple[int, int]]) -> List[List[Tuple[int, int]]]:
    """Greedy in-order packing of 2q gates into layers (no qubit used twice)."""
    layers: List[List[Tuple[int, int]]] = []
    last: Dict[int, int] = {}
    for a, b in pairs:
        k = max(last.get(a, -1), last.get(b, -1)) + 1
        while len(layers) <= k:
            layers.append([])
        layers[k].append((a, b))
        last[a] = last[b] = k
    return layers


def cultivation_circuit(d: int, p, checks: Optional[int] = None,
                        idle: bool = True, final_rounds: int = 0,
                        flags: bool = True) -> CultivationCircuit:
    """Build the S-proxy inject + cultivate circuit at distance d.

    ``p`` is a float (uniform depolarizing, every location fails with
    probability p, idle qubits included) or a ``NoiseProfile``.
    ``checks`` = number of logical H_XY (proxy: Y) checks; default 2 at d=3
    (one double-check) and 4 at d=5 (as in the paper, which double-checks at
    every distance after growing).
    """
    import stim

    prof = p if isinstance(p, NoiseProfile) else NoiseProfile.uniform(float(p))
    if checks is None:
        checks = 2 if d == 3 else 4
    n, plaqs, coords = color_code(d)
    m = len(plaqs)
    data = list(range(n))
    xa = list(range(n, n + m))            # X-stabilizer ancillas
    za = list(range(n + m, n + 2 * m))    # Z-stabilizer ancillas
    la = n + 2 * m                        # logical-check ancilla
    xf = list(range(n + 2 * m + 1, n + 3 * m + 1))   # flags for X ancillas
    zf = list(range(n + 3 * m + 1, n + 4 * m + 1))   # flags for Z ancillas
    nq = n + 4 * m + 1 if flags else n + 2 * m + 1
    B = _Builder(prof, nq, idle)
    c = B.c
    for q, (x, y) in enumerate(coords):
        c.append("QUBIT_COORDS", [q], [x, y])

    # 1. injection: noisy encoder of |i_L> = +1 eigenstate of all plaquettes and Y^n
    stabs = []
    for s in plaqs:
        for P in "XZ":
            ps = stim.PauliString(n)
            for q in s:
                ps[q] = P
            stabs.append(ps)
    stabs.append(stim.PauliString("Y" * n))
    enc = stim.Tableau.from_stabilizers(stabs).to_circuit("graph_state")
    for inst in enc:
        name = inst.name
        tg = [t.value for t in inst.targets_copy()]
        if name in ("CZ", "CX"):
            pairs = list(zip(tg[0::2], tg[1::2]))
            for lay in _schedule_pairs(pairs):
                B.layer([(name, [q for pr in lay for q in pr])])
        elif name == "TICK":
            continue
        else:
            B.layer([(name, tg)])
    n_post = 0

    # Y^n is +i^n... X^n Z^n; whether +Y_L or -Y_L, Stim measures detectors
    # relative to the noiseless reference, so signs do not matter.

    def stabilizer_round():
        nonlocal n_post
        # X plaquettes, then Z plaquettes. With ``flags`` each ancilla gets a
        # flag qubit coupled after its first and before its last data CX, so a
        # single ancilla fault that spreads to 2+ data qubits (a hook) also
        # flips the flag and the shot is discarded.
        for kind in "XZ":
            anc = xa if kind == "X" else za
            fl = xf if kind == "X" else zf
            if kind == "X":
                B.layer([("RX", anc)] + ([("R", fl)] if flags else []))
            else:
                B.layer([("R", anc)] + ([("RX", fl)] if flags else []))
            seqs = []
            for j, s in enumerate(plaqs):
                a = anc[j]
                dq = [(a, q) if kind == "X" else (q, a) for q in s]
                fp = (a, fl[j]) if kind == "X" else (fl[j], a)
                seqs.append([dq[0], fp] + dq[1:-1] + [fp, dq[-1]] if flags else dq)
            pairs = [sq[k] for k in range(max(map(len, seqs))) for sq in seqs if k < len(sq)]
            for lay in _schedule_pairs(pairs):
                B.layer([("CX", [q for pr in lay for q in pr])])
            if kind == "X":
                B.layer([("MX", anc)] + ([("M", fl)] if flags else []))
            else:
                B.layer([("M", anc)] + ([("MX", fl)] if flags else []))
            k_meas = 2 * m if flags else m
            for k in range(k_meas):
                c.append("DETECTOR", [stim.target_rec(-1 - k)], [0, 0, 0])
            n_post += k_meas

    def logical_check():
        nonlocal n_post
        B.layer([("RX", [la])])
        B.layer([("S_DAG", data)])
        for q in data:
            B.layer([("CX", [la, q])])
        B.layer([("S", data)])
        B.layer([("MX", [la])])
        c.append("DETECTOR", [stim.target_rec(-1)], [0, 0, 1])
        n_post += 1

    for _ in range(checks):
        stabilizer_round()
        logical_check()
    for _ in range(final_rounds):
        stabilizer_round()

    # 3. noiseless readout: plaquettes (X then Z) and logical Y
    for P in "XZ":
        for s in plaqs:
            c.append("MPP", stim.target_combined_paulis(
                [stim.target_x(q) if P == "X" else stim.target_z(q) for q in s]))
            c.append("DETECTOR", [stim.target_rec(-1)], [0, 0, 2])
    c.append("MPP", stim.target_combined_paulis([stim.target_y(q) for q in data]))
    c.append("OBSERVABLE_INCLUDE", [stim.target_rec(-1)], 0)
    return CultivationCircuit(c, d, n, nq, n_post, 2 * m, plaqs)


# ---------------------------------------------------------------------------
# sampling
# ---------------------------------------------------------------------------

def _decode_flips(cc: CultivationCircuit, final: np.ndarray) -> np.ndarray:
    """Parity flip of logical Y from the lookup correction of the final syndrome.

    X syndromes (from X plaquettes) locate Z errors, Z syndromes locate X
    errors; each correction qubit flips Y_L once.
    """
    t = (cc.d - 1) // 2
    table = lookup_table(cc.n_data, cc.plaqs, t)
    m = len(cc.plaqs)
    out = np.zeros(len(final), dtype=np.uint8)
    for half in (final[:, :m], final[:, m:]):
        keys, inv = np.unique(half, axis=0, return_inverse=True)
        par = np.array([table.get(k.astype(np.uint8).tobytes(), 0) for k in keys],
                       dtype=np.uint8)
        out ^= par[inv.ravel()]
    return out


def sample_cultivation(cc: CultivationCircuit, shots: int, seed: Optional[int] = None,
                       batch: int = 1_000_000, final: str = "postselect") -> Dict:
    """Monte Carlo: keep rate and logical error per kept shot.

    ``final="postselect"`` (default) also discards shots whose final noiseless
    syndrome is nontrivial: the state is handed on only if it is a clean
    codeword, which is what the escape stage's first rounds check.
    ``final="decode"`` instead corrects the final syndrome with a lookup
    table. At d = 3 that has fault distance 1: a hook error in the last
    stabilizer round leaves a weight-2 error the code can't correct.
    """
    if final not in ("postselect", "decode"):
        raise ValueError(final)
    sampler = cc.circuit.compile_detector_sampler(seed=seed)
    kept = errors = 0
    done = 0
    while done < shots:
        b = min(batch, shots - done)
        det, obs = sampler.sample(b, separate_observables=True)
        ok = ~det[:, :cc.n_post].any(axis=1)
        if final == "postselect":
            ok &= ~det[:, cc.n_post:].any(axis=1)
        if ok.any():
            flips = _decode_flips(cc, det[ok, cc.n_post:].astype(np.uint8))
            errors += int(np.count_nonzero(obs[ok, 0].astype(np.uint8) ^ flips))
            kept += int(ok.sum())
        done += b
    keep = kept / shots
    ler = errors / kept if kept else float("nan")
    # 1-sigma binomial error (rule-of-three upper bound when 0 errors)
    ler_err = (math.sqrt(errors) / kept) if errors else (3.0 / kept if kept else float("nan"))
    return {"d": cc.d, "shots": shots, "kept": kept, "errors": errors,
            "keep_rate": keep, "ler": ler, "ler_err": ler_err,
            "attempts_per_success": 1 / keep if keep else float("inf"), "final": final}


# ---------------------------------------------------------------------------
# exact low-order analysis from the detector error model
# ---------------------------------------------------------------------------

def fault_distance(cc: CultivationCircuit, max_faults: int = 2,
                   final: str = "postselect") -> int:
    """Smallest number of DEM error mechanisms that pass post-selection and
    leave a wrong logical (same scoring as ``sample_cultivation``). Returns
    max_faults+1 if none is found up to ``max_faults`` (searched exhaustively)."""
    dem = cc.circuit.detector_error_model(decompose_errors=False)
    nd = dem.num_detectors
    rows_post, rows_final, obs = [], [], []
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        dets = np.zeros(nd, dtype=np.uint8)
        o = 0
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                dets[t.val] ^= 1
            elif t.is_logical_observable_id():
                o ^= 1
        cut = nd if final == "postselect" else cc.n_post
        rows_post.append(dets[:cut]); rows_final.append(dets[cut:]); obs.append(o)
    P = np.array(rows_post); F = np.array(rows_final); O = np.array(obs, dtype=np.uint8)

    def bad(idx):
        if np.any(P[list(idx)].sum(axis=0) % 2):
            return False
        o = int(O[list(idx)].sum() % 2)
        if final == "postselect":
            return bool(o)
        f = (F[list(idx)].sum(axis=0) % 2).astype(np.uint8)[None, :]
        return bool(o ^ _decode_flips(cc, f)[0])

    # weight 1
    for i in range(len(O)):
        if bad((i,)):
            return 1
    if max_faults < 2:
        return 2
    # weight 2: pairs with identical post-selection syndromes, grouped by hash
    from collections import defaultdict
    groups = defaultdict(list)
    for i, row in enumerate(P):
        groups[row.tobytes()].append(i)
    for idxs in groups.values():
        for a, b in combinations(idxs, 2):
            if bad((a, b)):
                return 2
    return 3


def sweep(ds: Sequence[int], ps: Sequence[float], shots: Dict[Tuple[int, float], int],
          seed: int = 11, final: str = "postselect") -> List[Dict]:
    rows = []
    for d in ds:
        for p in ps:
            cc = cultivation_circuit(d, p)
            r = sample_cultivation(cc, shots[(d, p)], seed=seed + d, final=final)
            r["p"] = p
            rows.append(r)
    return rows
