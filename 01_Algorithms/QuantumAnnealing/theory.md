# Quantum Annealing

> Lecture 2 reference: Slide 23. Kadowaki & Nishimori (1998); D-Wave Advantage hardware.

---

## 1. Motivation

Gate-based QPUs (IBM Heron, IonQ) handle ≲ 30 qubits at high fidelity in 2026. Materials inverse design routinely needs `n ≥ 100`. Quantum annealers (D-Wave) currently host > 5,000 physical qubits — the largest available QPUs — and are *natively* designed to minimize Ising / QUBO objectives. They are the workhorse for many of Kim's published AL-QC results.

---

## 2. Historical Background

| Year | Event |
|------|-------|
| 1989 | Apolloni et al. classical simulated annealing inspired by quantum tunneling. |
| 1998 | Kadowaki & Nishimori formulate **quantum annealing** (J. Phys. Soc. Jpn). |
| 2000 | Farhi et al., *Adiabatic Quantum Computation* (Science) — establishes equivalence to gate model in idealized limit. |
| 2011 | D-Wave One: first commercial 128-qubit annealer. |
| 2017 | D-Wave 2000Q: 2,048 qubits. |
| 2020 | D-Wave Advantage: 5,640 qubits, Pegasus topology. |
| 2022+ | Hybrid Quantum Annealing (HQA) — classical decomposition + QA inner loop. |
| 2024 | Kim et al. ACS AMI uses HQA + AL for materials. |

---

## 3. Mathematical Formulation

### 3.1 Adiabatic Theorem (Born–Fock 1928)

Suppose `H(s)` depends smoothly on `s ∈ [0, 1]` and has a non-degenerate ground state for all `s`. If the system is initialized in the ground state at `s = 0` and the evolution is slow:
$$
T \gg \frac{\max_s \|\dot H(s)\|}{\min_s \Delta(s)^2},
$$
then the system remains in the instantaneous ground state at `s = 1`. Here `Δ(s)` is the spectral gap.

### 3.2 Annealing Hamiltonian

$$
H(s) = A(s)\, H_\text{driver} + B(s)\, H_\text{target}, \quad s = t/T,
$$
- **Driver**: `H_\text{driver} = -\sum_i X_i` — transverse field, ground state is `|+\rangle^n`.
- **Target**: `H_\text{target} = \sum_i h_i Z_i + \sum_{i<j} J_{ij} Z_i Z_j` — Ising form of the QUBO.
- **Schedule**: `A(0) \gg B(0)`, `A(1) = 0`, `B(1) \gg A(1)`.

### 3.3 QUBO → Ising Mapping (from Lecture 1)

For `Q ∈ ℝ^{n×n}` and `b ∈ ℝ^n`, with `x_i = (1 - Z_i)/2`,
$$
J_{ij} = Q_{ij}/4, \quad h_i = b_i/2 - \tfrac{1}{4}\sum_j Q_{ij}.
$$

### 3.4 Minor Embedding

D-Wave hardware has a Pegasus graph: each qubit connects to ~15 others. For dense logical QUBOs, multiple physical qubits are chained ferromagnetically to act as one logical qubit. Chain length grows roughly linearly with logical density.

---

## 4. Algorithm Workflow

```
Input: (J_ij, h_i) Ising parameters, anneal time T

1. Compute minor embedding logical → physical
2. Program the chip with J's and h's
3. Set initial state to |+>^n (zero-time control)
4. Apply schedule A(s), B(s) over duration T
5. Measure all qubits in Z-basis
6. Map physical → logical bitstring
7. Return x ∈ {0,1}^n
```

Repeated `R` times (typically R = 1000 reads) for statistical sampling.

---

## 5. Complexity Analysis

| Quantity | Behavior |
|----------|----------|
| Anneal time | `T ≳ Δ_min⁻²` |
| `Δ_min` for spin glass | conjectured exponentially small in `n`; empirically polynomial for many materials surrogates |
| Embedding overhead | Chain length grows linearly with logical density |
| Total qubits used | `n_phys ≈ n · (avg chain length)` |
| Wall-clock per sample | ~20 μs (fixed; D-Wave's anneal time) |

---

## 6. Advantages

1. **Largest available QPU** (5,640 qubits).
2. **Native QUBO/Ising solver** — no transpilation, no parameter optimization.
3. **Fast sampling** — ~20 μs per anneal.
4. **Good for dense problems** at sizes infeasible for gate-based.
5. **Robust to specific noise types** (paramagnetic vs ferromagnetic) at low temperature.

---

## 7. Limitations

1. **No theoretical advantage proven** in the general case.
2. **No error correction** in current annealers.
3. **Embedding overhead** drastically reduces effective qubit count (sometimes 5,640 → 150 logical).
4. **Limited Hamiltonian set** — only quadratic in `Z` operators (no general gate-set; HUBOs must be reduced).
5. **Schedule is fixed at hardware level** — limited user control over `A(s), B(s)`.

---

## 8. Current Research (2024–2026)

- **Reverse annealing** — start from candidate state, anneal *outward* and back.
- **Hybrid Quantum Annealing (HQA)** — D-Wave's product combining classical decomposition + QA.
- **Pegasus topology successors** — Zephyr graph for higher connectivity.
- **Variational quantum annealing (VQA)** — combine annealing schedule with parameterized control.

---

## 9. Research Papers

1. Kadowaki & Nishimori, *Quantum annealing in the transverse Ising model*, J. Phys. Soc. Jpn (1998).
2. Farhi et al., *Quantum computation by adiabatic evolution*, Science (2000).
3. Albash & Lidar, *Adiabatic Quantum Computation*, Rev. Mod. Phys. (2018).
4. King et al., *Beyond-classical computation in quantum simulation*, Nature (2023).
5. Kim et al. ACS AMI (2024) — HQA + AL for materials.

---

## 10. Open Problems

- **Provable polynomial gap** for materials-relevant Hamiltonians.
- **Quantum vs. classical annealing**: where does the boundary lie empirically?
- **Optimal control of A(s), B(s) schedules**.
- **HUBO support without exponential reduction**.
- **Hybrid annealing + gate-based** workflows (DQOF-style).

---

## References (compact)

- Kadowaki & Nishimori 1998 · Farhi 2000 · Albash & Lidar 2018 · King 2023 · Kim 2024 · Lecture 2 slide 23.
