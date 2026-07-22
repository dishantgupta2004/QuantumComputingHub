# DQAOA-GPT — Transformer-Generated QAOA Circuits

> Lecture 2 reference: Slides 35–36. Kim et al. (ORNL, NVIDIA, IonQ collaboration, 2025–2026).

---

## 1. Motivation

In every variational quantum algorithm (QAOA, VQE, DVQOA), the *parameter-optimization loop* dominates wall-clock time. Each optimization run requires hundreds of expensive QPU calls. For workflows like AL-DQAOA that invoke QAOA *thousands* of times per outer iteration, the variational loop becomes a hard bottleneck.

DQAOA-GPT proposes a radical fix: **train a transformer to *generate* near-optimal QAOA circuits in one shot**. Given a new (sub-)QUBO, the transformer outputs an executable circuit in ~0.1 s, with no variational training at inference. The variational optimization happens *once*, offline, when generating the training set.

---

## 2. Historical Background

| Year | Event |
|------|-------|
| 2017 | Vaswani et al., *Attention is All You Need* — transformer architecture. |
| 2018–2023 | GPT-1 → GPT-4 demonstrate generative power. |
| 2022 | Zhu et al., *ADAPT-QAOA* — adaptive variational ansatz growth (PRX Quantum). |
| 2020 | Rozemberczki & Sarkar, *FEATHER* — graph characteristic-function embedding. |
| 2024 | First quantum-circuit-generating transformers appear (QGen, CircuitGPT). |
| 2025–2026 | DQAOA-GPT released by ORNL with NVIDIA + IonQ collaboration (lecture 2, slide 35). |

---

## 3. Mathematical Formulation

### 3.1 Inputs and Outputs

- **Input** `G`: a graph encoding a sub-QUBO. Vertices = qubits; edge weights = QUBO coefficients.
- **Output** `C`: a sequence of quantum gate tokens that, when executed, produces a near-optimal state for `G`'s cost Hamiltonian.

### 3.2 Graph Embedding via FEATHER

FEATHER maps a labeled graph `G = (V, E, X)` (X = node features) to a fixed-dim vector by evaluating the *characteristic function* of node-feature distributions along edges:

$$
\phi(G)_{(d, \theta)} = \frac{1}{|V|}\sum_{v\in V} \cos(\theta\cdot \mathrm{NW}_d(v) ) + i\sin(\theta\cdot \mathrm{NW}_d(v)),
$$

where `NW_d(v)` is the `d`-step neighborhood walk feature at vertex `v`. Concatenating multiple `(d, θ)` gives a vector `e_G ∈ ℝ^E`.

### 3.3 Tokenization of Circuits

Each gate is represented as a token from a finite vocabulary:
- `H_q` (Hadamard on qubit `q`)
- `RZ(θ)_q`
- `RX(β)_q`
- `CX_{q1, q2}`
- `MEASURE_q`

Continuous angles `θ ∈ [0, 2π)` are discretized to `K` bins (e.g., `K = 64`), giving `K × N` distinct rotation tokens.

### 3.4 Generative Model

The transformer learns
$$
P(C | G) = \prod_{t=1}^{T} P(c_t | c_{1:t-1}, e_G),
$$
where `c_t` is the `t`-th gate token. Autoregressive sampling at inference.

### 3.5 Training Data

Training set `\mathcal D = \{(G^{(i)}, C^{(i)}_{\text{optimal}})\}_{i=1}^N`, where:
- `G^{(i)}` is a (small) QUBO graph sampled from a chosen distribution (e.g., decomposed sub-QUBOs from large materials problems, or random graphs).
- `C^{(i)}_{\text{optimal}}` is obtained by running **ADAPT-QAOA** to convergence on `G^{(i)}` — yielding a near-optimal, *adaptively grown*, shallow circuit.

Loss: standard token-level cross-entropy.

---

## 4. Algorithm Workflow

### 4.1 Offline Training
```
Inputs: distribution over QUBO graphs, ADAPT-QAOA solver
1. Sample N graphs G_i
2. For each G_i, run ADAPT-QAOA → near-optimal circuit C_i
3. Embed G_i via FEATHER → e_i
4. Tokenize C_i → token sequence
5. Train transformer on (e_i, token_seq_i) pairs
6. Save model weights
```

### 4.2 Online Inference
```
Inputs: new sub-QUBO G, trained transformer θ
1. Embed G via FEATHER → e
2. Autoregressively sample C ~ P(C | e, θ)  (decoding: nucleus sampling or beam search)
3. Compile C to target hardware
4. Execute, sample bit-strings, evaluate H_C
5. Return best x
```

### 4.3 Integration with DQAOA
Replace the inner QAOA call inside DQAOA with DQAOA-GPT. Now each sub-QUBO requires *one* call to the GPT instead of a full VQE-style optimization.

---

## 5. Complexity Analysis

| Operation | Cost |
|-----------|------|
| FEATHER embedding | `O(|E|·d·|θ_evals|)` |
| Transformer forward (one token) | `O(L·H·D)` (L layers, H heads, D model dim) |
| Full circuit generation | `O(T · L · H · D)` (T = circuit length) |
| **Wall-clock** | < 0.1 s per circuit (slide 35) |
| QAOA training (reference) | minutes to hours per circuit |

Throughput improvement: ~10²–10³× per circuit.

---

## 6. Advantages

1. **O(0.1 s) inference** — opens previously infeasible workflows (real-time materials design).
2. **Not variational at inference** — reproducible, no parameter-optimization noise.
3. **Shallow circuits** — inherited from ADAPT-QAOA teacher (fewer gates, less decoherence).
4. **Drop-in for DQAOA** — same upstream / downstream interface.
5. **Extends to any QAOA family** (constraint-handling, MOO).

---

## 7. Limitations

1. **Offline training is expensive** — requires ADAPT-QAOA on many examples (the very procedure being amortized).
2. **Distribution shift** — performance degrades if test graphs differ significantly from training distribution.
3. **Size transfer is partial** — a GPT trained on 10-qubit sub-QUBOs may underperform on 20-qubit ones.
4. **Token vocabulary limits gate set** — adding new gates requires retraining.
5. **No theoretical guarantees** on output quality.

---

## 8. Current Research (2024–2026)

- **Distillation across sizes** — train a multi-size GPT with size embeddings.
- **Active selection of training graphs** — bandit algorithms that pick the most informative training problems.
- **Hybrid GPT + ADAPT** — use GPT output as initialization, refine with a few ADAPT steps.
- **Symmetry-aware tokenization** — exploit problem symmetries to reduce vocabulary.
- **Continuous-angle decoders** instead of discretized angle tokens.

---

## 9. Research Papers

1. Vaswani et al., *Attention is All You Need*, NeurIPS (2017).
2. Zhu et al., *Adaptive QAOA*, PRX Quantum (2022).
3. Rozemberczki & Sarkar, *FEATHER: Characteristic Functions on Graphs*, CIKM (2020).
4. Kim et al., DQAOA-GPT preprint (ORNL, 2026).
5. Liu et al., *CircuitGPT*, Nat. Quantum Inf. (2024).

---

## 10. Open Problems

- **Theoretical analysis of generalization** — when can a circuit-GPT extrapolate?
- **Sample complexity** — how many training graphs suffice for ε-quality?
- **Composition with FTQC**: when error correction is available, what does DQAOA-GPT look like?
- **GPT for VQE / chemistry** — does the same recipe work for ground-state preparation in molecular Hamiltonians?
- **Adversarial robustness**: how to certify that GPT-generated circuits are not exploiting brittle artifacts of the training set?

---

## References (compact)

- Vaswani 2017 · Zhu 2022 PRX Quantum · Rozemberczki 2020 · ORNL DQAOA-GPT 2026 · Liu 2024 · Lecture 2 slides 35–36.
