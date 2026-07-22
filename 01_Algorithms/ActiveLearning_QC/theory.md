# Active Learning for Quantum-Classical Materials Discovery (AL-QC / AL-DQAOA)

> Lecture 2 reference: Slides 21–22, 27–28. Kim et al., *ACS Energy Letters* (2022); Kim et al., *ACS Applied Materials & Interfaces* (2024).

---

## 1. Motivation

In materials discovery, the bottleneck is the *expensive simulator* (DFT, FDTD, RCWA): each `Sim(x)` call takes minutes to hours. Random sampling wastes simulator calls; uniform sampling needs `~ 2^n` calls to cover the design space. Active Learning chooses each next data point to maximize information about the global optimum — typically using a surrogate-derived acquisition function. Coupling the acquisition to a *quantum optimizer* turns AL into a recipe that scales to design spaces of size 10¹⁵.

---

## 2. Historical Background

| Year | Event |
|------|-------|
| 1994 | Cohn et al., *Improving generalization with active learning*, MLJ. |
| 1998 | Mockus, *Bayesian Optimization* monograph. |
| 2012 | Snoek, Larochelle, Adams, *Practical Bayesian optimization of ML algorithms* — modern BO baseline. |
| 2020 | Kitai et al. PRR — FM + QA + AL for materials (proof of concept). |
| 2022 | Kim et al. ACS Energy Letters — AL-QC pipeline polished for solar absorbers. |
| 2024 | Kim et al. ACS AMI — AL-DQAOA generalized with HPC-QC distribution. |

---

## 3. Mathematical Formulation

### 3.1 Generic AL Loop

Given: initial dataset `D_0 ⊂ X × ℝ`, surrogate family `\mathcal F`, acquisition `a(x; D)`.

For `t = 1, ..., T`:
1. Train surrogate `\hat f_t = argmin_{f ∈ \mathcal F} \sum_{(x,y) ∈ D_{t-1}} (f(x) - y)^2`.
2. Acquire candidate `x_t = argmin_x a(x; \hat f_t, D_{t-1})`.
3. Evaluate `y_t = \mathrm{Sim}(x_t)`.
4. Update `D_t = D_{t-1} ∪ \{(x_t, y_t)\}`.

### 3.2 AL-QC Instantiation

| Element | AL-QC choice |
|---------|--------------|
| Surrogate family `\mathcal F` | Factorization Machine (rank `k`) |
| Acquisition `a` | `a(x; \hat f_t) = \hat f_t(x)` — i.e., *exploit*, pick predicted minimum |
| Acquisition optimizer | Quantum optimizer (QA / QAOA / DQAOA) |
| `Sim` | Maxwell / DFT / FDTD physical simulator |

### 3.3 Why Quantum Optimization Helps the Acquisition Step

Classical acquisition minimization is itself NP-hard on a learned QUBO. Using a QPU here exploits quantum tunneling / amplitude amplification to escape local minima that trap classical solvers.

### 3.4 Convergence (Empirical)

In Kim's published work, AL-QC converges in **5 iterations** starting from a seed of ~25 simulator calls. This is dramatically more sample-efficient than:
- random sampling: needs `≥ 10^3` samples to find competitive structure
- pure simulated annealing: limited by SA's reliance on local moves
- BO with Gaussian Process: comparable but slower per iteration on high-dim binary spaces (no good covariance kernel for `{0,1}^n` at large `n`).

---

## 4. Algorithm Workflow

```
Input: design space {0,1}^n
       simulator Sim
       FM hyperparameters (k, λ)
       quantum solver Q ∈ {QA, QAOA, DQAOA, DQAOA-GPT}
       num rounds T (e.g., 5)
       seed size m_0 (e.g., 25)

1. Sample x^(1), ..., x^(m_0) i.i.d. uniform in {0,1}^n
2. Compute y^(j) = Sim(x^(j)) for j = 1..m_0
3. D ← {(x^(j), y^(j))}
4. For t = 1..T:
     a. Train FM on D                  # least-squares fit
     b. Extract Q matrix from FM
     c. x_t ← Q.minimize(Q matrix)      # quantum optimizer call
     d. y_t ← Sim(x_t)
     e. D ← D ∪ {(x_t, y_t)}
5. Return arg min over D of y values
```

---

## 5. Complexity Analysis

Let `S` = cost of one simulator call, `F` = cost of FM training, `Q_t` = cost of one quantum solve.

| Component | Per-iteration cost | Total (`T` iterations) |
|-----------|---------------------|------------------------|
| Simulator | `S` | `T · S` |
| FM training | `F = O(m · n · k)` | `T · F` |
| Quantum solve | `Q_t` | `T · Q_t` |

For Kim's typical setup: `S ≈ 10 min`, `F ≈ 1 s`, `Q_t ≈ 1 min` (DQAOA) or `Q_t ≈ 0.1 s` (DQAOA-GPT). Simulator dominates total cost — exactly what AL was designed to minimize.

---

## 6. Advantages

1. **Sample-efficient**: 5 simulator calls beat 1000s of random.
2. **Modular**: swap surrogate (FM ↔ NN) or solver (QA ↔ QAOA ↔ DQAOA-GPT) independently.
3. **No gradient information required** from `Sim`.
4. **Scales to 10¹⁵ design spaces** via DQAOA partitioning.
5. **Closes the loop with physical hardware** — directly usable for autonomous materials labs.

---

## 7. Limitations

1. **Greedy acquisition**: only exploits the surrogate's optimum; no explicit exploration term.
2. **Surrogate-model bias** — quality of the recommendation is bounded by FM rank `k`.
3. **No uncertainty quantification** unless Bayesian FM is used.
4. **Single-objective** only by default — multi-objective extension non-trivial.
5. **No formal convergence proof**.

---

## 8. Current Research (2024–2026)

- **Bayesian FM** for posterior over `Q` → uncertainty-aware acquisition.
- **Multi-objective AL-QC** — Pareto-front exploration.
- **AL-DVQOA** — replace FM with quantum-inspired NN.
- **AL-DQAOA-GPT** — sub-second AL rounds for real-time experimental feedback.
- **Self-driving labs** — closing the loop with robotic synthesis.

---

## 9. Research Papers

1. Cohn et al., *Improving generalization with active learning*, MLJ (1994).
2. Mockus, *Bayesian Approach to Global Optimization*, Kluwer (1989).
3. Kitai, Tanaka, Aoki, Tamura, Tsuda, Endo, PRR (2020).
4. Kim et al., ACS Energy Letters (2022).
5. Kim et al., ACS Applied Materials & Interfaces (2024).
6. Snoek et al., NeurIPS (2012).

---

## 10. Open Problems

- **Acquisition design**: best balance of exploitation and exploration when the surrogate is a QUBO?
- **Theoretical sample complexity** of AL-QC under realistic noise.
- **Cold-start problem** for completely new materials systems.
- **Cross-task transfer**: can an AL-QC trained on solar absorbers warm-start one for thermal emitters?

---

## References (compact)

- Cohn 1994 · Mockus 1989 · Kitai 2020 PRR · Kim 2022 ACS Energy Lett. · Kim 2024 ACS AMI · Snoek 2012 NeurIPS · Lecture 2 slides 21–22, 27–28.
