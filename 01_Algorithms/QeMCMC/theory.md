# QeMCMC — Quantum-Enhanced Markov Chain Monte Carlo
## Complete Theory Reference

**Primary Papers:**
- Layden, D. et al. "Quantum-enhanced Markov chain Monte Carlo." *Nature* 619, 282-287 (2023).
- Marshall, S. et al. "QeMCMC for combinatorial optimization." arXiv:2602.06171 (2026).

---

## 1. Motivation

### Classical MCMC and Its Bottlenecks

Markov Chain Monte Carlo (MCMC) is one of the most powerful tools in computational science — used for sampling from complex probability distributions in statistics, physics, machine learning, and optimization.

**The sampling problem:** Given a target distribution $\pi(x)$ over an exponentially large space $x \in \{0,1\}^n$ (with $2^n$ states), generate samples efficiently.

**Boltzmann distribution** (most important for optimization):

$$\pi(x) = \frac{e^{-E(x)/T}}{Z}, \quad Z = \sum_x e^{-E(x)/T}$$

where $E(x)$ is the energy (objective function), $T$ is temperature, and $Z$ is the normalizing partition function (computationally intractable to evaluate exactly).

**MCMC solves this:** Construct a Markov chain that converges to $\pi(x)$ without knowing $Z$.

**Classical MCMC bottleneck:** In energy landscapes with many local minima separated by high barriers, the chain can get "trapped" — the mixing time (time to converge to $\pi$) can be exponential in the barrier height.

**Why quantum might help:** Quantum tunneling can traverse energy barriers that trap classical random walks. A quantum computer generating proposals can jump between distant states with large overlaps in Hilbert space — potentially drastically reducing the mixing time.

---

## 2. Problem Statement

### MCMC as Combinatorial Optimization

For optimization at finite temperature $T$:

$$\min_x E(x) \approx \arg\max_x \pi(x) \text{ for } T \to 0$$

At temperature $T = 0$, the Boltzmann distribution concentrates all weight on the ground state (minimum energy). Sampling from $\pi(x)$ at low $T$ gives access to high-quality solutions.

**Constrained optimization:** MCMC is particularly powerful when constraints make it hard to directly encode the problem as QUBO (penalty methods can push optimal solutions into infeasible regions). By restricting the Markov chain to the feasible region, constraints are exactly satisfied.

---

## 3. Mathematical Formulation

### 3.1 Classical MCMC — Metropolis-Hastings

**Algorithm:**

1. Start at state $x_0$
2. At step $t$: propose $x' \sim q(x'|x_t)$ from proposal distribution $q$
3. Accept with probability:
   $$A(x' | x_t) = \min\left(1, \frac{\pi(x') q(x_t|x')}{\pi(x_t) q(x'|x_t)}\right) = \min\left(1, e^{-(E(x')-E(x_t))/T}\right)$$
   (for symmetric proposals $q(x'|x) = q(x|x')$)
4. If accepted: $x_{t+1} = x'$. If rejected: $x_{t+1} = x_t$

**Key property:** The chain satisfies **detailed balance**: $\pi(x_t)P(x_{t+1}|x_t) = \pi(x_{t+1})P(x_t|x_{t+1})$, which guarantees convergence to $\pi$.

**Proposal quality determines mixing time.** A proposal $q$ that makes large jumps between distant good solutions has better mixing than a local flip.

### 3.2 QeMCMC — Quantum Proposal Distribution

**Replace the classical proposal** $x' \sim q(x'|x)$ with a quantum circuit:

1. Encode current state: $|x\rangle$ (computational basis state)
2. Apply quantum circuit $U(x)$: $|\phi\rangle = U(x)|x\rangle$
3. Measure to get proposed state: $x' \sim |\langle x' | \phi \rangle|^2$

**Proposal probability:**

$$q(x'|x) = |\langle x' | U(x) | x \rangle|^2$$

**Modified acceptance criterion** (must account for asymmetric proposals):

$$A(x'|x) = \min\left(1, \frac{e^{-(E(x')-E(x))/T} \cdot q(x|x')}{q(x'|x)}\right) = \min\left(1, e^{-(E(x')-E(x))/T} \cdot \frac{|\langle x|U(x')|x'\rangle|^2}{|\langle x'|U(x)|x\rangle|^2}\right)$$

**Detailed balance is preserved**, so the chain still converges to $\pi(x)$.

### 3.3 Quantum Circuit Design for Proposals

**Key insight:** The quantum circuit $U(x)$ can make large non-local jumps in the solution space by creating superpositions over many distant states.

**SWAP layer ansatz** (used in Marshall 2026):

```
|x⟩ = |x₁x₂...xₙ⟩
     ↓ Apply SWAP-like circuit (parameterized)
    ↓ Measure → get proposed x'
```

The SWAP-layer ansatz with $L$ layers creates proposals that are highly correlated with the current state but can still make large Hamming-distance jumps, enabling efficient exploration.

**Why this is quantum:** Classical random proposals (e.g., bit flip) can only change the state by 1 bit at a time. Quantum proposals can generate superpositions over states at Hamming distance $O(n)$ away, then collapse to any of them on measurement — enabling large moves.

### 3.4 Speedup Analysis (Layden et al., Nature 2023)

**Classical MCMC mixing time** (for Boltzmann sampling): polynomial in $n$ for many models, but can be exponential for highly frustrated systems.

**QeMCMC mixing time:** The paper demonstrates that for a specific model (n-qubit quantum walks), the quantum proposals achieve:

$$\tau_\text{QeMCMC} = O\left(\tau_\text{classical}^{1/4}\right)$$

— a **quartic speedup** over classical MCMC. This is stronger than the quadratic Grover speedup and arises from the non-local quantum proposals.

**Physical intuition:** Classical MCMC explores the state space by diffusion (random walk) — the mixing time scales as $O(n^2)$ for diffusion. Quantum proposals can "teleport" across the space in one step — more like a quantum walk with ballistic (linear) rather than diffusive (quadratic) spreading.

### 3.5 Marshall et al. (2026) — QeMCMC + Warm-Starting QAOA + Parallel Tempering

**Extension for constrained combinatorial optimization:**

The algorithm combines three components:

```
Outer Loop: Parallel Tempering
  ├─ Chain 1 (T₁ low):  [QeMCMC with warm-start QAOA proposals]
  ├─ Chain 2 (T₂ medium): [QeMCMC with warm-start QAOA proposals]
  └─ Chain 3 (T₃ high): [QeMCMC with warm-start QAOA proposals]
       ↕ (Replica exchange swaps between chains)
```

**Warm-starting QAOA as quantum proposal:**

Instead of a generic quantum circuit, the proposal circuit is QAOA initialized near the current state $|x_t\rangle$:

$$U_\text{proposal}(x_t) = U_\text{QAOA}(\beta^*, \gamma^*)$$

where $\beta^*, \gamma^*$ are warm-started from a classical pre-optimization near $x_t$. This biases proposals toward lower-energy neighbors while maintaining the quantum non-locality advantage.

**Parallel tempering:** Multiple chains at different temperatures exchange states periodically, allowing the low-T chain to sample from the global minimum while the high-T chains explore widely.

---

## 4. Algorithm Workflow

```
┌─────────────────────────────────────────────────────────────────┐
│                QeMCMC Workflow (Marshall 2026)                  │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  INITIALIZATION                                                  │
│  ├─ Set temperatures T₁ < T₂ < ... < Tᵣ                       │
│  ├─ Initialize R chains: x⁽¹⁾₀, x⁽²⁾₀, ..., x⁽ᴿ⁾₀            │
│  └─ Set number of iterations N                                  │
│                          │                                       │
│                          ▼                                       │
│  FOR t = 1 to N:                                                │
│  │                                                               │
│  │  FOR each chain r = 1 to R: (independently)                 │
│  │  │                                                            │
│  │  │  [QUANTUM STEP - on QPU]                                 │
│  │  │  1. Prepare |x⁽ʳ⁾_t⟩ on quantum computer                │
│  │  │  2. Apply QAOA circuit warm-started near x⁽ʳ⁾_t         │
│  │  │  3. Measure → proposal x'                                 │
│  │  │                                                            │
│  │  │  [CLASSICAL STEP - on CPU]                               │
│  │  │  4. Compute acceptance: A = min(1, exp(-(E(x')-E(x))/Tᵣ)│
│  │  │  5. Accept x' with prob A; else stay at x⁽ʳ⁾_t          │
│  │  │                                                            │
│  │  Replica exchange: periodically swap adjacent chains         │
│  │  with Metropolis acceptance                                  │
│  │                                                               │
│  └─ Record best feasible solution found across all chains       │
│                          │                                       │
│                          ▼                                       │
│  OUTPUT: Best feasible solution x* with lowest E(x*)           │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

---

## 5. Complexity

| Quantity | Classical MCMC | QeMCMC |
|---------|---------------|--------|
| Mixing time (Boltzmann) | $\tau$ | $O(\tau^{1/4})$ [Layden 2023] |
| Per-step cost | $O(1)$ | $O(\text{QAOA circuit})$ |
| Proposal quality | Local (1-bit flip) | Non-local (large Hamming distance) |
| Scaling with $n$ | Problem-dependent | Problem-dependent (better for barriers) |

---

## 6. Advantages

1. **Quartic speedup**: For Boltzmann sampling — stronger than Grover's quadratic speedup
2. **Handles constraints**: By restricting chain to feasible region; no penalty tuning needed
3. **Convergence guaranteed**: Inherits Metropolis-Hastings convergence guarantees; chain always converges to correct distribution
4. **Flexible proposals**: Any quantum circuit can serve as proposal; QAOA warm-starting is one choice
5. **Parallel tempering integration**: Escapes local minima via temperature-based chain exchange
6. **Near-term compatible**: Tested on IBM Heron with up to 117 qubits

---

## 7. Limitations

1. **State preparation overhead**: Encoding the current state $|x_t\rangle$ and measuring requires full qubit reset between iterations — not all hardware supports this efficiently
2. **Asymmetric proposal overhead**: Must compute both $q(x'|x)$ and $q(x|x')$ for the acceptance ratio — requires two quantum circuit evaluations per step
3. **Limited by QPU throughput**: QeMCMC is inherently sequential (each step requires QPU); parallelism is limited to parallel tempering chains
4. **Parameter optimization**: QAOA warm-starting still requires optimizing QAOA parameters — adds overhead
5. **Quartic speedup conditions**: The $O(\tau^{1/4})$ speedup was proven for specific models; may not transfer to all optimization problems

---

## 8. Current Research

- **Application to QOBLIB instances**: Marshall 2026 uses MIS instances from QOBLIB
- **Connections to quantum detailed balance**: Understanding when quantum proposals satisfy detailed balance for arbitrary circuit families
- **Quantum Gibbs sampling**: Closely related algorithm that prepares Gibbs/Boltzmann states directly as quantum states (rather than sampling)
- **Comparison with quantum annealing**: QeMCMC as an alternative to D-Wave annealing for optimization — different access model (gate-based vs. annealing)

---

## 9. References

1. **Layden, D. et al.** "Quantum-enhanced Markov chain Monte Carlo." *Nature* 619, 282-287 (2023). *[Original QeMCMC with quartic speedup]*

2. **Marshall, S. et al.** "QeMCMC for combinatorial optimization." arXiv:2602.06171 (2026). *[Extension with warm-starting QAOA + parallel tempering]*

3. **Metropolis, N. et al.** "Equation of State Calculations by Fast Computing Machines." Journal of Chemical Physics 21, 1087 (1953). *[Original Metropolis-Hastings]*

4. **Hastings, W.K.** "Monte Carlo Sampling Methods Using Markov Chains and Their Applications." Biometrika 57, 97-109 (1970). *[Metropolis-Hastings generalization]*

5. **Somma, R.D. et al.** "Quantum Speedup by Quantum Annealing." Physical Review Letters 109, 050501 (2012). *[Quantum speedup for simulated annealing]*

6. **Bravyi, S. et al.** "Classical algorithms for quantum mean values." arXiv:2301.04129 (2023). *[Dequantization considerations]*

7. **Koch, T. et al.** "QOBLIB." arXiv:2504.03832 (2025). *[Benchmark instances used in Marshall 2026]*
