# Kawasaki ADMC

**Automatic-differentiation Monte Carlo for Kawasaki-dynamics lattice models**

Optimises a coupling matrix **J** to minimise the mean energy reached by a
Kawasaki MC simulation in finite time, using PyTorch autograd to propagate
gradients through every MC step.

---

## Background

### The physical model

A 2D periodic **L × L** lattice is populated with **P** particle types, with
exactly **N_total / P** particles of each type (conserved).  When particles of
type *p* and *q* are adjacent (distance = 1 lattice site), the pair
contributes **J[p, q]** to the total energy:

```
E = Σ_{adjacent (i,j)} J[s_i, s_j]
```

J is a symmetric **P × P** matrix (J[p,q] = J[q,p]).

### Kawasaki dynamics

The system evolves by **Kawasaki moves**: randomly chosen adjacent pairs are
swapped with Metropolis probability **min(1, exp(−β ΔE))**, preserving the
total count of each particle type (canonical ensemble).  At β = 0 every swap
is accepted; at large β the system freezes into low-energy configurations.

### What is being optimised?

Starting from a random (β = 0) initial configuration, the system is run for
**N** Kawasaki steps at **β = 1**.  We ask: **which coupling matrix J
minimises the mean energy reached after those N steps?**

The average is taken over **R** independent replicas run in parallel, reducing
variance.  A constraint **Σ_{p,q} J[p,q] = 0** is optionally imposed so that
the scale of J is fixed.

---

## How automatic differentiation is implemented

### The challenge: discrete Monte Carlo

Standard Monte Carlo steps are *discrete and stochastic*, making
differentiation non-trivial.

The reference code ([refraction-ray/admc](https://github.com/refraction-ray/admc),
arXiv: [1911.09117](https://arxiv.org/abs/1911.09117)) uses the
**detach (stop-gradient) trick** to differentiate *equilibrium expectations*:

```
d⟨O⟩/dθ  computed via  ⟨(p / stop_grad(p)) · O⟩ / ⟨p / stop_grad(p)⟩
```

This is an unbiased gradient estimator for the Boltzmann expectation at
equilibrium, but it does **not** propagate gradients through each individual
MC step.

### The soft-state approach (this work)

To propagate gradients through every MC step we use a **soft (differentiable)
state representation**:

| | Hard MC (integer) | Soft MC (differentiable) |
|---|---|---|
| State shape | `[L, L]` int64 | `[R, L, L, P]` float32 |
| Site value | particle type 0…P-1 | probability vector over P types |
| Kawasaki swap | hard integer exchange | soft convex blend |

The soft update rule for swapping sites **a** and **b**:

```
x_a_new = p_acc · x_b + (1 − p_acc) · x_a
x_b_new = p_acc · x_a + (1 − p_acc) · x_b
```

where `p_acc = min(1, exp(−β ΔE))` and ΔE is computed differentiably from J.

Because `p_acc` depends on J through ΔE, the entire N-step trajectory is a
differentiable function of J, enabling standard reverse-mode autodiff
(`cost.backward()`) to compute `∂(mean final energy) / ∂J`.

### Constraint enforcement

The zero-sum constraint is enforced by reparameterisation:

```python
J_eff = J_raw - mean(J_raw)
```

Gradients flow through this linear operation normally.

---

## Limitations and comparison with ADMC

| Aspect | ADMC paper | This code |
|---|---|---|
| MC dynamics | Spin flips (Ising) | Kawasaki swaps (multi-type) |
| Gradient method | Detach/score-function trick | Soft-state trajectory AD |
| Gradient target | Equilibrium ⟨E⟩ | Finite-time relaxation |
| Bias | Unbiased for equilibrium | Biased (mean-field approximation) |
| Long trajectories | Stable (samples re-weighted) | Gradient can vanish/explode |

**Key limitations of the soft-state approach:**

1. **Mean-field bias.**  Replacing hard particle labels with continuous
   probabilities is a mean-field relaxation.  The gradients are correct for
   the soft model but are only approximate for the true discrete system.
   The approximation improves when acceptance probabilities are close to 0 or
   1 (low temperature or very unfavourable moves).

2. **Gradient explosion/vanishing.**  Propagating gradients through N
   sequential matrix operations can cause instability for large N.  Gradient
   clipping (`max_norm = 5.0`) is applied by default.

3. **Conservation is approximate per-step.**  The total *expected* count
   Σ_{r,c} x[r,c,k] is exactly preserved by each soft Kawasaki step.
   However, individual site probabilities mix over time, so the one-hot
   property of the initial state is lost.

4. **Not equivalent to ADMC for equilibrium.**  For the goal of minimising
   the *equilibrium* energy, the ADMC detach trick is unbiased and should be
   preferred.  The soft-state approach is most appropriate when the
   finite-time trajectory matters (e.g., speed of relaxation).

5. **No GPU support** in the current implementation (uses CPU-only PyTorch).

---

## File structure

```
kawasaki_admc/
├── energy.py        Hard and soft energy/ΔE functions
├── lattice.py       Lattice initialisation, J construction, utilities
├── kawasaki.py      Hard Kawasaki MC (HardKawasaki class) and
│                    soft differentiable Kawasaki steps/trajectories
├── optimize.py      Optimisation loop, ADMC equilibrium gradient,
│                    finite-difference gradient checker
├── visualize.py     Animation and static plots
├── main.py          Command-line interface
├── tests.py         19 unit tests (pytest)
└── requirements.txt torch, numpy, matplotlib, pytest
```

---

## Installation

```bash
pip install torch numpy matplotlib pytest
```

---

## Usage

### 1. Visualise equilibration

Run a hard Kawasaki MC simulation and watch the system equilibrate.  Shows
the lattice (coloured by particle type), the coupling matrix J, and the
energy vs time.

```bash
python3 main.py simulate --L 10 --P 10 --beta 1.0 --frames 300
```

Options:
```
--L              Lattice side length          (default: 10)
--P              Number of particle types     (default: 10)
--beta           Inverse temperature          (default: 1.0)
--frames         Number of animation frames   (default: 200)
--eq-sweeps      Equilibration sweeps at β=0  (default: 100)
--save PATH      Save animation (.mp4 / .gif)
```

### 2. Optimise J

Optimise the coupling matrix to minimise the mean final energy.

```bash
python3 main.py optimise --L 10 --P 10 --R 10 --N 50 --epochs 100 --lr 0.01
```

Options:
```
--L              Lattice side length          (default: 10)
--P              Number of particle types     (default: 10)
--R              Parallel replicas            (default: 10)
--N              MC steps per epoch           (default: 50)
--epochs         Optimisation epochs          (default: 100)
--lr             Adam learning rate           (default: 0.01)
--beta           Inverse temperature          (default: 1.0)
--no-constraint  Disable Σ J = 0 constraint
--no-plot        Skip the optimisation plot
```

### 3. Verify autodiff gradients

Check that PyTorch autograd gradients agree with finite differences.

```bash
python3 main.py check-grad --L 6 --P 4 --N 10
```

### 4. Run tests

```bash
python3 -m pytest tests.py -v
```

---

## Example: optimisation output

```
Kawasaki ADMC optimisation
  L=10  P=10  R=10  N=50
  epochs=100  lr=0.01  beta=1.0
  constrained=True

Epoch    0/100  cost=-12.3401  |∇J|=0.8712
Epoch    5/100  cost=-14.1233  |∇J|=0.7341
...
Epoch   99/100  cost=-18.9102  |∇J|=0.2103

Initial cost:  -12.3401
Final cost:    -18.9102
Improvement:   +6.5701
```

---

## Theory references

- **ADMC paper**: Lei Wang, "Automatic Differentiation of Programs with
  Discrete Randomness", *Physical Review Research* 5, 033041 (2023).
  arXiv: [1911.09117](https://arxiv.org/abs/1911.09117)
- **Kawasaki dynamics**: K. Kawasaki, *Phys. Rev.* 145, 224 (1966)
- **Straight-through estimator**: Y. Bengio et al.,
  "Estimating or Propagating Gradients Through Stochastic Neurons",
  arXiv: [1308.3432](https://arxiv.org/abs/1308.3432)
