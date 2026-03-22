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

## How the `optimise` function works in detail

### Replica initialisation

At the start of **every epoch**, `R` fresh initial states are created by calling:

```python
state0 = random_soft_lattice(R, L, P, seed=epoch)
```

The seed is the epoch number (0, 1, 2, …), so the initial states change every
epoch.  Inside `random_soft_lattice` a single `torch.Generator` is seeded once
and then called `R` times in sequence.  Because each `torch.randperm` call
advances the generator state, the `R` replicas within one epoch each receive
a **different random permutation** of the particle labels — they are genuinely
distinct configurations, not copies.

Concretely, each replica is built as a hard one-hot state:

1. Construct a list `[0, 0, …, 1, 1, …, P−1, P−1, …]` with exactly
   `L²/P` copies of each particle type (exact count conservation).
2. Apply a random permutation to produce a randomly arranged lattice.
3. Convert to a one-hot float tensor of shape `[L, L, P]` where
   `state[r, c, k] = 1` if site `(r, c)` holds particle type `k`, else `0`.

The initial state has **no gradient tracking** (`with torch.no_grad()`).
It is treated as fixed input noise; the gradient is computed only with respect
to `J`.

No β = 0 warm-up is performed before the productive run.  The replicas start
directly from these fresh random one-hot states, which is equivalent to a
completely disordered (infinite-temperature) starting condition because the
particle arrangement carries no energetic bias.

### The full epoch loop

```
for epoch in 0 … n_epochs-1:
  1. zero gradients
  2. compute J_eff = J_raw − mean(J_raw)   ← enforces Σ J = 0
  3. draw R fresh random initial states    ← seed = epoch
  4. run N soft Kawasaki steps             ← fixed bond sequence for this epoch
  5. cost = mean final energy over R replicas
  6. cost.backward()                       ← propagate through all N steps
  7. clip grad norm to 5.0
  8. Adam step on J_raw
```

The bond sequence (which site-pair to try at each of the N steps) is
pre-sampled once per epoch **before** the optimisation loop starts.  This
keeps the bonds fixed during the backward pass: they are not differentiated
because they do not depend on J.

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

#### Origin of the idea

The soft-state representation was designed specifically for this codebase.  It
was not taken from the ADMC paper or repository (which uses a fundamentally
different method — see below), nor from any single existing paper.  It is an
application of ideas that appear independently in several areas of the
literature and are combined here:

- **Mean-field theory** (statistical mechanics): replacing a discrete spin or
  particle label at each site with a continuous local magnetisation or density
  is the standard mean-field step.  A one-hot vector is the sharpest possible
  member of the simplex `{ x ∈ ℝᴾ : xₖ ≥ 0, Σₖ xₖ = 1 }`.  Replacing it
  with a soft probability vector relaxes the lattice to mean-field form.

- **Straight-through and relaxation estimators** (machine learning): when a
  discrete stochastic operation blocks gradient flow, a common remedy is to
  replace the hard binary decision with a soft continuous proxy in the
  computation graph.  The earliest systematic treatment is the straight-through
  estimator (Bengio et al., 2013, arXiv:1308.3432).  Gumbel-Softmax (Jang et
  al., 2017; Maddison et al., 2017) applies the same principle to categorical
  variables by replacing samples from a categorical distribution with samples
  from a continuous temperature-parametrised distribution.

- **Expected-value dynamics**: the specific update rule used here — replacing
  the hard accept/reject branch with its *expected value* — can be derived
  without invoking any ML literature at all.  In a single hard Kawasaki step,
  the new value of site **a** is a Bernoulli mixture:

  ```
  x_a_new =  x_b  with probability  p_acc
           =  x_a  with probability  1 − p_acc
  ```

  Taking the expectation gives exactly the soft update:

  ```
  E[x_a_new] = p_acc · x_b + (1 − p_acc) · x_a
  ```

  Running the dynamics on expected values rather than samples is the defining
  step of **mean-field kinetics**, well known in the physics literature.

The ADMC reference code does **not** use any of these ideas.  It never forms a
soft lattice state.  Instead it applies `tf.stop_gradient` to make the
partition function cancel in an importance-sampling ratio, giving an unbiased
gradient of the *equilibrium* expectation without touching individual MC steps
(see the "Comparison with ADMC" section below).

#### How the soft representation works, step by step

**State tensor.**  Each site on the lattice is represented by a length-P
probability vector.  The full lattice for one replica is a tensor of shape
`[L, L, P]`.  R replicas are stacked into `[R, L, L, P]`.  At initialisation
every site is a hard one-hot vector (one entry = 1, rest = 0), so the soft
state is identical to a hard state at the start.

```
Hard site (r, c) with particle type 2 out of P=4:
  integer representation:  state[r, c] = 2
  one-hot representation:  state[r, c] = [0, 0, 1, 0]
```

**Energy.**  The hard energy `E = Σ_{adj} J[s_i, s_j]` has a natural bilinear
form that extends to soft states without any approximation:

```
E = Σ_{adjacent (i,j)} xᵢᵀ J xⱼ
```

For one-hot inputs this recovers the hard energy exactly
(verified by `TestEnergySoft.test_soft_energy_matches_hard_for_one_hot`).
For non-one-hot soft states it gives the *expected* energy under the
site-independent product distribution.  This expression is fully
differentiable in J via standard matrix operations.

**ΔE for a proposed swap.**  When proposing to swap adjacent sites **a** and
**b**, the energy change depends only on the neighbourhood:

```
ΔE = (x_b − x_a) · J · Σ_{n ∈ N(a)\{b}} xₙ
   − (x_b − x_a) · J · Σ_{n ∈ N(b)\{a}} xₙ
```

The a–b bond itself cancels (contributes zero for symmetric J and is excluded
from both sums).  This ΔE is differentiable in J and in the state tensors.

**Acceptance probability.**  The soft acceptance probability is computed as:

```python
log_p = torch.clamp(-beta * delta_e, max=0.0)   # [R]
p_acc = torch.exp(log_p)                          # [R], values in (0, 1]
```

This is exactly `min(1, exp(−β ΔE))` but written in a form that keeps
gradients numerically stable.  `p_acc` depends on J through `delta_e`, so
PyTorch can differentiate through it.

**Soft swap.**  The new values at sites **a** and **b** are the expected-value
update:

```python
new_x_a = p_acc · x_b + (1 − p_acc) · x_a   # [R, P]
new_x_b = p_acc · x_a + (1 − p_acc) · x_b   # [R, P]
```

`p_acc` is broadcast as `[R, 1]` to act element-wise on the `[R, P]` site
vectors.  All other sites are unchanged.  The update is assembled without
in-place operations so PyTorch can backpropagate through it:

```python
new_state = (
    state   * (1 − mask_a − mask_b)
  + mask_a  * new_x_a.expand(R, L, L, P)
  + mask_b  * new_x_b.expand(R, L, L, P)
)
```

**Properties preserved.**
- Each site still sums to 1 (convex combination of two probability vectors).
- The total expected count of each particle type `Σ_{r,c} x[r,c,k]` is
  conserved exactly (verified by the particle-count conservation test).
- The state remains element-wise non-negative throughout.

**Gradient flow.**  After N such steps, the cost is:

```python
cost = energy_soft(state_final, J_eff).mean()  # scalar
cost.backward()
```

PyTorch's autograd engine traces the computation graph backwards through all
N steps, accumulating `∂(cost)/∂J` via the chain rule.  Gradient clipping
is applied to prevent explosion for long trajectories.

| | Hard MC (integer) | Soft MC (differentiable) |
|---|---|---|
| State shape | `[L, L]` int64 | `[R, L, L, P]` float32 |
| Site value | particle type 0…P-1 | probability vector over P types |
| Kawasaki swap | hard integer exchange | convex blend weighted by p_acc |
| ΔE depends on J? | yes (but no graph) | yes (tracked by autograd) |
| Differentiable? | no | yes |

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
