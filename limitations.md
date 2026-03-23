# Limitations of the soft-state method

This file summarises the ways in which the soft-state (differentiable) Kawasaki
dynamics used in this codebase departs from true hard Kawasaki MC, and the
conditions under which the two are close.

---

## 1. The fundamental approximation: sites are treated as independent

In hard Kawasaki MC the system is always in one specific configuration.
Averaging over many runs produces a joint probability distribution over all
L×L sites that contains correlations between neighbouring sites — knowing
that site (r,c) holds type k changes the probabilities for its neighbours.

The soft state stores only the *marginal* distribution at each site independently
as a length-P probability vector.  It discards all inter-site correlations.
This is the defining assumption of a mean-field model.

The energy computed from the soft state,

    E_soft = Σ_{adjacent (i,j)} x_i^T J x_j

is the energy averaged over a product distribution — as if each site independently
drew its particle type from its local probability vector with no reference to its
neighbours.  This is an approximation to the true energy unless the sites are
genuinely statistically independent (which they are not, except at infinite
temperature).

---

## 2. The mean-field error compounds with every step

The soft update for one step starting from a one-hot state is exact in expectation:
the new probability vector at site a is precisely the expected value of the site
after a hard Kawasaki step.  But after that first step, the site vectors are no
longer sharply peaked (one-hot), and from step two onwards the soft dynamics
introduce a systematic error.

At step t+1, delta-E is computed from the *current soft state*.  In the hard
system, delta-E would be computed from a sharp one-hot configuration that still
has real inter-site correlations accumulated from all previous steps.  The soft
model uses the mean-field expectation of delta-E instead, which ignores those
correlations.  The acceptance probability p_acc is therefore wrong (it is the
acceptance probability for the mean-field energy, not the true energy), and the
blend applied to the site vectors accumulates error.

This error compounds multiplicatively.  After N steps the soft state can diverge
substantially from the true marginal distributions.

---

## 3. More sweeps per step makes things worse, not better

A natural intuition is that bundling many swaps into one "step" might average
out the approximation errors.  This is incorrect.

Each individual soft swap introduces mean-field error by blurring the site
vectors away from being sharply peaked.  Chaining 100 soft swaps in a row
applies 100 rounds of blurring.  After a large number of soft steps the
probability vectors at every site converge toward a nearly-uniform distribution
over particle types — no longer resembling any real hard configuration.

The averaging that *does* reduce error is averaging over different starting
configurations (what the R replicas do).  That is an average over noise in the
initial conditions, not an average that removes the mean-field approximation
from within a single trajectory.

---

## 4. Particle-count conservation holds in expectation, not per-site

In hard Kawasaki the total number of each particle type is exactly conserved in
every trajectory.  A swap exchanges two particles; the counts never change.

In the soft model the *expected* total count of each type,

    Σ_{r,c} x[r,c,k]

is preserved exactly by the soft swap (it is a convex combination of the two
site vectors, which preserves the sum).  However, the site-level distributions
spread over time.  After many soft steps, a site that started as "definitely
type 2" may hold a diffuse distribution over several types.  No individual
hard trajectory would produce this; it is an artefact of the mean-field
averaging.

---

## 5. Gradient vanishing over long trajectories

The gradient of the final energy with respect to J is computed by unrolling
the N-step computation graph through backpropagation (identical in structure
to backpropagation through time in a recurrent network).

The gradient contribution from step t involves a product of N−t Jacobian
factors, one per state transition.  Each Jacobian is controlled by the blend
coefficient (1 − p_acc).  When acceptance rates are low (moves are mostly
rejected), these factors are small, and the gradient signal from early steps
is exponentially suppressed relative to the signal from the last few steps.

In practice, the optimiser therefore learns mainly from the last few Kawasaki
steps, and the effect of J on early-trajectory behaviour is largely invisible
to the gradient.  Gradient clipping (max_norm = 5.0) prevents the opposite
problem — explosion when acceptance rates are high — but does not fix vanishing.

The chain is N links long.  For N = 50 this is comparable to a 50-layer
recurrent network.  For N > ~100 vanishing gradients become severe.

---

## 6. The soft dynamics does not reproduce the correct equilibrium distribution

True Kawasaki MC converges (in the long-time limit) to the Boltzmann
distribution exp(−β E(σ)) / Z over all configurations σ.

The soft dynamics converges to a fixed point of the mean-field rate equations,
which is the mean-field approximation to the Boltzmann distribution.  This
fixed point factorises over sites and does not contain the inter-site
correlations present in the true Boltzmann distribution.  For systems with
strong coupling (large |J|) or near a phase transition, this difference is
large.

As a consequence, the optimiser in this codebase is minimising the mean-field
energy at the soft fixed point, which is a proxy for — but not identical to —
the true equilibrium energy.

---

## 7. The β = 0 limit: where the soft and hard dynamics are exactly identical

At β = 0 every proposed swap is accepted (p_acc = 1 everywhere).  The soft
update becomes a pure exchange of the two probability vectors:

    x_a_new = x_b
    x_b_new = x_a

Starting from one-hot states, one-hot vectors remain one-hot under swaps (a
permutation of the 1s and 0s).  There is no blurring.  The mean-field
approximation introduces no error at any step because no mixing ever occurs.

The soft and hard dynamics are therefore **exactly equivalent at β = 0** at
every step, not just the first.

---

## 8. The small-β regime: controlled approximation

For small but nonzero β, the acceptance probability is

    p_acc ≈ 1 − β · max(0, ΔE)

The blend coefficient (1 − p_acc) that mixes the two site vectors is O(β).
After one step from a one-hot state, the deviation from one-hot is O(β).
The mean-field error introduced at the next step — which now operates on a
slightly blurred state — is O(β²) per step.  After N steps the accumulated
error is O(N β²).

In this regime the soft dynamics is a controlled approximation to true Kawasaki.
The approximation improves as β → 0 and deteriorates as β or N increases.

The practical implication: for this optimiser the soft-state method is most
trustworthy at moderate inverse temperatures (β ≈ 0.5–2) with short trajectory
lengths (N ≈ 10–50).  At large β or large N the gradients become increasingly
misleading as proxies for the true gradient of the hard-MC energy.

---

## 9. Comparison with the ADMC equilibrium approach

The reference code (refraction-ray/admc, arXiv:1911.09117) never forms soft
states and does not propagate gradients through individual MC steps.  Instead
it runs true hard MC until equilibrium and uses the detach (stop-gradient)
trick to compute the gradient of the equilibrium expectation ⟨E⟩ with respect
to J.  This gradient is unbiased and does not suffer from mean-field error or
gradient vanishing.

The trade-off is that the ADMC approach can only differentiate the equilibrium
energy, not the finite-time relaxation.  The two approaches answer different
questions:

| Question | Appropriate method |
|---|---|
| Which J minimises the equilibrium energy? | ADMC detach trick |
| Which J causes the system to relax fastest in N steps from disorder? | Soft-state trajectory AD (this codebase) |

For the goal stated in this codebase (minimise energy reached in finite time
from a random start) the soft-state approach is the natural choice, subject
to the limitations above.

---

## Summary table

| Limitation | Severity | Improves when |
|---|---|---|
| Mean-field bias per step | Moderate | β small, P large |
| Error compounds over trajectory | Grows with N | N small |
| More sweeps per step | Makes it worse | — |
| Count conservation per site | Artefact only | β small |
| Gradient vanishing | Severe for N > ~100 | N small, β moderate |
| Wrong equilibrium distribution | Moderate–severe at low T | β small |
| Exact agreement with hard MC | Only at β = 0 | — |
