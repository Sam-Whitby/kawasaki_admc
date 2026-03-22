"""
Automatic-differentiation optimisation of the coupling matrix J.

Strategy
--------
We use a *soft (differentiable) Kawasaki trajectory*:
  1. Initialise R soft-lattice replicas from random hard states (β=0).
  2. Run N soft Kawasaki steps at β=1, propagating gradients through every
     step via PyTorch autograd.
  3. Compute the mean final energy across replicas as the cost function.
  4. Backpropagate to obtain ∂E/∂J and update J with Adam.

The constraint Σ_{p,q} J_{pq} = 0 is enforced via reparameterisation:
  J_effective = J_raw - mean(J_raw)
where J_raw is the unconstrained parameter tensor.

Comparison with the ADMC approach
----------------------------------
The ADMC paper (refraction-ray/admc, arXiv:1911.09117) computes gradients of
*equilibrium* expectations d⟨E⟩/dθ using the detach (stop-gradient) trick:

    ⟨E⟩ ≈ ⟨(p/⊥p) E⟩ / ⟨p/⊥p⟩       where ⊥ = stop_gradient

This approach is unbiased for equilibrium expectations but does NOT propagate
gradients through individual MC steps.  It requires equilibrated samples.

Here we propagate through every step (trajectory differentiation), which is
appropriate for optimising *finite-time* relaxation.  The cost is a biased
but low-variance gradient estimate due to the soft-state approximation.

For reference, we also provide `admc_equilibrium_gradient()` which implements
the detach trick from the paper for comparison.
"""

from __future__ import annotations
import torch
import numpy as np
from typing import Callable


# ---------------------------------------------------------------------------
# Core optimisation loop
# ---------------------------------------------------------------------------

def optimise(
    P: int,
    L: int,
    R: int,
    N: int,
    n_epochs: int,
    lr: float = 0.01,
    beta: float = 1.0,
    seed: int = 0,
    constrained: bool = True,
    J_init: torch.Tensor = None,
    callback: Callable = None,
    verbose: bool = True,
) -> tuple[torch.Tensor, list[float]]:
    """
    Optimise the coupling matrix J to minimise mean final energy.

    Args:
        P:          number of particle types
        L:          lattice side length
        R:          number of parallel replicas (averaged for cost)
        N:          number of soft Kawasaki steps per epoch
        n_epochs:   number of optimisation epochs
        lr:         Adam learning rate
        beta:       inverse temperature for the productive run
        seed:       random seed
        constrained: enforce Σ J = 0 via reparameterisation
        J_init:     initial J; random if None
        callback:   called as callback(epoch, cost, J_eff) if provided
        verbose:    print progress

    Returns:
        J_optimised: [P, P] tensor
        cost_history: list of per-epoch mean energies
    """
    from lattice  import random_soft_lattice, constrain_J, make_J
    from kawasaki import soft_kawasaki_trajectory
    from energy   import energy_soft

    torch.manual_seed(seed)

    # --- Initialise J -------------------------------------------------------
    if J_init is not None:
        J_raw = J_init.clone().detach().requires_grad_(True)
    else:
        J_raw = make_J(P, symmetric=True, constrained=False, seed=seed)
        J_raw = J_raw.requires_grad_(True)

    optimizer    = torch.optim.Adam([J_raw], lr=lr)
    cost_history = []

    # Pre-sample bonds for each epoch so we can re-use them (reduces noise)
    # Bonds are fixed noise: they don't depend on J.
    epoch_bonds = []
    for _ in range(n_epochs):
        bonds = [
            (int(torch.randint(L, ())), int(torch.randint(L, ())),
             int(torch.randint(2, ())))
            for _ in range(N)
        ]
        epoch_bonds.append(bonds)

    for epoch in range(n_epochs):
        optimizer.zero_grad()

        # Effective (constrained) J
        J_eff = constrain_J(J_raw) if constrained else J_raw

        # Fresh random initial states (no gradient needed for init)
        with torch.no_grad():
            state0 = random_soft_lattice(R, L, P, seed=epoch)

        # Run trajectory — gradients flow through every step
        _, energies = soft_kawasaki_trajectory(
            state0, J_eff, beta=beta, n_steps=N,
            bonds=epoch_bonds[epoch],
        )

        # Cost = mean final energy across replicas
        cost = energies[-1].mean()
        cost.backward()

        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_([J_raw], max_norm=5.0)

        optimizer.step()
        cost_history.append(cost.item())

        if verbose and (epoch % max(1, n_epochs // 20) == 0 or
                        epoch == n_epochs - 1):
            grad_norm = J_raw.grad.norm().item() if J_raw.grad is not None else 0.0
            print(f"Epoch {epoch:4d}/{n_epochs}  cost={cost.item():+.4f}  "
                  f"|∇J|={grad_norm:.4f}")

        if callback is not None:
            with torch.no_grad():
                t = constrain_J(J_raw) if constrained else J_raw
                J_eff_np = np.array(t.tolist(), dtype=np.float64)
            callback(epoch, cost.item(), J_eff_np)

    with torch.no_grad():
        J_final = (constrain_J(J_raw) if constrained else J_raw).detach()

    return J_final, cost_history


# ---------------------------------------------------------------------------
# ADMC-style equilibrium gradient (for comparison)
# ---------------------------------------------------------------------------

def admc_equilibrium_gradient(
    state_samples: torch.Tensor,
    J: torch.Tensor,
    beta: float,
) -> torch.Tensor:
    """
    Estimate d⟨E⟩/dJ using the ADMC detach trick (Theorem 2,
    arXiv:1911.09117).  Requires equilibrated samples.

    ⟨E⟩ ≈ ⟨(p/⊥p) E⟩ / ⟨p/⊥p⟩

    where p = exp(-β E) and ⊥ = stop_gradient.

    This gives an unbiased gradient for the *equilibrium* expectation,
    propagating through J only via the energy and not through the MC steps.

    Args:
        state_samples: [R, L, L, P] or a list of [L, L] int arrays
                       (must be near-equilibrium samples)
        J:             [P, P] with requires_grad=True
        beta:          inverse temperature

    Returns:
        mean energy estimate (scalar tensor); call .backward() to get dE/dJ
    """
    from energy import energy_soft

    if not isinstance(state_samples, torch.Tensor):
        raise TypeError("state_samples must be a [R,L,L,P] float tensor.")

    e       = energy_soft(state_samples, J)          # [R]
    log_p   = -beta * e
    log_p0  = -beta * e.detach()                     # ⊥(log p)
    ratio   = torch.exp(log_p - log_p0)              # p / ⊥p  [R]

    mean_e  = (ratio * e).mean() / ratio.mean()
    return mean_e


# ---------------------------------------------------------------------------
# Finite-difference gradient checker
# ---------------------------------------------------------------------------

def finite_diff_gradient(
    state0: torch.Tensor,
    J: torch.Tensor,
    beta: float,
    N: int,
    bonds: list,
    eps: float = 1e-4,
) -> torch.Tensor:
    """
    Compute ∂(mean final energy)/∂J by finite differences.
    Used to verify the autodiff gradient.

    Returns:
        grad_fd: [P, P] numpy array
    """
    from kawasaki import soft_kawasaki_trajectory
    from energy   import energy_soft

    P      = J.shape[0]
    J_list = J.detach().tolist()   # Python list-of-lists (avoids numpy bridge)
    grad   = np.zeros((P, P))

    def cost_fn(J_lst):
        Jt = torch.tensor(J_lst, dtype=torch.float32)
        with torch.no_grad():
            _, energies = soft_kawasaki_trajectory(
                state0.clone(), Jt, beta=beta, n_steps=N, bonds=bonds
            )
        return energies[-1].mean().item()

    for p in range(P):
        for q in range(P):
            Jp  = [row[:] for row in J_list]; Jp[p][q]  += eps
            Jm  = [row[:] for row in J_list]; Jm[p][q]  -= eps
            grad[p, q] = (cost_fn(Jp) - cost_fn(Jm)) / (2 * eps)

    return grad
