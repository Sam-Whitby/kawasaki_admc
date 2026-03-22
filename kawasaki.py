"""
Kawasaki MC moves — hard (numpy) and soft (differentiable torch) variants.

Hard MC:
  Standard integer-lattice Kawasaki moves with Metropolis accept/reject.
  Used for visualisation, equilibration, and ground-truth reference.

Soft (differentiable) MC:
  Each site carries a continuous probability distribution over particle types.
  A "swap" blends distributions weighted by the soft acceptance probability.
  This allows gradients to flow through every MC step via PyTorch autograd.

  The soft representation is a mean-field relaxation:
    - Particle-count conservation holds in expectation but not exactly per site.
    - At beta=0, every swap is accepted (p_acc=1) so the dynamics are exact.
    - At finite beta, the soft dynamics are a biased but differentiable
      approximation to hard Kawasaki.  The approximation improves as the
      per-step acceptance probability approaches 0 or 1.
"""

from __future__ import annotations
import numpy as np
import torch
from energy import delta_energy_kawasaki_hard, delta_energy_soft


# ---------------------------------------------------------------------------
# Hard Kawasaki MC
# ---------------------------------------------------------------------------

class HardKawasaki:
    """
    Single-replica hard Kawasaki MC on an L×L periodic lattice.

    Particle types are integers 0..P-1.
    """

    def __init__(self, state: np.ndarray, J: np.ndarray, beta: float = 0.0,
                 rng: np.random.Generator = None):
        self.state = state.copy()
        self.J     = J
        self.beta  = beta
        self.L     = state.shape[0]
        self.rng   = rng or np.random.default_rng()
        self.n_accepted = 0
        self.n_proposed = 0

    def step(self) -> bool:
        """
        One Kawasaki move: propose a random adjacent swap, accept/reject.
        Returns True if accepted.
        """
        L   = self.L
        rng = self.rng

        # Pick random site
        r1 = int(rng.integers(L))
        c1 = int(rng.integers(L))

        # Pick random adjacent direction: 0=right, 1=down
        direction = int(rng.integers(2))
        if direction == 0:
            r2, c2 = r1, (c1 + 1) % L
        else:
            r2, c2 = (r1 + 1) % L, c1

        # Skip if same type (no energy change, wastes time)
        if self.state[r1, c1] == self.state[r2, c2]:
            self.n_proposed += 1
            return False

        de = delta_energy_kawasaki_hard(self.state, self.J, r1, c1, r2, c2)

        # Metropolis criterion
        if de <= 0.0 or rng.random() < np.exp(-self.beta * de):
            self.state[r1, c1], self.state[r2, c2] = \
                self.state[r2, c2], self.state[r1, c1]
            self.n_accepted += 1
            self.n_proposed += 1
            return True

        self.n_proposed += 1
        return False

    def sweep(self, n_steps: int) -> None:
        """Perform n_steps Kawasaki moves."""
        for _ in range(n_steps):
            self.step()

    @property
    def acceptance_rate(self) -> float:
        if self.n_proposed == 0:
            return 0.0
        return self.n_accepted / self.n_proposed


# ---------------------------------------------------------------------------
# Soft (differentiable) Kawasaki MC
# ---------------------------------------------------------------------------

def _make_site_mask(R: int, L: int, P: int, r: int, c: int,
                    device: torch.device) -> torch.Tensor:
    """[R, L, L, P] binary mask, 1 only at site (r, c)."""
    mask = torch.zeros(R, L, L, P, device=device)
    mask[:, r, c, :] = 1.0
    return mask


def soft_kawasaki_step(
    state: torch.Tensor,
    J: torch.Tensor,
    beta: float,
    r1: int = None,
    c1: int = None,
    direction: int = None,
) -> torch.Tensor:
    """
    One soft (differentiable) Kawasaki step on a batch of replicas.

    Picks a single bond (same for all replicas).  If r1, c1, direction are
    None, they are drawn at random.

    The soft update rule is:
        x_a_new = p_acc * x_b + (1 - p_acc) * x_a
        x_b_new = p_acc * x_a + (1 - p_acc) * x_b

    This is a convex combination, preserving Σ_k x[r,c,k] = 1 per site and
    Σ_{r,c} x[r,c,k] = const for all k (particle-count conservation).

    Gradients flow through:
      1. The acceptance probability p_acc (via delta_E, which depends on J)
      2. The new state x_a_new, x_b_new (via the soft blend)

    Args:
        state:     [R, L, L, P]
        J:         [P, P]  (coupling matrix, may require grad)
        beta:      inverse temperature
        r1,c1:     site coordinates of first site (random if None)
        direction: 0=right, 1=down (random if None)

    Returns:
        new_state: [R, L, L, P]  (same total probability per site)
    """
    R, L, _, P = state.shape
    device     = state.device

    # Sample bond if not provided
    if r1 is None:
        r1 = int(torch.randint(L, ()).item())
    if c1 is None:
        c1 = int(torch.randint(L, ()).item())
    if direction is None:
        direction = int(torch.randint(2, ()).item())

    if direction == 0:
        r2, c2 = r1, (c1 + 1) % L
    else:
        r2, c2 = (r1 + 1) % L, c1

    # ΔE for the proposed swap  [R]
    delta_e = delta_energy_soft(state, J, r1, c1, r2, c2)

    # Soft acceptance probability  [R]
    # p_acc = min(1, exp(-β ΔE)) = exp(min(0, -β ΔE))
    log_p = torch.clamp(-beta * delta_e, max=0.0)
    p_acc = torch.exp(log_p)          # [R]

    x_a = state[:, r1, c1, :]        # [R, P]
    x_b = state[:, r2, c2, :]        # [R, P]

    p = p_acc.unsqueeze(-1)           # [R, 1]

    # Soft blended new values for sites a and b
    new_x_a = p * x_b + (1.0 - p) * x_a   # [R, P]
    new_x_b = p * x_a + (1.0 - p) * x_b   # [R, P]

    # Scatter back into full state using masks (avoids in-place ops on graph)
    mask_a = _make_site_mask(R, L, P, r1, c1, device)   # [R, L, L, P]
    mask_b = _make_site_mask(R, L, P, r2, c2, device)   # [R, L, L, P]

    new_state = (
        state   * (1.0 - mask_a - mask_b)
        + mask_a * new_x_a.view(R, 1, 1, P).expand(R, L, L, P)
        + mask_b * new_x_b.view(R, 1, 1, P).expand(R, L, L, P)
    )
    return new_state


def soft_kawasaki_trajectory(
    state0: torch.Tensor,
    J: torch.Tensor,
    beta: float,
    n_steps: int,
    bonds: list[tuple[int, int, int]] = None,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """
    Run N soft Kawasaki steps and return the final state + energy trajectory.

    If bonds is provided, it must be a list of (r1, c1, direction) tuples of
    length n_steps; otherwise bonds are sampled randomly.  Providing a fixed
    bond sequence ensures that the same moves are replayed during the backward
    pass (they are fixed noise, not differentiated).

    Args:
        state0:  [R, L, L, P]
        J:       [P, P]
        beta:    inverse temperature
        n_steps: number of Kawasaki steps
        bonds:   list of (r1, c1, direction) or None

    Returns:
        state_final: [R, L, L, P]
        energies:    list of [R] tensors (length n_steps+1, includes t=0)
    """
    from energy import energy_soft

    if bonds is None:
        R, L, _, P = state0.shape
        bonds = [
            (int(torch.randint(L, ())), int(torch.randint(L, ())),
             int(torch.randint(2, ())))
            for _ in range(n_steps)
        ]

    state     = state0
    energies  = [energy_soft(state, J)]

    for r1, c1, d in bonds:
        state = soft_kawasaki_step(state, J, beta, r1=r1, c1=c1, direction=d)
        energies.append(energy_soft(state, J))

    return state, energies


# ---------------------------------------------------------------------------
# Equilibration helper (hard MC, numpy)
# ---------------------------------------------------------------------------

def equilibrate_hard(state: np.ndarray, J: np.ndarray, beta: float,
                     n_sweeps: int, sweep_size: int = None,
                     rng: np.random.Generator = None) -> np.ndarray:
    """
    Run n_sweeps × sweep_size Kawasaki moves to equilibrate a hard lattice.

    sweep_size defaults to L² (one attempted swap per site per sweep).

    Returns final state (state is also modified in-place).
    """
    L          = state.shape[0]
    sweep_size = sweep_size or L * L
    mc         = HardKawasaki(state, J, beta=beta, rng=rng)
    mc.sweep(n_sweeps * sweep_size)
    # copy result back
    state[:] = mc.state
    return state
