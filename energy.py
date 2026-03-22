"""
Energy computations for the Kawasaki ADMC lattice model.

Supports both:
  - Hard (integer) representations for standard MC simulation
  - Soft (float one-hot) representations for automatic differentiation

State shapes:
  Hard: [L, L]        int64  — particle type indices 0..P-1
  Soft: [R, L, L, P]  float  — probability of each type at each site
"""

import torch
import numpy as np


# ---------------------------------------------------------------------------
# Hard (integer / numpy) energy
# ---------------------------------------------------------------------------

def energy_hard(state: np.ndarray, J: np.ndarray) -> float:
    """
    Total energy for a single hard lattice state.

    E = Σ_{adjacent pairs (i,j)} J[s_i, s_j]
    Summed over right and down neighbours only (to avoid double-counting).

    Args:
        state: [L, L] int array, values 0..P-1
        J:     [P, P] float array

    Returns:
        scalar energy
    """
    right = np.roll(state, -1, axis=1)
    down  = np.roll(state, -1, axis=0)
    return float(J[state, right].sum() + J[state, down].sum())


def local_energy_hard(state: np.ndarray, J: np.ndarray, r: int, c: int) -> float:
    """
    Sum of J[s[r,c], s[n]] over all 4 neighbours of site (r,c).
    Used to compute ΔE efficiently in Kawasaki moves.
    """
    L = state.shape[0]
    s = state[r, c]
    n_right = state[r, (c + 1) % L]
    n_left  = state[r, (c - 1) % L]
    n_down  = state[(r + 1) % L, c]
    n_up    = state[(r - 1) % L, c]
    return float(J[s, n_right] + J[s, n_left] + J[s, n_down] + J[s, n_up])


def delta_energy_kawasaki_hard(
    state: np.ndarray, J: np.ndarray, r1: int, c1: int, r2: int, c2: int
) -> float:
    """
    Energy change ΔE = E_after - E_before for swapping sites (r1,c1) and (r2,c2).
    Works for any adjacent pair.  Assumes J is symmetric.

    ΔE = Σ_{n∈N(a)\\{b}} [J[s_b,s_n] - J[s_a,s_n]]
       + Σ_{n∈N(b)\\{a}} [J[s_a,s_n] - J[s_b,s_n]]

    The a-b bond itself contributes J[s_b,s_a] - J[s_a,s_b] = 0 for symmetric J
    and is therefore excluded from both sums to avoid double-counting.
    """
    L  = state.shape[0]
    sa = state[r1, c1]
    sb = state[r2, c2]

    def nbrs_excluding(r, c, ex_r, ex_c):
        """4 neighbours of (r,c) with (ex_r,ex_c) excluded."""
        candidates = [
            (r,           (c + 1) % L),
            (r,           (c - 1) % L),
            ((r + 1) % L, c          ),
            ((r - 1) % L, c          ),
        ]
        return [state[rr, cc] for (rr, cc) in candidates
                if not (rr == ex_r and cc == ex_c)]

    na = nbrs_excluding(r1, c1, r2, c2)
    nb = nbrs_excluding(r2, c2, r1, c1)

    de = (sum(J[sb, n] - J[sa, n] for n in na) +
          sum(J[sa, n] - J[sb, n] for n in nb))
    return float(de)


# ---------------------------------------------------------------------------
# Soft (differentiable / torch) energy
# ---------------------------------------------------------------------------

def energy_soft(state: torch.Tensor, J: torch.Tensor) -> torch.Tensor:
    """
    Total energy for a batch of soft lattice states.

    E = Σ_{adjacent (i,j)} x_i^T J x_j
      = Σ_{adjacent (i,j)} (x_i @ J · x_j)

    Summed over right and down neighbours (no double-counting).

    Args:
        state: [R, L, L, P] float tensor — soft one-hot probabilities
        J:     [P, P]        float tensor — coupling matrix

    Returns:
        energy: [R] float tensor
    """
    # (state @ J)[r,i,j,q] = Σ_p state[r,i,j,p] * J[p,q]
    xJ = state @ J                          # [R, L, L, P]

    state_right = torch.roll(state, -1, dims=2)  # [R, L, L, P]
    state_down  = torch.roll(state, -1, dims=1)  # [R, L, L, P]

    e_right = (xJ * state_right).sum(-1)    # [R, L, L]
    e_down  = (xJ * state_down ).sum(-1)    # [R, L, L]

    return (e_right + e_down).sum((-1, -2)) # [R]


def delta_energy_soft(
    state: torch.Tensor,
    J: torch.Tensor,
    r1: int, c1: int,
    r2: int, c2: int,
) -> torch.Tensor:
    """
    ΔE for swapping sites (r1,c1) and (r2,c2) in a soft state.

    Assumes J is symmetric.  The a-b bond is excluded from both neighbour
    sums (its contribution to ΔE is zero for symmetric J).

    ΔE = (x_b - x_a) @ J @ Σ_{n∈N(a)\\{b}} x_n
       - (x_b - x_a) @ J @ Σ_{n∈N(b)\\{a}} x_n

    Args:
        state: [R, L, L, P]
        J:     [P, P]
        r1,c1: first site coordinates
        r2,c2: second site coordinates (must be adjacent to first)

    Returns:
        delta_e: [R]
    """
    _, L, _, _ = state.shape

    x_a = state[:, r1, c1, :]   # [R, P]
    x_b = state[:, r2, c2, :]   # [R, P]

    def sum_neighbours_excluding(r, c, ex_r, ex_c):
        """Sum x over 4 neighbours of (r,c), excluding site (ex_r,ex_c)."""
        candidates = [
            (r,           (c + 1) % L),
            (r,           (c - 1) % L),
            ((r + 1) % L, c          ),
            ((r - 1) % L, c          ),
        ]
        tensors = [state[:, rr, cc, :] for (rr, cc) in candidates
                   if not (rr == ex_r and cc == ex_c)]
        return sum(tensors)  # [R, P]

    sn_a = sum_neighbours_excluding(r1, c1, r2, c2)  # [R, P]
    sn_b = sum_neighbours_excluding(r2, c2, r1, c1)  # [R, P]

    dx  = x_b - x_a                        # [R, P]
    Jdx = dx @ J                           # [R, P]
    return (Jdx * (sn_a - sn_b)).sum(-1)   # [R]
