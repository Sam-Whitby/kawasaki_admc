"""
Lattice state initialisation and utilities.

Hard lattice: numpy integer array [L, L], values 0..P-1
Soft lattice: torch float tensor [R, L, L, P], soft one-hot
"""

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Hard lattice utilities
# ---------------------------------------------------------------------------

def random_hard_lattice(L: int, P: int, seed: int = None) -> np.ndarray:
    """
    Create a random L×L lattice with exactly L²/P particles of each type
    (assumes L² is divisible by P).
    """
    rng   = np.random.default_rng(seed)
    N     = L * L
    n_per = N // P
    tiles = np.repeat(np.arange(P, dtype=np.int64), n_per)
    # If N not divisible by P, fill remainder with type 0
    if len(tiles) < N:
        tiles = np.concatenate([tiles, np.zeros(N - len(tiles), dtype=np.int64)])
    rng.shuffle(tiles)
    return tiles.reshape(L, L)


def one_hot_hard(state: np.ndarray, P: int) -> np.ndarray:
    """
    Convert integer state [L, L] to one-hot float [L, L, P].
    """
    L     = state.shape[0]
    oh    = np.zeros((L, L, P), dtype=np.float32)
    r_idx = np.arange(L)[:, None]
    c_idx = np.arange(L)[None, :]
    oh[r_idx, c_idx, state] = 1.0
    return oh


# ---------------------------------------------------------------------------
# Soft lattice utilities
# ---------------------------------------------------------------------------

def random_soft_lattice(R: int, L: int, P: int, seed: int = None) -> torch.Tensor:
    """
    Create R random soft lattice states [R, L, L, P].

    Each replica starts as a hard random assignment (one-hot), giving exact
    particle-count conservation.  Built entirely in PyTorch to avoid
    the numpy ↔ torch bridge (incompatible with numpy >= 2.0).
    """
    N     = L * L
    n_per = N // P
    gen   = torch.Generator()
    if seed is not None:
        gen.manual_seed(seed)

    states = []
    for _ in range(R):
        # Build particle assignment: n_per of each type 0..P-1
        types = torch.arange(P, dtype=torch.long).repeat(n_per)
        if len(types) < N:
            pad   = torch.zeros(N - len(types), dtype=torch.long)
            types = torch.cat([types, pad])
        # Random permutation
        perm       = torch.randperm(N, generator=gen)
        assignment = types[perm]               # [N] int64, values 0..P-1
        # One-hot encode  [N, P]
        oh = torch.zeros(N, P)
        oh.scatter_(1, assignment.unsqueeze(1), 1.0)
        states.append(oh.view(L, L, P))

    return torch.stack(states)  # [R, L, L, P]


def uniform_soft_lattice(R: int, L: int, P: int) -> torch.Tensor:
    """
    Uniform soft lattice: every site has probability 1/P for every type.
    This is the β=0 (infinite-temperature) steady state.
    """
    return torch.full((R, L, L, P), 1.0 / P)


def particle_counts_soft(state: torch.Tensor) -> torch.Tensor:
    """
    Expected number of particles of each type across the lattice.
    Returns [R, P].
    """
    return state.sum(dim=(1, 2))  # sum over L×L sites


def make_J(P: int, symmetric: bool = True, constrained: bool = True,
           seed: int = 0) -> torch.Tensor:
    """
    Initialise a random coupling matrix J of shape [P, P].

    Args:
        P:           number of particle types
        symmetric:   if True, enforce J[p,q] = J[q,p]
        constrained: if True, shift so that all elements sum to zero
        seed:        random seed

    Returns:
        J: [P, P] float tensor
    """
    torch.manual_seed(seed)
    J = torch.randn(P, P)
    if symmetric:
        J = 0.5 * (J + J.T)
    if constrained:
        J = J - J.mean()
    return J


def constrain_J(J_raw: torch.Tensor) -> torch.Tensor:
    """
    Project coupling matrix onto the zero-sum constraint: Σ J_{pq} = 0.
    Used as a reparameterisation: J = constrain_J(J_raw).
    Gradients flow through this operation normally.
    """
    return J_raw - J_raw.mean()
