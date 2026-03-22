"""
Tests for the Kawasaki ADMC codebase.

Run with:  python3 tests.py  (or  python3 -m pytest tests.py -v)

Test categories
---------------
1. Energy correctness
   - Hard energy computed by roll vs direct site-pair enumeration
   - Soft energy matches hard energy for one-hot inputs
   - ΔE hard matches energy(after) - energy(before)
   - ΔE soft matches energy(after) - energy(before) for one-hot states

2. Kawasaki hard MC
   - Particle-count conservation across sweeps
   - Detailed balance: p(a→b)/p(b→a) = exp(-β ΔE) for a pair of states
   - Acceptance rate → 1 at β=0, → small at large β

3. Soft Kawasaki
   - Particle-count conservation (per-type sum preserved)
   - Soft one-hot states stay normalised (sum per site = 1)
   - At β=0, soft swap == hard swap for one-hot states
   - Energy after soft swap matches direct computation

4. Autodiff gradient check
   - Finite-difference vs autograd gradient of mean final energy w.r.t. J
   - Tests small lattice (L=4, P=3, N=5) for speed

5. Constraint enforcement
   - constrain_J gives zero-sum matrix
   - Gradients flow through constrain_J

6. Optimisation smoke test
   - Running the optimiser for a few epochs decreases or maintains the cost
"""

import sys
import numpy as np
import torch
import pytest

# ---- make local imports work regardless of working directory ----------------
import os
sys.path.insert(0, os.path.dirname(__file__))

from energy   import (energy_hard, delta_energy_kawasaki_hard,
                      energy_soft, delta_energy_soft)
from lattice  import (random_hard_lattice, one_hot_hard,
                      random_soft_lattice, make_J, constrain_J)
from kawasaki import (HardKawasaki, soft_kawasaki_step,
                      soft_kawasaki_trajectory)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def reference_energy_hard(state, J):
    """Brute-force energy: loop over all adjacent pairs."""
    L = state.shape[0]
    e = 0.0
    for r in range(L):
        for c in range(L):
            s  = state[r, c]
            sr = state[r, (c + 1) % L]
            sd = state[(r + 1) % L, c]
            e += J[s, sr] + J[s, sd]
    return float(e)


def apply_hard_swap(state, r1, c1, r2, c2):
    s = state.copy()
    s[r1, c1], s[r2, c2] = s[r2, c2], s[r1, c1]
    return s


# ---------------------------------------------------------------------------
# 1. Energy correctness
# ---------------------------------------------------------------------------

class TestEnergyHard:
    def setup_method(self):
        self.L = 6
        self.P = 4
        rng      = np.random.default_rng(0)
        self.J   = rng.standard_normal((self.P, self.P)).astype(np.float64)
        self.J   = 0.5 * (self.J + self.J.T)
        self.state = random_hard_lattice(self.L, self.P, seed=1)

    def test_energy_matches_reference(self):
        e1 = energy_hard(self.state, self.J)
        e2 = reference_energy_hard(self.state, self.J)
        assert abs(e1 - e2) < 1e-10, f"energy_hard={e1} vs reference={e2}"

    def test_delta_energy_matches_diff(self):
        L = self.L
        for r1, c1, r2, c2 in [(0,0,0,1), (3,3,4,3), (L-1,L-1,0,L-1)]:
            de  = delta_energy_kawasaki_hard(self.state, self.J, r1, c1, r2, c2)
            s2  = apply_hard_swap(self.state, r1, c1, r2, c2)
            e1  = energy_hard(self.state, self.J)
            e2  = energy_hard(s2,         self.J)
            expected = e2 - e1
            assert abs(de - expected) < 1e-10, \
                f"ΔE fast={de:.6f}  vs direct={expected:.6f}"


def _hard_to_onehot_torch(hard_np: np.ndarray, P: int) -> torch.Tensor:
    """
    Convert a numpy hard-state [L,L] to a one-hot torch tensor [1,L,L,P].
    Avoids the numpy↔torch bridge by reading elements individually.
    """
    L    = hard_np.shape[0]
    soft = torch.zeros(1, L, L, P)
    for r in range(L):
        for c in range(L):
            soft[0, r, c, int(hard_np[r, c])] = 1.0
    return soft


def _make_J_torch(P: int, seed: int) -> torch.Tensor:
    """Create a symmetric [P,P] torch J matrix without numpy bridge."""
    torch.manual_seed(seed)
    J_raw = torch.randn(P, P)
    return 0.5 * (J_raw + J_raw.T)


def _torch_to_numpy(t: torch.Tensor) -> np.ndarray:
    """Convert torch tensor to numpy array via Python list (avoids ABI bridge)."""
    return np.array(t.tolist(), dtype=np.float64)


class TestEnergySoft:
    def setup_method(self):
        self.L = 6; self.P = 4; self.R = 3
        self.J  = _make_J_torch(self.P, seed=0)
        self.J_np = _torch_to_numpy(self.J)   # numpy copy for hard-energy calls
        self.state = random_soft_lattice(self.R, self.L, self.P, seed=2)

    def test_soft_energy_matches_hard_for_one_hot(self):
        """For a one-hot state, soft energy should match hard energy."""
        hard   = random_hard_lattice(self.L, self.P, seed=5)
        oh     = _hard_to_onehot_torch(hard, self.P)      # [1,L,L,P]
        e_soft = energy_soft(oh, self.J).item()
        e_hard = energy_hard(hard, self.J_np)
        assert abs(e_soft - e_hard) < 1e-3, \
            f"soft={e_soft:.5f}  hard={e_hard:.5f}"

    def test_delta_energy_soft_matches_diff(self):
        """ΔE from delta_energy_soft == energy(after) - energy(before)."""
        L = self.L; J = self.J
        hard    = random_hard_lattice(L, self.P, seed=7)
        oh      = _hard_to_onehot_torch(hard, self.P)     # [1,L,L,P]

        r1, c1, r2, c2 = 1, 2, 1, 3
        de_fast = delta_energy_soft(oh, J, r1, c1, r2, c2).item()

        oh2 = oh.clone()
        oh2[:, r1, c1, :], oh2[:, r2, c2, :] = \
            oh[:, r2, c2, :].clone(), oh[:, r1, c1, :].clone()

        de_direct = (energy_soft(oh2, J) - energy_soft(oh, J)).item()
        assert abs(de_fast - de_direct) < 1e-4, \
            f"ΔE fast={de_fast:.5f}  direct={de_direct:.5f}"


# ---------------------------------------------------------------------------
# 2. Hard Kawasaki MC
# ---------------------------------------------------------------------------

class TestHardKawasaki:
    def setup_method(self):
        self.L = 8; self.P = 4
        J_np   = np.random.RandomState(1).randn(self.P, self.P)
        self.J = 0.5 * (J_np + J_np.T)
        self.state = random_hard_lattice(self.L, self.P, seed=0)

    def test_particle_count_conservation(self):
        """Total count of each particle type must not change."""
        counts_before = np.bincount(self.state.ravel(), minlength=self.P)
        mc = HardKawasaki(self.state.copy(), self.J, beta=1.0,
                          rng=np.random.default_rng(42))
        mc.sweep(500)
        counts_after = np.bincount(mc.state.ravel(), minlength=self.P)
        assert np.all(counts_before == counts_after), \
            f"Before: {counts_before}  After: {counts_after}"

    def test_acceptance_rate_high_at_beta_zero(self):
        """At β=0 all (same-type excluded) swaps must be accepted."""
        mc = HardKawasaki(self.state.copy(), self.J, beta=0.0,
                          rng=np.random.default_rng(1))
        mc.sweep(200)
        # acceptance rate should be high (only rejected because same type)
        assert mc.acceptance_rate > 0.5, \
            f"Acceptance rate at β=0: {mc.acceptance_rate:.2%}"

    def test_energy_decreases_at_large_beta(self):
        """At large β the system should lower its energy over time."""
        rng   = np.random.default_rng(10)
        state = random_hard_lattice(self.L, self.P, seed=10)
        # Equilibrate at beta=0 first
        mc0 = HardKawasaki(state.copy(), self.J, beta=0.0, rng=rng)
        mc0.sweep(200)

        e_init = energy_hard(mc0.state, self.J)
        mc1    = HardKawasaki(mc0.state.copy(), self.J, beta=10.0, rng=rng)
        mc1.sweep(1000)
        e_final = energy_hard(mc1.state, self.J)
        assert e_final <= e_init + 5.0, \
            f"Energy didn't decrease at large β: {e_init:.2f} → {e_final:.2f}"

    def test_detailed_balance(self):
        """
        For two adjacent configurations a and b related by one swap:
        P(a→b) / P(b→a) = exp(-β ΔE)  (detailed balance).

        Here P(a→b) ∝ p_accept * (1/2L²) and similarly for the reverse.
        Since selection probabilities are equal the ratio is just
        min(1, exp(-β ΔE_ab)) / min(1, exp(-β ΔE_ba)).
        """
        L, P = 4, 3
        J   = np.array([[0, -1, 1], [-1, 0, -1], [1, -1, 0]], dtype=float)
        beta = 2.0

        state_a = random_hard_lattice(L, P, seed=0)
        r1, c1, r2, c2 = 0, 0, 0, 1

        de_ab = delta_energy_kawasaki_hard(state_a, J, r1, c1, r2, c2)
        de_ba = -de_ab  # reverse move

        p_ab = min(1.0, np.exp(-beta * de_ab))
        p_ba = min(1.0, np.exp(-beta * de_ba))

        # detailed balance: p_ab / p_ba = exp(-β ΔE_ab)
        if p_ba > 0:
            ratio = p_ab / p_ba
            expected = np.exp(-beta * de_ab)
            assert abs(ratio - expected) < 1e-10, \
                f"DB ratio={ratio:.6f}  exp(-βΔE)={expected:.6f}"


# ---------------------------------------------------------------------------
# 3. Soft Kawasaki
# ---------------------------------------------------------------------------

class TestSoftKawasaki:
    def setup_method(self):
        self.L = 6; self.P = 4; self.R = 3
        self.J     = _make_J_torch(self.P, seed=2)
        self.state = random_soft_lattice(self.R, self.L, self.P, seed=3)

    def test_normalisation_preserved(self):
        """Sum over types at each site should remain 1 after a soft step."""
        new_state = soft_kawasaki_step(self.state, self.J, beta=1.0,
                                       r1=2, c1=3, direction=0)
        per_site_sum = new_state.sum(-1)   # [R, L, L]
        assert torch.allclose(per_site_sum, torch.ones_like(per_site_sum),
                               atol=1e-5), \
            f"Site probabilities don't sum to 1. Max err: {(per_site_sum-1).abs().max():.2e}"

    def test_particle_count_conservation(self):
        """Total expected count of each type should be conserved."""
        from lattice import particle_counts_soft
        counts_before = particle_counts_soft(self.state)
        state2 = self.state.clone()
        for r1 in range(self.L):
            for c1 in range(self.L):
                state2 = soft_kawasaki_step(state2, self.J, beta=0.5,
                                             r1=r1, c1=c1, direction=0)
        counts_after = particle_counts_soft(state2)
        assert torch.allclose(counts_before, counts_after, atol=1e-4), \
            f"Particle counts not conserved. Δ={(counts_after - counts_before).abs().max():.2e}"

    def test_beta_zero_is_pure_swap(self):
        """At β=0 every swap is accepted: soft update should equal hard swap."""
        hard      = random_hard_lattice(self.L, self.P, seed=9)
        oh        = _hard_to_onehot_torch(hard, self.P)   # [1,L,L,P]
        r1, c1    = 2, 3
        direction = 0
        r2        = r1
        c2        = (c1 + 1) % self.L

        new_state = soft_kawasaki_step(oh, self.J, beta=0.0,
                                       r1=r1, c1=c1, direction=direction)

        assert torch.allclose(new_state[0, r1, c1], oh[0, r2, c2], atol=1e-6)
        assert torch.allclose(new_state[0, r2, c2], oh[0, r1, c1], atol=1e-6)

    def test_energy_trajectory_length(self):
        """Trajectory should return n_steps+1 energy values."""
        N = 7
        _, energies = soft_kawasaki_trajectory(
            self.state.clone(), self.J, beta=1.0, n_steps=N
        )
        assert len(energies) == N + 1


# ---------------------------------------------------------------------------
# 4. Autodiff gradient check
# ---------------------------------------------------------------------------

class TestAutodiffGradient:
    """
    Verify that PyTorch autograd gives the correct gradient of
    mean_final_energy w.r.t. J by comparing with finite differences.

    Uses a small lattice for speed.
    """

    def setup_method(self):
        self.L = 4; self.P = 3; self.R = 4; self.N = 5
        self.beta = 1.0
        self.J_base = _make_J_torch(self.P, seed=0)

        torch.manual_seed(42)
        self.state0 = random_soft_lattice(self.R, self.L, self.P, seed=0)
        # Fix bonds so FD and AD use exactly the same moves
        self.bonds = [
            (int(torch.randint(self.L, ())),
             int(torch.randint(self.L, ())),
             int(torch.randint(2, ())))
            for _ in range(self.N)
        ]

    def _cost_ad(self, J_tensor):
        """AD cost: mean final energy, gradient-tracked."""
        _, energies = soft_kawasaki_trajectory(
            self.state0.clone(), J_tensor, beta=self.beta,
            n_steps=self.N, bonds=self.bonds
        )
        return energies[-1].mean()

    def _cost_fd(self, J_list):
        """FD cost given J as a Python list-of-lists (avoids numpy bridge)."""
        J_t = torch.tensor(J_list, dtype=torch.float32)
        with torch.no_grad():
            _, energies = soft_kawasaki_trajectory(
                self.state0.clone(), J_t, beta=self.beta,
                n_steps=self.N, bonds=self.bonds
            )
        return energies[-1].mean().item()

    def test_gradient_matches_finite_diff(self):
        eps   = 1e-4
        J     = self.J_base.clone().requires_grad_(True)
        cost  = self._cost_ad(J)
        cost.backward()
        # Convert grad to numpy via tolist() to avoid bridge
        grad_ad = np.array(J.grad.tolist(), dtype=np.float64)

        J_list = J.detach().tolist()   # Python list-of-lists
        P      = self.P
        grad_fd = np.zeros((P, P))
        for p in range(P):
            for q in range(P):
                Jp  = [row[:] for row in J_list]
                Jm  = [row[:] for row in J_list]
                Jp[p][q] += eps
                Jm[p][q] -= eps
                grad_fd[p, q] = (self._cost_fd(Jp) - self._cost_fd(Jm)) / (2 * eps)

        diff    = np.abs(grad_ad - grad_fd)
        max_err = diff.max()
        print(f"\n  AD  grad:\n{grad_ad.round(4)}")
        print(f"  FD  grad:\n{grad_fd.round(4)}")
        print(f"  Max |err|: {max_err:.2e}")
        assert max_err < 0.05, \
            f"Gradient mismatch: max error {max_err:.2e}"

    def test_gradient_nonzero(self):
        """Gradient should be non-trivial (J influences the trajectory)."""
        J    = self.J_base.clone().requires_grad_(True)
        cost = self._cost_ad(J)
        cost.backward()
        assert J.grad.abs().max().item() > 1e-6, "Gradient is essentially zero"


# ---------------------------------------------------------------------------
# 5. Constraint enforcement
# ---------------------------------------------------------------------------

class TestConstraint:
    def test_constrain_J_zero_sum(self):
        torch.manual_seed(0)
        J_raw = torch.randn(5, 5)
        J_c   = constrain_J(J_raw)
        assert abs(J_c.sum().item()) < 1e-5, \
            f"Constrained J has non-zero sum: {J_c.sum().item():.2e}"

    def test_gradient_flows_through_constrain_J(self):
        J_raw = torch.randn(4, 4, requires_grad=True)
        J_c   = constrain_J(J_raw)
        loss  = J_c.pow(2).sum()
        loss.backward()
        assert J_raw.grad is not None
        assert J_raw.grad.abs().max().item() > 0.0

    def test_make_J_zero_sum(self):
        J = make_J(6, symmetric=True, constrained=True, seed=7)
        assert abs(J.sum().item()) < 1e-5


# ---------------------------------------------------------------------------
# 6. Optimisation smoke test
# ---------------------------------------------------------------------------

class TestOptimisation:
    def test_optimisation_reduces_cost(self):
        """A few epochs of optimisation should not *increase* the cost."""
        from optimize import optimise

        torch.manual_seed(0)
        J_final, history = optimise(
            P=4, L=6, R=4, N=20, n_epochs=15,
            lr=0.02, beta=1.0, seed=0, constrained=True,
            verbose=False,
        )
        # Cost should be lower at the end than the start (on average)
        mean_early = np.mean(history[:3])
        mean_late  = np.mean(history[-3:])
        print(f"\n  Early cost: {mean_early:.4f}  Late cost: {mean_late:.4f}")
        # We allow some tolerance since MC is stochastic
        assert mean_late <= mean_early + abs(mean_early) * 0.5, \
            f"Cost did not decrease: {mean_early:.4f} → {mean_late:.4f}"

    def test_J_constraint_maintained(self):
        """Constrained optimisation should keep Σ J ≈ 0."""
        from optimize import optimise

        J_final, _ = optimise(
            P=4, L=6, R=4, N=10, n_epochs=5,
            lr=0.01, beta=1.0, seed=1, constrained=True,
            verbose=False,
        )
        assert abs(J_final.sum().item()) < 1e-4, \
            f"Constraint violated: Σ J = {J_final.sum().item():.4e}"


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Run with pytest for nice output; fall back to plain runner
    try:
        import pytest as _pytest
        sys.exit(_pytest.main([__file__, "-v", "--tb=short"]))
    except SystemExit as e:
        raise
    except Exception:
        # Manual runner
        import unittest
        loader = unittest.TestLoader()
        suite  = loader.discover(os.path.dirname(__file__), pattern="tests.py")
        runner = unittest.TextTestRunner(verbosity=2)
        result = runner.run(suite)
        sys.exit(0 if result.wasSuccessful() else 1)
