#!/usr/bin/env python3
"""
Kawasaki ADMC — command-line interface.

Modes
-----
  simulate   Run a hard Kawasaki MC simulation and display an animation.
  optimise   Optimise J to minimise mean final energy using autodiff.
  check-grad Verify autodiff gradient against finite differences.

Examples
--------
  # Visualise equilibration on a 10×10 lattice with 10 particle types
  python3 main.py simulate --L 10 --P 10 --beta 1.0 --frames 300

  # Optimise J for 50 epochs
  python3 main.py optimise --L 10 --P 10 --R 10 --N 50 --epochs 50

  # Verify autodiff gradient
  python3 main.py check-grad --L 6 --P 4 --N 10
"""

import argparse
import sys
import numpy as np
import torch


def _t2np(t: torch.Tensor) -> np.ndarray:
    """
    Convert a torch tensor to a numpy array without using the torch↔numpy
    C-extension bridge (which is broken when numpy >= 2.0 is paired with
    torch <= 2.2).  Routes through Python lists instead.
    """
    return np.array(t.detach().tolist(), dtype=np.float64)


def cmd_simulate(args):
    from lattice    import make_J
    from visualize  import animate_simulation

    J = make_J(args.P, symmetric=True, constrained=True, seed=args.seed)
    J_np = _t2np(J)
    print(f"Coupling matrix J  (sum={J.sum().item():.4f}):")
    print(J_np.round(3))

    animate_simulation(
        L=args.L,
        P=args.P,
        J=J_np,
        beta=args.beta,
        n_frames=args.frames,
        steps_per_frame=args.steps_per_frame or args.L ** 2,
        n_equilibration_sweeps=args.eq_sweeps,
        interval_ms=args.interval,
        title=f"Kawasaki MC  L={args.L}  P={args.P}  β={args.beta}",
        save_path=args.save,
    )


def cmd_optimise(args):
    from lattice   import make_J
    from optimize  import optimise
    from visualize import plot_optimization_history

    print(f"\n{'='*60}")
    print(f"Kawasaki ADMC optimisation")
    print(f"  L={args.L}  P={args.P}  R={args.R}  N={args.N}")
    print(f"  epochs={args.epochs}  lr={args.lr}  beta={args.beta}")
    print(f"  constrained={not args.no_constraint}")
    print(f"{'='*60}\n")

    J_init    = make_J(args.P, symmetric=True, constrained=True, seed=args.seed)
    J_init_np = _t2np(J_init)
    print("Initial J:")
    print(J_init_np.round(3))

    J_opt, history = optimise(
        P=args.P,
        L=args.L,
        R=args.R,
        N=args.N,
        n_epochs=args.epochs,
        lr=args.lr,
        beta=args.beta,
        seed=args.seed,
        constrained=not args.no_constraint,
        J_init=J_init,
        verbose=True,
    )

    J_opt_np = _t2np(J_opt)
    print(f"\nOptimised J (sum={J_opt.sum().item():.4f}):")
    print(J_opt_np.round(3))
    print(f"\nInitial cost:  {history[0]:+.4f}")
    print(f"Final cost:    {history[-1]:+.4f}")
    print(f"Improvement:   {history[0] - history[-1]:+.4f}")

    if not args.no_plot:
        plot_optimization_history(
            history,
            J_init_np,
            J_opt_np,
            title=f"Kawasaki ADMC  L={args.L}  P={args.P}  R={args.R}  N={args.N}",
        )


def cmd_check_grad(args):
    from lattice   import random_soft_lattice, make_J, constrain_J
    from kawasaki  import soft_kawasaki_trajectory
    from optimize  import finite_diff_gradient

    torch.manual_seed(args.seed)
    L, P, R, N = args.L, args.P, args.R, args.N

    print(f"\n{'='*60}")
    print(f"Gradient check  L={L}  P={P}  R={R}  N={N}")
    print(f"{'='*60}")

    J_raw = make_J(P, symmetric=True, constrained=False, seed=args.seed)
    J_raw.requires_grad_(True)
    J_eff = constrain_J(J_raw)

    # Fixed bonds and initial state
    bonds = [(int(torch.randint(L, ())), int(torch.randint(L, ())),
              int(torch.randint(2, ()))) for _ in range(N)]

    state0 = random_soft_lattice(R, L, P, seed=args.seed)

    # Autodiff gradient
    _, energies = soft_kawasaki_trajectory(
        state0.clone(), J_eff, beta=args.beta, n_steps=N, bonds=bonds
    )
    cost = energies[-1].mean()
    cost.backward()

    # The grad w.r.t. J_eff = constrain_J(J_raw); use chain rule
    # d(cost)/d(J_eff) = J_raw.grad (since constrain_J is linear with Jac≈I)
    grad_ad = _t2np(J_raw.grad.clone())

    # Finite-difference gradient (on J_eff directly)
    print("Computing finite-difference gradient …")
    with torch.no_grad():
        J_eff_fixed = constrain_J(J_raw.detach())
    grad_fd = finite_diff_gradient(
        state0.clone(), J_eff_fixed, beta=args.beta, N=N, bonds=bonds,
        eps=args.eps
    )

    # Compare
    diff      = np.abs(grad_ad - grad_fd)
    rel_err   = diff / (np.abs(grad_fd) + 1e-8)

    print(f"\nAutodiff gradient:\n{grad_ad.round(4)}")
    print(f"\nFinite-diff gradient:\n{grad_fd.round(4)}")
    print(f"\nAbsolute error:\n{diff.round(5)}")
    print(f"\nMean absolute error: {diff.mean():.6f}")
    print(f"Max  absolute error: {diff.max():.6f}")
    print(f"Mean relative error: {rel_err.mean():.4%}")

    tol = args.tol
    if diff.max() < tol:
        print(f"\n✓ PASS  (max error {diff.max():.2e} < tol {tol:.2e})")
    else:
        print(f"\n✗ FAIL  (max error {diff.max():.2e} ≥ tol {tol:.2e})")
        sys.exit(1)


def build_parser():
    parser = argparse.ArgumentParser(
        description="Kawasaki ADMC: autodiff-optimised lattice MC",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command")

    # ---- simulate -----------------------------------------------------------
    sp = sub.add_parser("simulate", help="Run and animate hard MC simulation")
    sp.add_argument("--L",      type=int,   default=10)
    sp.add_argument("--P",      type=int,   default=10)
    sp.add_argument("--beta",   type=float, default=1.0)
    sp.add_argument("--frames", type=int,   default=200)
    sp.add_argument("--steps-per-frame", dest="steps_per_frame",
                    type=int, default=None)
    sp.add_argument("--eq-sweeps", dest="eq_sweeps", type=int, default=100)
    sp.add_argument("--interval", type=int, default=80,
                    help="ms between frames")
    sp.add_argument("--seed",   type=int,   default=42)
    sp.add_argument("--save",   type=str,   default=None,
                    help="Save animation to file (.mp4 or .gif)")

    # ---- optimise -----------------------------------------------------------
    op = sub.add_parser("optimise", help="Optimise J via autodiff")
    op.add_argument("--L",       type=int,   default=10)
    op.add_argument("--P",       type=int,   default=10)
    op.add_argument("--R",       type=int,   default=10,
                    help="Number of parallel replicas")
    op.add_argument("--N",       type=int,   default=50,
                    help="MC steps per epoch")
    op.add_argument("--epochs",  type=int,   default=100)
    op.add_argument("--lr",      type=float, default=0.01)
    op.add_argument("--beta",    type=float, default=1.0)
    op.add_argument("--seed",    type=int,   default=0)
    op.add_argument("--no-constraint", action="store_true",
                    help="Disable zero-sum constraint on J")
    op.add_argument("--no-plot", action="store_true",
                    help="Skip optimisation plot")

    # ---- check-grad ---------------------------------------------------------
    cp = sub.add_parser("check-grad",
                        help="Check autodiff gradient against finite diff")
    cp.add_argument("--L",    type=int,   default=6)
    cp.add_argument("--P",    type=int,   default=4)
    cp.add_argument("--R",    type=int,   default=4)
    cp.add_argument("--N",    type=int,   default=10)
    cp.add_argument("--beta", type=float, default=1.0)
    cp.add_argument("--seed", type=int,   default=0)
    cp.add_argument("--eps",  type=float, default=1e-4,
                    help="Finite-difference step size")
    cp.add_argument("--tol",  type=float, default=1e-2,
                    help="Max allowed gradient error")

    return parser


def main():
    parser = build_parser()
    args   = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(0)

    dispatch = {
        "simulate":   cmd_simulate,
        "optimise":   cmd_optimise,
        "check-grad": cmd_check_grad,
    }
    dispatch[args.command](args)


if __name__ == "__main__":
    main()
