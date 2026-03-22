"""
Visualisation for the Kawasaki ADMC lattice model.

Provides:
  - animate_simulation():  animated lattice + coupling matrix + energy plot
  - plot_coupling_matrix(): static heatmap of J
  - plot_energy_history():  energy vs time line plot
"""

from __future__ import annotations
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.colors import BoundaryNorm
from matplotlib import cm


def _make_colormap(P: int):
    """Return a discrete colormap with P distinct colours."""
    base  = cm.get_cmap("tab20" if P <= 20 else "hsv", P)
    cmap  = matplotlib.colors.ListedColormap([base(i) for i in range(P)])
    bounds = np.arange(-0.5, P + 0.5, 1.0)
    norm   = BoundaryNorm(bounds, cmap.N)
    return cmap, norm


def animate_simulation(
    L: int,
    P: int,
    J: np.ndarray,
    beta: float,
    n_frames: int = 200,
    steps_per_frame: int = None,
    state0: np.ndarray = None,
    n_equilibration_sweeps: int = 100,
    interval_ms: int = 80,
    title: str = "Kawasaki MC",
    save_path: str = None,
):
    """
    Run a hard Kawasaki MC simulation and display (or save) an animation
    showing:
      left  — lattice configuration (coloured by particle type)
      centre — coupling matrix J (heatmap)
      right  — energy vs MC time

    Args:
        L:                      lattice side length
        P:                      number of particle types
        J:                      [P, P] coupling matrix
        beta:                   inverse temperature (used after equilibration)
        n_frames:               number of animation frames
        steps_per_frame:        MC steps between frames (default L²)
        state0:                 initial state; random if None
        n_equilibration_sweeps: sweeps at beta=0 before starting
        interval_ms:            milliseconds between frames
        title:                  figure title
        save_path:              if given, save animation to this path (mp4/gif)
    """
    from lattice    import random_hard_lattice
    from kawasaki   import HardKawasaki, equilibrate_hard
    from energy     import energy_hard

    steps_per_frame = steps_per_frame or L * L

    # Initialise state
    if state0 is None:
        state = random_hard_lattice(L, P, seed=42)
    else:
        state = state0.copy()

    # Equilibrate at beta=0
    rng = np.random.default_rng(0)
    print(f"Equilibrating {n_equilibration_sweeps} sweeps at β=0 …")
    equilibrate_hard(state, J, beta=0.0,
                     n_sweeps=n_equilibration_sweeps,
                     rng=rng)

    mc        = HardKawasaki(state, J, beta=beta, rng=rng)
    energies  = [energy_hard(state, J)]
    times     = [0]

    cmap, norm = _make_colormap(P)

    # ---- Build figure -------------------------------------------------------
    fig = plt.figure(figsize=(14, 5))
    fig.suptitle(title, fontsize=13)

    ax_lat = fig.add_subplot(1, 3, 1)
    ax_J   = fig.add_subplot(1, 3, 2)
    ax_e   = fig.add_subplot(1, 3, 3)

    # Lattice
    im_lat = ax_lat.imshow(state, cmap=cmap, norm=norm,
                           interpolation="nearest", animated=True)
    ax_lat.set_title(f"Lattice  β={beta:.2f}")
    ax_lat.set_xlabel("x"); ax_lat.set_ylabel("y")
    plt.colorbar(im_lat, ax=ax_lat, ticks=np.arange(P),
                 label="Particle type")

    # Coupling matrix
    vmax   = np.abs(J).max() or 1.0
    im_J   = ax_J.imshow(J, cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                         interpolation="nearest")
    ax_J.set_title("Coupling matrix J")
    ax_J.set_xlabel("Type q"); ax_J.set_ylabel("Type p")
    plt.colorbar(im_J, ax=ax_J, label="J[p,q]")

    # Energy trace
    line_e, = ax_e.plot([], [], "b-", lw=1.0)
    ax_e.set_title("Energy vs MC steps")
    ax_e.set_xlabel("Step")
    ax_e.set_ylabel("E")
    ax_e.set_xlim(0, n_frames * steps_per_frame)

    text_acc = ax_e.text(0.05, 0.95, "", transform=ax_e.transAxes,
                         va="top", fontsize=9)

    plt.tight_layout()

    # ---- Animation update ---------------------------------------------------
    def update(frame):
        mc.sweep(steps_per_frame)
        e = energy_hard(mc.state, J)
        energies.append(e)
        times.append(mc.n_proposed)

        im_lat.set_data(mc.state)
        line_e.set_data(times, energies)
        ax_e.set_ylim(min(energies) * 1.05 - 1, max(energies) * 0.95 + 1)
        text_acc.set_text(f"acc={mc.acceptance_rate:.1%}")
        return im_lat, line_e, text_acc

    ani = animation.FuncAnimation(
        fig, update, frames=n_frames,
        interval=interval_ms, blit=False, repeat=False
    )

    if save_path:
        writer = "ffmpeg" if save_path.endswith(".mp4") else "pillow"
        ani.save(save_path, writer=writer, fps=1000 // interval_ms)
        print(f"Animation saved to {save_path}")
    else:
        plt.show()

    return energies


def plot_coupling_matrix(J: np.ndarray, title: str = "Coupling matrix J",
                         ax=None):
    """Static heatmap of J."""
    show = ax is None
    if ax is None:
        fig, ax = plt.subplots(figsize=(5, 4))
    vmax = np.abs(J).max() or 1.0
    im   = ax.imshow(J, cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                     interpolation="nearest")
    ax.set_title(title)
    ax.set_xlabel("Type q"); ax.set_ylabel("Type p")
    plt.colorbar(im, ax=ax, label="J[p,q]")
    if show:
        plt.tight_layout(); plt.show()


def plot_energy_history(energies: list, beta: float = None,
                        title: str = None, ax=None):
    """Line plot of energy over time."""
    show = ax is None
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(energies, lw=1.0)
    ax.set_xlabel("Step"); ax.set_ylabel("E")
    t = title or ("Energy history" + (f"  β={beta:.2f}" if beta else ""))
    ax.set_title(t)
    ax.grid(True, alpha=0.3)
    if show:
        plt.tight_layout(); plt.show()


def plot_optimization_history(
    cost_history: list,
    J_init: np.ndarray,
    J_final: np.ndarray,
    title: str = "Optimization progress",
):
    """Three-panel plot: cost curve, initial J, final J."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    fig.suptitle(title)

    axes[0].plot(cost_history, "o-", markersize=3)
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Mean energy (cost)")
    axes[0].set_title("Cost vs epoch"); axes[0].grid(True, alpha=0.3)

    plot_coupling_matrix(J_init,  "Initial J",  ax=axes[1])
    plot_coupling_matrix(J_final, "Optimised J", ax=axes[2])

    plt.tight_layout()
    plt.show()
