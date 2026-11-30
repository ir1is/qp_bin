"""Measure the response to a prescribed, real pairing step in clean BdG."""

import argparse
import math
from pathlib import Path
import sys

# The repository keeps the shared solver in the preceding example.
script_dir = Path(__file__).resolve().parent
solver_dir = script_dir.parent / "03_gap_fss"
if not (script_dir / "clean_gap_fss.py").is_file() and (solver_dir / "clean_gap_fss.py").is_file():
    sys.path.insert(0, str(solver_dir))

from clean_gap_fss import bdg_eigenpairs, momentum_energies, normal_matrix
import numpy as np


def lowest_levels(energies, tolerance, count=5):
    """List the first distinct positive levels and their multiplicities."""
    levels = []
    start = 0
    while start < len(energies) and len(levels) < count:
        energy = energies[start]
        stop = int(np.searchsorted(energies, energy + tolerance, side="right"))
        levels.append((float(energy), stop - start))
        start = stop
    return levels


def measure_response(delta_x):
    L = len(delta_x)
    # The original script indexes sites as i = x + L*y.
    delta_i = np.tile(delta_x, L)
    E, u, v = bdg_eigenpairs(normal_matrix(L), delta_i)
    tolerance = 1e-10 * max(1.0, float(np.max(np.abs(E))))
    positive = E > 0
    if (not np.isfinite(E).all() or positive.sum() != L**2
            or np.max(np.abs(E + E[::-1])) > tolerance):
        raise RuntimeError("The spectrum failed the particle-hole symmetry check.")

    # T=0 pair amplitude from the positive BdG branch. No gap update.
    F_i = np.sum(u[:, positive] * v[:, positive].conj(), axis=1).real
    F_x = F_i.reshape(L, L).mean(axis=0)

    # Compare with a uniform lattice at each of the prescribed amplitudes.
    xi_q = momentum_energies(L)
    F_hom = {d: np.mean(d / (2 * np.hypot(xi_q, d))) for d in np.unique(delta_x)}
    F_ref_x = np.array([F_hom[d] for d in delta_x])

    # Average over the full lowest positive-energy eigenspace.
    levels = lowest_levels(E[positive], tolerance)
    _, g = levels[0]
    lowest = np.flatnonzero(positive)[:g]
    weight_i = np.sum(np.abs(u[:, lowest])**2 + np.abs(v[:, lowest])**2, axis=1) / g
    weight_x = weight_i.reshape(L, L).sum(axis=0)
    if not np.isclose(weight_x.sum(), 1.0, rtol=0.0, atol=1e-10):
        raise RuntimeError("The lowest eigenspace weight is not normalized.")

    return F_x, F_ref_x, weight_x, levels


def save_plot(delta_x, pair_change, weight_x, lowest_level, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    L = len(delta_x)
    x = np.arange(L)
    E_min, g = lowest_level
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 4.0), sharex=True,
                             constrained_layout=True)
    field, pair, weight = axes
    field.step(x, delta_x, where="mid", color="#245c8a", lw=2)
    field.scatter(x, delta_x, s=15, color="#245c8a")
    field.set(title="Prescribed pairing field", ylabel=r"$\Delta_{\mathrm{in}}(x)/t$",
              ylim=(0, 1.12 * delta_x.max()))
    field.set_yticks(np.unique(np.r_[0, delta_x]))

    pair.axhline(0, color="0.45", linestyle=":", lw=1.1)
    pair.plot(x, pair_change, "-o", ms=3.5, lw=1.5, color="#25786b")
    pair.set(title="Pair correlations", ylabel=r"$F(x)-F_{\mathrm{hom}}(x)$")
    pair.yaxis.set_major_locator(MaxNLocator(nbins=5))

    weight.bar(x, 100 * weight_x, width=0.76, color="#bb632e")
    weight.set(title=fr"Lowest modes: $E/t={E_min:.6f}$, $g={g}$",
               ylabel="Weight per column (%)")

    for ax in axes:
        ax.set(xlabel=r"Lattice column $x$", xlim=(-0.5, L - 0.5))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        ax.axvline(L / 2 - 0.5, color="0.55", linestyle="--", lw=0.9)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.22)
    fig.suptitle(fr"Prescribed inhomogeneous $\Delta_i$ | $L={L}$", fontsize=14)
    with output.open("xb") as f:
        fig.savefig(f, format="png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--L", type=int, default=16)
    parser.add_argument("--delta-left", type=float, default=0.8)
    parser.add_argument("--delta-right", type=float, default=0.4)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    L = args.L
    if L < 4 or L % 2:
        parser.error("L must be even and at least 4.")
    if not all(math.isfinite(d) and d > 0 for d in (args.delta_left, args.delta_right)):
        parser.error("Both pairing amplitudes must be finite and positive.")
    output = args.output or Path(f"pairing_step_response_L{L}.png")
    if output.suffix.lower() != ".png":
        parser.error("--output must end in .png.")
    if output.exists():
        parser.error(f"{output} already exists. Choose a new name with --output.")

    delta_x = np.where(np.arange(L) < L // 2, args.delta_left, args.delta_right)
    F_x, F_ref_x, weight_x, levels = measure_response(delta_x)
    try:
        save_plot(delta_x, F_x - F_ref_x, weight_x, levels[0], output)
    except FileExistsError as error:
        parser.error(str(error))

    print(f"L={L} | input Delta/t: left={args.delta_left:g}, right={args.delta_right:g}")
    for x in (L // 2 - 1, L // 2):
        print(f"x={x} | F={F_x[x]:.6f}, uniform reference={F_ref_x[x]:.6f}")
    print("Lowest distinct positive E/t (multiplicity):")
    print("  " + ", ".join(f"{energy:.8f} ({g})" for energy, g in levels))
    if args.delta_left != args.delta_right:
        weak_weight = weight_x[delta_x == delta_x.min()].sum()
        print(f"Lowest-mode weight on the smaller-Delta half: {100 * weak_weight:.2f}%")
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
