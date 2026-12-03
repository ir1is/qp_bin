#!/usr/bin/env python3
"""Compare self-consistent pairing with and without an onsite AA potential along x.

Square lattice, periodic boundaries, t=1, mu=0, T=0, uniform attraction U.
"""

import argparse
import math
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
SOLVER_DIR = HERE.parent / "03_gap_fss"
if not (HERE / "clean_gap_fss.py").is_file():
    if not (SOLVER_DIR / "clean_gap_fss.py").is_file():
        raise SystemExit(
            "Place this script beside clean_gap_fss.py or in a sibling folder "
            "of 03_gap_fss."
        )
    sys.path.insert(0, str(SOLVER_DIR))

# Import the shared solver first so its BLAS thread setting takes effect.
from clean_gap_fss import finite_bcs_gap, normal_matrix, solve_gap
import numpy as np


def fibonacci_numerator(L):
    previous, current = 1, 2
    while current < L:
        previous, current = current, previous + current
    if L < 5 or L != current:
        raise ValueError("Choose a Fibonacci L of at least 5: 5, 8, 13, 21, 34, ...")
    return previous


def compare_pairing(L, U, V, phi):
    numerator = fibonacci_numerator(L)
    beta = numerator / L
    x = np.arange(L)
    W_x = -V * np.cos(2 * np.pi * beta * x + phi)

    try:
        bcs_gap = finite_bcs_gap(L, U)
    except ValueError as error:
        raise ValueError(
            "Could not find a positive gap in the clean finite-lattice BCS "
            "control. Try increasing --U or using an even Fibonacci L."
        ) from error

    # Solve V=0 in real space and check every site against the finite-k result.
    h_clean = normal_matrix(L)
    delta_clean, _, _, _, history_clean = solve_gap(h_clean, U)
    clean_error = float(np.max(np.abs(delta_clean - bcs_gap)))
    if clean_error > 2e-8 + 2e-6 * bcs_gap:
        raise RuntimeError(f"V=0 control disagrees with finite BCS: {clean_error:.3e} t.")

    if V == 0:
        delta, history = delta_clean, history_clean
    else:
        h = h_clean.copy(order="F")
        # i = x + L*y: each y row receives the same W(x).
        h[np.diag_indices_from(h)] += np.tile(W_x, L)
        delta, _, _, _, history = solve_gap(h, U)

    # The solver updates all L^2 sites. Average over y only for presentation.
    delta_x = np.abs(delta.reshape(L, L)).mean(axis=0)
    return numerator, W_x, delta_x, float(delta_clean.mean()), clean_error, history


def save_plot(output, W_x, delta_x, clean_gap, numerator, U, V, phi):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    L = W_x.size
    x = np.arange(L)
    fig, (ax_W, ax_delta) = plt.subplots(
        2, 1, sharex=True, figsize=(8, 5.4), layout="constrained"
    )
    fig.suptitle(
        "Quasiperiodic onsite potential along $x$\n"
        rf"$L={L},\ \beta_L={numerator}/{L},\ U/t={U:g},\ V/t={V:g},\ "
        rf"\phi={phi:g},\ \mu=T=0$",
        fontsize=13,
    )
    ax_W.axhline(0, color="0.64", lw=0.8)
    ax_W.plot(x, W_x, "-o", color="#315F8D", lw=1.6, ms=4)
    ax_W.set_ylabel(r"$W(x)/t$")

    if V != 0:
        ax_delta.axhline(clean_gap, color="#565E69", ls="--", lw=1.4,
                         label=r"Clean control ($V=0$)")
    ax_delta.plot(x, delta_x, "-o", color="#17795F", lw=1.8, ms=4,
                  label="Self-consistent field")
    ax_delta.set(xlabel=r"Lattice column $x$", ylabel=r"$\overline{|\Delta|}_y/t$",
                 xlim=(-0.4, L - 0.6))
    if L <= 16:
        ax_delta.set_xticks(x)
    else:
        ax_delta.xaxis.set_major_locator(MaxNLocator(nbins=11, integer=True))
    for axis in (ax_W, ax_delta):
        axis.set_axisbelow(True)
        axis.grid(axis="y", alpha=0.22)
    if V != 0:
        ax_delta.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1),
                        ncol=2)

    with output.open("xb") as target:
        fig.savefig(target, format="png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--L", type=int, default=13, help="Fibonacci side length.")
    parser.add_argument("--U", type=float, default=3.0, help="Uniform U/t (>0).")
    parser.add_argument("--V", type=float, default=2.0, help="Potential amplitude V/t (>=0).")
    parser.add_argument("--phi", type=float, default=0.0, help="Phase in radians.")
    parser.add_argument("--output", type=Path, help="Path to a new PNG.")
    args = parser.parse_args()
    L, U, V, phi = args.L, args.U, args.V, args.phi

    if not (all(map(math.isfinite, (U, V, phi))) and U > 0 and V >= 0):
        parser.error("Use finite U > 0, V >= 0 and phi.")
    output = args.output or Path(f"quasiperiodic_pairing_L{L}_V{V:g}.png")
    if output.suffix.lower() != ".png" or output.exists():
        parser.error("Choose a new .png path with --output.")

    try:
        numerator, W_x, delta_x, clean_gap, clean_error, history = compare_pairing(L, U, V, phi)
        save_plot(output, W_x, delta_x, clean_gap, numerator, U, V, phi)
    except (ValueError, RuntimeError, OSError) as error:
        parser.error(str(error))

    print(f"L={L} | beta={numerator}/{L} | U/t={U:g}, V/t={V:g}, phi={phi:g} rad | mu=T=0")
    print(f"V=0 control: Delta/t={clean_gap:.8f} | max error vs finite BCS: {clean_error:.2e}")
    if V != 0:
        print(f"V/t={V:g} | |Delta|/t over columns: mean={delta_x.mean():.6f}, "
              f"min={delta_x.min():.6f}, max={delta_x.max():.6f}")
    print(f"Converged in {len(history)} iterations | max gap residual/t: {history[-1]:.2e}")
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
