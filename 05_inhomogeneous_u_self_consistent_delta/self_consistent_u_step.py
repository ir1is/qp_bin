#!/usr/bin/env python3
"""Solve and log self-consistent pairing at an attraction step (T=mu=0, t=1)."""

import argparse
import json
from math import isqrt
from pathlib import Path
import sys

# The repository keeps the shared solver in the preceding example.
script_dir = Path(__file__).resolve().parent
solver_dir = script_dir.parent / "03_gap_fss"
if not (script_dir / "clean_gap_fss.py").is_file() and (solver_dir / "clean_gap_fss.py").is_file():
    sys.path.insert(0, str(solver_dir))

from clean_gap_fss import bdg_eigenpairs, finite_bcs_gap, gap_rhs, normal_matrix
import numpy as np


SEED_DELTA = 0.2
MIX, ATOL, RTOL = 0.8, 1e-10, 1e-9
MAX_ITERATIONS = 500


def iteration_record(step, delta, pair_amplitude, rhs, next_delta, residual, tolerance, min_energy):
    L = isqrt(delta.size)
    fields = {
        "delta_in_over_t": delta,
        "pair_amplitude": pair_amplitude,
        "delta_rhs_over_t": rhs,
        "delta_next_over_t": next_delta,
    }
    # Save column means at the interface so the two sides are easy to compare.
    interface = {
        side: {
            "x": x,
            **{name: None if values is None else float(values[x::L].mean())
               for name, values in fields.items()},
        }
        for side, x in (("left", L // 2 - 1), ("right", L // 2))
    }
    return {
        "iteration": step,
        "converged": residual <= tolerance,
        "residual_max_over_t": residual,
        "tolerance_over_t": tolerance,
        "min_positive_energy_over_t": min_energy,
        "interface_columns": interface,
        "sites": {name: None if values is None else values.tolist()
                  for name, values in fields.items()},
    }


def initial_field(n, kind="uniform", seed=17):
    """Draw one real value per site without using the interaction or site coordinates."""
    if kind == "uniform":
        return np.full(n, SEED_DELTA)
    if kind not in {"positive", "signed"}:
        raise ValueError(f"Unknown initial field: {kind}")
    stream = np.random.SeedSequence(seed, spawn_key=(0 if kind == "positive" else 1,))
    rng = np.random.Generator(np.random.PCG64(stream))
    if kind == "positive":
        return rng.uniform(0.02, 0.38, size=n)  # E[Delta/t]=0.2
    return rng.uniform(-0.4, 0.4, size=n)       # E[|Delta|/t]=0.2


def solve_pairing(h, u_site, *, initial=None, mix=MIX, history=None):
    """Solve Delta_i = U_i F_i at every site in the real pairing channel."""
    if initial is not None and np.iscomplexobj(initial):
        raise ValueError("This solver iterates real fields only.")
    delta = initial_field(u_site.size) if initial is None else np.array(initial, dtype=float, copy=True)
    if delta.shape != (u_site.size,) or not np.isfinite(delta).all() or not 0 < mix <= 1:
        raise ValueError("Initial field must be finite with one value per site; require 0 < mix <= 1.")

    for step in range(1, MAX_ITERATIONS + 1):
        energy, u, v = bdg_eigenpairs(h, delta)
        positive = energy > 0
        if positive.sum() != u_site.size or np.any(energy == 0):
            raise RuntimeError("Expected two gapped BdG branches at this seed and U.")

        # Particle-hole partners contribute equally to the signed gap sum.
        pair_amplitude = np.sum(u[:, positive] * v[:, positive], axis=1)
        rhs = u_site * pair_amplitude
        residual = float(np.max(np.abs(rhs - delta)))
        tolerance = float(ATOL + RTOL * np.max(np.abs(delta)))
        converged = residual <= tolerance
        next_delta = None if converged else (1 - mix) * delta + mix * rhs
        if history is not None:
            history.append(iteration_record(step, delta, pair_amplitude, rhs,
                                            next_delta, residual, tolerance,
                                            float(energy[positive].min())))

        if converged:
            ph_error = float(np.max(np.abs(energy + energy[::-1])))
            signed_rhs = u_site * gap_rhs(energy, u, v, 1.0)
            rhs_error = float(np.max(np.abs(rhs - signed_rhs)))
            if max(ph_error, rhs_error) > 1e-9:
                raise RuntimeError("Particle-hole or signed gap-sum check failed.")
            return delta, step, residual, ph_error, rhs_error

        delta = next_delta

    raise RuntimeError(f"No convergence in {MAX_ITERATIONS} iterations; residual={residual:.3e}.")


def save_plot(u_x, delta_x, reference, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    L = u_x.size
    x = np.arange(L)
    split = L / 2 - 0.5
    fig, (ax_u, ax_delta) = plt.subplots(
        1, 2, figsize=(10, 4.1), sharex=True, layout="constrained",
        gridspec_kw={"width_ratios": [1, 1.35]},
    )
    fig.suptitle(fr"Prescribed inhomogeneous $U_i$ | Self-consistent $\Delta_i$ | $L={L}$", fontsize=15)
    ax_u.step(x, u_x, where="mid", marker="o", ms=4, color="#2F698E", lw=1.8)
    ax_u.set(title="Local attraction", ylabel=r"$U(x)/t$",
             yticks=np.unique(u_x), ylim=(0, 1.17 * u_x.max()))

    ax_delta.hlines(reference, [-0.5, split], [split, L - 0.5],
                    colors="#515863", linestyles="--", linewidths=1.2,
                    label=fr"Homogeneous BCS ($L={L}$)")
    ax_delta.plot(x, delta_x, "-o", color="#187A63", lw=1.8, ms=5,
                  label="Self-consistent BdG")
    pad = 0.13 * max(np.ptp(np.r_[delta_x, reference]), np.max(delta_x) / 4)
    low = min(delta_x.min(), min(reference))
    ax_delta.set(title="Pairing field", ylabel=r"$\overline{\Delta}(x)/t$",
                 ylim=((low-pad if low < 0 else max(0, low-pad)),
                       max(delta_x.max(), max(reference)) + pad))
    ax_delta.legend(frameon=False, loc="center right", fontsize=9)

    for ax in (ax_u, ax_delta):
        ax.axvline(split, color="#B7BEC7", ls=":", lw=1)
        ax.set(xlabel="Lattice column $x$", xlim=(-0.5, L - 0.5))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=8, integer=True))
        ax.grid(axis="y", color="#CFD5DB", alpha=0.65)
        ax.set_axisbelow(True)

    with output.open("xb") as target:
        fig.savefig(target, format="png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--L", type=int, default=16)
    parser.add_argument("--u-left", type=float, default=3.0, help="Left U/t.")
    parser.add_argument("--u-right", type=float, default=2.0, help="Right U/t.")
    parser.add_argument("--initial", choices=("uniform", "positive", "signed"), default="uniform")
    parser.add_argument("--rng-seed", type=int, default=17, help="PCG64 seed for site-independent draws.")
    parser.add_argument("--mix", type=float, default=MIX, help="Fraction of the new RHS used in each update.")
    parser.add_argument("--print-f", action="store_true", help="Print column means of F, their finite-L BCS reference and difference.")
    parser.add_argument("--output", type=Path, help="PNG path; iteration JSON uses the same stem.")
    args = parser.parse_args()
    L = args.L

    if L < 4 or L % 2:
        parser.error("--L must be even and at least 4.")
    if not all(np.isfinite(u) and u > 0 for u in (args.u_left, args.u_right)):
        parser.error("Both U/t values must be finite and positive.")
    if args.rng_seed < 0 or not 0 < args.mix <= 1:
        parser.error("Require a nonnegative RNG seed and 0 < --mix <= 1.")
    output = args.output or Path(f"self_consistent_u_step_L{L}.png")
    history_path = output.with_name(f"{output.stem}_iterations.json")
    if output.suffix.lower() != ".png" or output.exists() or history_path.exists():
        parser.error("Choose a new .png path with --output. Existing PNG and JSON files are kept.")

    u_x = np.where(np.arange(L) < L // 2, args.u_left, args.u_right)
    u_site = np.tile(u_x, L)  # Site index i = x + L*y.
    history = []
    delta, steps, residual, ph_error, rhs_error = solve_pairing(
        normal_matrix(L), u_site, initial=initial_field(L*L, args.initial, args.rng_seed),
        mix=args.mix, history=history,
    )
    delta_x = delta.reshape(L, L).mean(axis=0)  # Average over y after convergence.
    reference = tuple(finite_bcs_gap(L, u) for u in (args.u_left, args.u_right))
    # One global sign sets the displayed phase relative to the positive BCS branch.
    gauge = 1 if delta.sum() >= 0 else -1
    save_plot(u_x, gauge*delta_x, reference, output)
    trace = {
        "schema_version": 1,
        "parameters": {
            "L": L,
            "site_index": "i = x + L*y",
            "boundary_conditions": "periodic in x and y",
            "mu_over_t": 0.0,
            "kBT_over_t": 0.0,
            "onsite_energy_over_t": 0.0,
            "hopping_matrix_element_over_t": -1.0,
            "u_left_over_t": args.u_left,
            "u_right_over_t": args.u_right,
            "seed_delta_over_t": SEED_DELTA if args.initial == "uniform" else None,
            "initial_kind": args.initial,
            "rng_seed": args.rng_seed if args.initial != "uniform" else None,
            "rng_stream": {"uniform": None, "positive": 0, "signed": 1}[args.initial],
            "mix": args.mix,
            "atol_over_t": ATOL,
            "rtol": RTOL,
            "max_iterations": MAX_ITERATIONS,
        },
        "result": {
            "converged": True,
            "iteration_count": steps,
            "residual_max_over_t": residual,
            "particle_hole_error_over_t": ph_error,
            "gap_sum_error_over_t": rhs_error,
            "display_global_sign": gauge,
            "homogeneous_reference_delta_over_t": {"left": reference[0], "right": reference[1]},
        },
        "iterations": history,
    }
    with history_path.open("x", encoding="utf-8") as target:
        json.dump(trace, target, indent=2, allow_nan=False)
        target.write("\n")

    print(f"L={L} | U/t left/right: {args.u_left:g}, {args.u_right:g}")
    print(f"Iterations: {steps} | Max gap residual/t: {residual:.2e}")
    print(f"Homogeneous Delta/t left/right: {reference[0]:.6f}, {reference[1]:.6f}")
    print(f"Interface Delta/t at x={L//2-1},{L//2}: "
          f"{gauge*delta_x[L//2-1]:.6f}, {gauge*delta_x[L//2]:.6f}")
    if args.print_f:
        f_x = gauge*np.asarray(history[-1]["sites"]["pair_amplitude"]).reshape(L,L).mean(axis=0)
        f_ref = np.where(np.arange(L) < L//2, reference[0], reference[1])/u_x
        print(" x       F_BdG       F_hom    difference")
        for x in range(L):
            print(f"{x:2d}  {f_x[x]:10.7f}  {f_ref[x]:10.7f}  {f_x[x]-f_ref[x]:+11.7f}")
    print(f"Particle-hole error/t: {ph_error:.2e} | Gap-sum error/t: {rhs_error:.2e}")
    print(f"Saved: {output}")
    print(f"Saved: {history_path}")


if __name__ == "__main__":
    main()
