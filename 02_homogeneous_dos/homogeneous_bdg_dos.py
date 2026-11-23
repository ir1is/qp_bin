#!/usr/bin/env python3
"""Finite homogeneous s-wave BdG DOS: one figure, no self-consistency loop.

Fixed model: t=a=1, mu=W=0, T=0, even periodic L x L square lattice.
Prescribed gap: Delta0 = (3.52 / 2) * kB*Tc, using a reference Tc as input.
Tc is not calculated for this lattice; no microscopic coupling g is specified.
Both kernels use the same full width at half maximum (FWHM).
The electron DOS is per site and per spin; its full-axis weight is one.

Sources:
  Annett, Superconductivity, Superfluids and Condensates (2004),
    p. 143, (6.93): 2 Delta(0) = 3.52 kB Tc;
    p. 138, (6.57)-(6.60): BCS matrix, energies, coherence factors.
  Zhu, Bogoliubov-de Gennes Method and Its Applications (2016),
    (2.44), (2.47), (2.126), (2.131), (2.135)-(2.137);
    p. 21, (1.76): Lorentzian broadening.
  Gaussian DOS kernel: ASE, ase.spectrum.dosdata.DOSData._delta/_sample:
    https://docs.ase-lib.org/_modules/ase/spectrum/dosdata.html

Run: python homogeneous_bdg_dos.py --size 20 --tc-energy 0.10 --fwhm 0.04
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

for _key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_key] = os.environ.get("BDG_THREADS", "1")

import numpy as np
from scipy.integrate import trapezoid
from scipy.linalg import eigh


def gap_from_bcs(tc_energy):
    """tc_energy means kB*Tc/t; the result means Delta0/t. T itself is zero."""
    return 0.5 * 3.52 * tc_energy


def normal_matrix(L, mu=0.0):
    """i=x+L*y; zero onsite W, periodic nearest-neighbour hopping -1."""
    N = L * L
    h = np.zeros((N, N))
    for y in range(L):
        for x in range(L):
            i = x + L * y
            right = (x + 1) % L + L * y
            up = x + L * ((y + 1) % L)
            h[i, i] = -mu
            h[i, right] = h[right, i] = -1.0
            h[i, up] = h[up, i] = -1.0
    return h


def diagonalize_bdg(h, delta0):
    """One dense diagonalization of B=[[h,Delta0 I],[Delta0 I,-h*]]."""
    D = delta0 * np.eye(len(h))
    B = np.block([[h, D], [D, -h.conj()]])
    E, vectors = eigh(B, driver="evd", check_finite=False)
    N = len(h)
    return B, E, vectors[:N, :], vectors[N:, :]


def electron_weights(u):
    """All signed BdG modes: w_n=(1/N) sum_i |u_in|^2."""
    return np.sum(np.abs(u)**2, axis=0) / u.shape[0]


def finite_k_spectrum(L, mu=0.0):
    """Exact normal energies on the same finite periodic momentum grid."""
    q = 2 * np.pi * np.arange(L) / L
    qx, qy = np.meshgrid(q, q, indexing="xy")
    return (-2 * (np.cos(qx) + np.cos(qy)) - mu).ravel()


def bcs_reference(xi, delta0):
    """Positive BCS energies and both electron-weighted spectral branches."""
    Ek = np.sqrt(xi**2 + delta0**2)
    u2 = 0.5 * (1 + xi / Ek)
    v2 = 0.5 * (1 - xi / Ek)
    levels = np.concatenate((Ek, -Ek))
    weights = np.concatenate((u2, v2)) / len(xi)
    return levels, weights


def kernel_widths(fwhm):
    """Equal FWHM: sigma=FWHM/(2 sqrt(2 ln 2)); Gamma=FWHM/2."""
    return {"Gaussian": fwhm / (2 * np.sqrt(2 * np.log(2))),
            "Lorentzian": fwhm / 2}


def broadened_dos(omega, levels, weights, width, kind):
    """Normalized kernel per level. Do not renormalize the displayed window."""
    result = np.zeros_like(omega, dtype=float)
    for energy, weight in zip(levels, weights):
        x = omega - energy
        if kind == "Gaussian":
            kernel = np.exp(-0.5 * (x / width)**2) / (np.sqrt(2*np.pi) * width)
        elif kind == "Lorentzian":
            kernel = width / (np.pi * (x**2 + width**2))
        else:
            raise ValueError("Unknown broadening kernel")
        result += weight * kernel
    return result


def numerical_checks(h, B, E, u, v, weights, ref_E, ref_w, delta0, curves):
    """Independent spectrum, gap, residual, sum-rule and density checks."""
    N = len(h)
    sample = np.unique(np.linspace(0, 2*N - 1, 9, dtype=int))
    vec = np.vstack((u[:, sample], v[:, sample]))
    residual = np.linalg.norm(B @ vec - vec * E[sample], axis=0).max()
    density = 2 * np.sum(np.abs(u[:, E < 0])**2, axis=1)
    errors = {
        "hermiticity": float(np.abs(B - B.conj().T).max()),
        "spectrum_vs_finite_k_bcs": float(np.abs(E - np.sort(ref_E)).max()),
        "particle_hole_spectrum": float(np.abs(E + E[::-1]).max()),
        "positive_spectral_gap_vs_delta0": float(abs(E[E > 0].min() - delta0)),
        "sampled_eigenpair_residual": float(residual),
        "electron_weight_sum": float(abs(weights.sum() - 1)),
        "reference_weight_sum": float(abs(ref_w.sum() - 1)),
        "local_electron_completeness": float(np.abs(np.sum(np.abs(u)**2, axis=1) - 1).max()),
        "half_filling": float(np.abs(density - 1).max()),
        "raw_second_moment": float(abs(weights @ E**2 - (4 + delta0**2))),
    }
    for kind, data in curves.items():
        errors[kind + "_dos_vs_reference"] = float(np.abs(data["bdg"] - data["bcs"]).max())
        errors[kind + "_dos_even_symmetry"] = float(np.abs(data["bdg"] - data["bdg"][::-1]).max())
    for name, value in errors.items():
        if value > 1e-9:
            raise RuntimeError(f"FAILED: {name} = {value:.3e}")
    return {"all_checks_passed": True, "errors": errors,
            "spectral_gap": float(E[E > 0].min()),
            "electron_spectral_weight": float(weights.sum()),
            "mean_density_both_spins": float(density.mean())}


def plot_dos(omega, curves, L, delta0, tc_energy, fwhm, widths, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 5.3), sharex=True, sharey=True)
    ymax = 1.12 * max(float(a[key].max()) for a in curves.values()
                      for key in ("normal", "bcs"))
    stride = max(1, len(omega) // 180)
    for ax, (kind, data) in zip(axes, curves.items()):
        ax.axvspan(-delta0, delta0, color="#e6c66c", alpha=0.16)
        ax.axvline(-delta0, color="0.4", ls=":", lw=1)
        ax.axvline(delta0, color="0.4", ls=":", lw=1)
        ax.plot(omega, data["normal"], color="0.55", ls="--", lw=1.5,
                label=r"Normal-state DOS ($\Delta=0$)")
        ax.plot(omega, data["bcs"], color="#d08a20", lw=2.2,
                label="BCS momentum-space reference")
        ax.plot(omega[::stride], data["bdg"][::stride], "o", ms=3.2,
                mfc="none", mew=0.8, color="#167f98", label="Real-space BdG DOS")
        width_symbol = r"\sigma" if kind == "Gaussian" else r"\Gamma"
        ax.set_title(kind + " broadening\n" + rf"${width_symbol}/t={widths[kind]:.4f}$")
        ax.set(xlabel=r"Energy relative to $\mu$: $\omega/t$", xlim=(omega[0], omega[-1]),
               ylim=(0, ymax))
        ax.grid(alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=8.4, loc="upper right")
    axes[0].set_ylabel(r"Electron DOS per site, per spin: $t\rho_e(\omega)$")
    fig.suptitle("Homogeneous s-wave pairing | finite square lattice\n" +
                 rf"$L={L},\ \mu=0,\ T=0,\ \Delta_0/t={delta0:.3f}=1.76\,k_BT_c/t$",
                 fontsize=13)
    fig.text(0.5, 0.055,
             rf"Reference $k_BT_c/t={tc_energy:g}$; prescribed gap. Same FWHM$/t={fwhm:g}$ in both panels.",
             ha="center", fontsize=9)
    fig.text(0.5, 0.015,
             r"Shaded interval: $|\omega|<\Delta_0$. All levels enter the DOS; the view is zoomed near the gap.",
             ha="center", fontsize=9, color="0.3")
    fig.subplots_adjust(left=0.075, right=0.985, top=0.76, bottom=0.18, wspace=0.08)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--size", type=int, default=20, help="Even L, 4 <= L <= 40.")
    parser.add_argument("--tc-energy", type=float, default=0.10, help="Reference kB*Tc/t used to prescribe Delta0.")
    parser.add_argument("--fwhm", type=float, default=0.04, help="Common kernel FWHM/t.")
    parser.add_argument("--out", type=Path, help="New output directory; default includes L.")
    args = parser.parse_args()
    if args.size < 4 or args.size > 40 or args.size % 2:
        parser.error("Choose an even L from 4 to 40.")
    if not np.isfinite(args.tc_energy) or not 0.01 <= args.tc_energy <= 0.5:
        parser.error("Use 0.01 <= tc-energy <= 0.5 (energies in t).")
    if not np.isfinite(args.fwhm) or not 0.005 <= args.fwhm <= 0.2:
        parser.error("Use 0.005 <= fwhm <= 0.2.")
    if args.out is None:
        args.out = Path("output") / f"homogeneous_bdg_L{args.size}"
    args.out.mkdir(parents=True, exist_ok=False)
    delta0 = gap_from_bcs(args.tc_energy)
    h = normal_matrix(args.size)
    B, E, u, v = diagonalize_bdg(h, delta0)
    weights = electron_weights(u)
    xi = finite_k_spectrum(args.size)
    ref_E, ref_w = bcs_reference(xi, delta0)
    widths = kernel_widths(args.fwhm)
    limit = max(0.8, 4 * delta0)
    intervals = max(4000, int(np.ceil(2 * limit / (min(widths.values()) / 12))))
    intervals += intervals % 2
    omega = np.linspace(-limit, limit, intervals + 1)
    curves = {}
    for kind, width in widths.items():
        curves[kind] = {
            "bdg": broadened_dos(omega, E, weights, width, kind),
            "bcs": broadened_dos(omega, ref_E, ref_w, width, kind),
            "normal": broadened_dos(omega, xi, np.full(len(xi), 1/len(xi)), width, kind)}
    checks = numerical_checks(h, B, E, u, v, weights, ref_E, ref_w, delta0, curves)
    checks["parameters"] = {"L": args.size, "t": 1, "a": 1, "mu": 0, "W": 0,
                             "temperature": 0, "reference_kBTc": args.tc_energy,
                             "delta0": delta0, "self_consistent": False,
                             "common_fwhm": args.fwhm, "kernel_widths": widths}
    checks["display_window"] = {"omega_min": float(omega[0]), "omega_max": float(omega[-1]),
                                "note": "A zoom: these finite-window areas need not equal one."}
    checks["dos_at_zero"] = {kind: float(data["bdg"][intervals//2]) for kind, data in curves.items()}
    checks["dos_integral_over_display_window"] = {
        kind: float(trapezoid(data["bdg"], omega)) for kind, data in curves.items()}
    plot_dos(omega, curves, args.size, delta0, args.tc_energy, args.fwhm,
             widths, args.out / "homogeneous_bdg_dos.png")
    (args.out / "checks.json").write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8")
    print(f"Delta0/t = {delta0:.6f}; true spectral gap/t = {checks['spectral_gap']:.6f}")
    print(f"CHECKS_OK; both-spin mean filling = {checks['mean_density_both_spins']:.12f}")
    for kind, data in curves.items():
        print(f"{kind}: max BdG/reference DOS error = {checks['errors'][kind+'_dos_vs_reference']:.3e}")
        print(f"  broadened DOS at zero = {checks['dos_at_zero'][kind]:.6e}")
    print(f"Figure: {args.out / 'homogeneous_bdg_dos.png'}")


if __name__ == "__main__":
    main()
