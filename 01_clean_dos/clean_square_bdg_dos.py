#!/usr/bin/env python3
"""Clean normal-state check of real-space BdG and the electron DOS.

Fixed physics: t=a=1, mu=0, g=0, Delta=0, onsite W=0, T=0.
Even periodic square lattice; one orbital and two spin states per site.
The DOS is reported per site and per spin, with total spectral weight 1.
One PNG and a small checks.json are written. No self-consistency iteration.

Run: python clean_square_bdg_dos.py --size 20 --eta 0.12

References:
  Ivanov, BCS theory, (5.3.3), (5.3.4), (5.3.11):
    https://people.phys.ethz.ch/~ivanov/cmt/1415/ssth-lectureBC.pdf
  Leggett, PHYS598 Lecture 11, (7)-(8): real-space BdG.
  Ghosal, Randeria, Trivedi, PRB 65, 014501, (7): electron DOS.
    https://arxiv.org/abs/cond-mat/0012304
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

# A small local calculation. Override BDG_THREADS explicitly if desired.
for _key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_key] = os.environ.get("BDG_THREADS", "1")

import numpy as np
from scipy.integrate import trapezoid
from scipy.linalg import eigh


def onsite_potential(L):
    """Clean lattice: every onsite orbital has the same zero reference energy."""
    return np.zeros((L, L))


def normal_matrix(W, t=1.0, mu=0.0):
    """Real-space h; i=x+L*y, with periodic NN bonds of strength -t."""
    L, N = len(W), W.size
    h = np.zeros((N, N))
    for y in range(L):
        for x in range(L):
            i = x + L * y
            h[i, i] = W[y, x] - mu
            right = (x + 1) % L + L * y
            up = x + L * ((y + 1) % L)
            # Each unordered bond appears once, with its Hermitian reverse.
            h[i, right] = h[right, i] = -t
            h[i, up] = h[up, i] = -t
    return h


def bdg_matrix(h):
    """Reduced Nambu block: B=[[h,0],[0,-h*]], since Delta=0."""
    D = np.zeros_like(h)
    return np.block([[h, D], [D, -h.conj()]])


def diagonalize_bdg(B):
    """Input is the matrix; eigenvectors are outputs of diagonalization."""
    E, vectors = eigh(B, driver="evd", check_finite=False)
    N = len(E) // 2
    return E, vectors[:N, :], vectors[N:, :]


def electron_weights(u):
    """Weight of the electron block in each signed BdG mode, divided by N."""
    return np.sum(np.abs(u)**2, axis=0) / u.shape[0]


def finite_k_spectrum(L, t=1.0, mu=0.0):
    """Exact normal spectrum on the SAME finite periodic momentum grid."""
    q = 2 * np.pi * np.arange(L) / L
    qx, qy = np.meshgrid(q, q, indexing="xy")
    return (-2 * t * (np.cos(qx) + np.cos(qy)) - mu).ravel()


def bcs_normal_limit(xi, zero_tol=1e-10):
    """BCS Delta->0: E=|xi|, u^2=theta(xi), v^2=1-u^2.

    At xi=0 use u^2=v^2=1/2 as the limiting convention. Both signed
    peaks then coincide at zero and retain one electron state per k.
    """
    positive_E = np.abs(xi)
    u2 = np.full_like(xi, 0.5)
    u2[xi > zero_tol] = 1.0
    u2[xi < -zero_tol] = 0.0
    v2 = 1 - u2
    levels = np.concatenate((positive_E, -positive_E))
    weights = np.concatenate((u2, v2)) / len(xi)
    return levels, weights


def gaussian_dos(omega, levels, weights, eta):
    """Sum normalized Gaussian peaks; eta is the standard deviation, not T."""
    result = np.zeros_like(omega)
    norm = np.sqrt(2 * np.pi) * eta
    for energy, weight in zip(levels, weights):
        result += weight * np.exp(-0.5 * ((omega - energy) / eta)**2) / norm
    return result


def zero_temperature_density(E, u, zero_tol=1e-10):
    """Both-spin site occupations; use f(0)=1/2 for the degenerate shell."""
    f = np.full_like(E, 0.5)
    f[E < -zero_tol] = 1.0
    f[E > zero_tol] = 0.0
    return 2 * np.einsum("ij,j->i", np.abs(u)**2, f)


def numerical_checks(h, B, E, u, v, xi, weights, omega, dos, reference):
    """Independent spectrum, projector, moment, density and DOS checks."""
    N = len(h)
    columns = np.unique([0, N // 2, N - 1, N, 3 * N // 2, 2 * N - 1])
    ru = h @ u[:, columns] - u[:, columns] * E[columns]
    rv = -h @ v[:, columns] - v[:, columns] * E[columns]
    n = zero_temperature_density(E, u)
    checks = {
        "normal_matrix_hermiticity_error": float(np.abs(h - h.T).max()),
        "bdg_matrix_hermiticity_error": float(np.abs(B - B.T).max()),
        "onsite_diagonal_error": float(np.abs(np.diag(h)).max()),
        "four_neighbours_error": int(np.abs(np.count_nonzero(h, axis=1) - 4).max()),
        "zero_pairing_block_error": float(np.abs(B[:N, N:]).max()),
        "bdg_spectrum_vs_exact_k_error": float(np.abs(E - np.sort(np.r_[xi, -xi])).max()),
        "particle_hole_spectrum_error": float(np.abs(E + E[::-1]).max()),
        "sampled_eigenpair_residual": float(np.sqrt(np.sum(ru**2 + rv**2, axis=0)).max()),
        "electron_weight_sum_error": float(abs(weights.sum() - 1)),
        "electron_first_moment_error": float(abs(weights @ E)),
        "electron_second_moment_error": float(abs(weights @ E**2 - 4)),
        "half_filling_site_error": float(np.abs(n - 1).max()),
        "dos_vs_bcs_normal_limit_error": float(np.abs(dos - reference).max()),
        "dos_integral_error": float(abs(trapezoid(dos, omega) - 1)),
        "dos_even_symmetry_error": float(np.abs(dos - dos[::-1]).max()),
        "band_edge_error": float(max(abs(E[0] + 4), abs(E[-1] - 4))),
    }
    for name, error in checks.items():
        if error > 1e-9:
            raise RuntimeError(f"FAILED: {name} = {error:.3e}")
    return {
        "all_checks_passed": True, "errors": checks,
        "mean_density_both_spins": float(n.mean()),
        "normal_zero_energy_states": int(np.sum(np.abs(xi) < 1e-10)),
        "bdg_zero_energy_eigenvalues": int(np.sum(np.abs(E) < 1e-10)),
        "electron_weight_at_zero": float(weights[np.abs(E) < 1e-10].sum()),
        "electron_spectral_weight": float(weights.sum()),
        "dos_integral": float(trapezoid(dos, omega)),
        "raw_second_moment": float(weights @ E**2),
    }


def plot_dos(omega, dos, reference, L, eta, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(omega, reference, color="#d08a20", lw=2.3,
            label="Analytic BCS normal limit: exact finite k grid")
    ax.plot(omega[::14], dos[::14], "o", ms=3.8, mfc="none", mew=1.0,
            color="#167f98", label="Real-space BdG: electron spectral weights")
    ax.axvline(0, color="0.5", ls=":", lw=1)
    ax.set(xlabel=r"Energy relative to $\mu$: $\omega/t$",
           ylabel=r"Electron DOS per site, per spin: $t\rho_e(\omega)$",
           ylim=(0, None), xlim=(omega[0], omega[-1]))
    ax.set_title("Clean square lattice | normal limit of BdG\n"
                 + rf"$L={L},\ \mu=0,\ \Delta=0,\ W_i=0,\ T=0,\ \eta/t={eta:g}$",
                 fontsize=12, pad=12)
    ax.grid(alpha=0.2)
    ax.legend(fontsize=9, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.text(0.5, 0.025,
             "Periodic boundaries; hopping -t. Both curves use the same Gaussian broadening.\n"
             "The DOS includes all electron levels; eta is numerical resolution.",
             ha="center", fontsize=9, color="0.3")
    fig.subplots_adjust(left=0.10, right=0.97, top=0.83, bottom=0.20)
    fig.savefig(output, dpi=190)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--size", type=int, default=20, help="Even L, from 4 to 40.")
    parser.add_argument("--eta", type=float, default=0.12, help="Gaussian standard deviation eta/t.")
    parser.add_argument("--out", type=Path, help="New output directory; default includes L.")
    args = parser.parse_args()
    if args.size < 4 or args.size > 40 or args.size % 2:
        parser.error("Use an EVEN size 4 <= L <= 40 for this half-filled periodic check.")
    if not np.isfinite(args.eta) or args.eta < 0.01 or args.eta > 0.5:
        parser.error("Use 0.01 <= eta/t <= 0.5.")
    if args.out is None:
        args.out = Path("output") / f"clean_bdg_L{args.size}"
    args.out.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    L = args.size
    W = onsite_potential(L)
    h = normal_matrix(W)
    B = bdg_matrix(h)
    print(f"L={L}; sites={L*L}; normal matrix={h.shape}; BdG matrix={B.shape}", flush=True)
    print("Fixed: t=a=1, mu=g=Delta=W=0, T=0; periodic boundaries.", flush=True)
    E, u, v = diagonalize_bdg(B)
    weights = electron_weights(u)
    xi = finite_k_spectrum(L)
    reference_E, reference_w = bcs_normal_limit(xi)
    # Resolve each Gaussian even at the smallest supported eta.
    width = 4 + 8 * args.eta
    intervals = max(2400, int(np.ceil(2 * width / (args.eta / 12))))
    intervals += intervals % 2
    omega = np.linspace(-width, width, intervals + 1)
    dos = gaussian_dos(omega, E, weights, args.eta)
    reference = gaussian_dos(omega, reference_E, reference_w, args.eta)
    checks = numerical_checks(h, B, E, u, v, xi, weights, omega, dos, reference)
    # A third representation is used only as a check, not an extra curve.
    normal_dos = gaussian_dos(omega, xi, np.full(L * L, 1 / (L * L)), args.eta)
    normal_error = float(np.abs(reference - normal_dos).max())
    if normal_error > 1e-9:
        raise RuntimeError("BCS Delta->0 DOS disagrees with direct normal-state DOS.")
    checks["errors"]["bcs_limit_vs_normal_count_error"] = normal_error
    plot_dos(omega, dos, reference, L, args.eta, args.out / "clean_bdg_dos.png")
    document = {"parameters": {"L": L, "t": 1.0, "a": 1.0, "mu": 0.0,
                    "g": 0.0, "Delta": 0.0, "W": 0.0, "temperature": 0.0,
                    "eta": args.eta, "boundary": "periodic", "dos": "per site, per spin"},
                **checks, "seconds": perf_counter() - start}
    (args.out / "checks.json").write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    print("CHECKS_OK")
    print(f"Max BdG / analytic DOS difference: {checks['errors']['dos_vs_bcs_normal_limit_error']:.3e}")
    print(f"DOS integral: {checks['dos_integral']:.12f}")
    print(f"Mean filling (both spins): {checks['mean_density_both_spins']:.12f}")
    print(f"Normal zero-energy states: {checks['normal_zero_energy_states']}")
    print(f"Figure: {args.out / 'clean_bdg_dos.png'}")
    print(f"Numerical checks: {args.out / 'checks.json'}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, FileExistsError) as exc:
        parser_message = str(exc)
        raise SystemExit(f"ERROR: {parser_message}")
