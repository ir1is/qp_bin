#!/usr/bin/env python3
"""Project 3: real-space self-consistent BdG 

Clean; t=1, mu=0, T=0; onsite attraction -U, U>=0.
"""
from __future__ import annotations

import os

_threads = os.environ.get("BDG_THREADS", "1")
for _name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = _threads

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.integrate import quad
from scipy.linalg import eigh
from scipy.optimize import brentq
from scipy.special import ellipkm1

VERSION = "3.0"
PRESETS = {
    "local": ([4, 6, 8, 12], [0.5, 1.0, 2.0, 3.0]),
    "hpc": ([8, 12, 16, 24, 32], [0.5, 1.0, 2.0, 3.0]),
}


def normal_matrix(L: int) -> np.ndarray:
    """h_ii=0; h_ij=-1 NN"""
    N = L * L
    i = np.arange(N)
    x, y = i % L, i // L
    right = (x + 1) % L + L * y
    up = x + L * ((y + 1) % L)
    h = np.zeros((N, N), order="F")
    h[i, right] = h[right, i] = -1.0
    h[i, up] = h[up, i] = -1.0
    return h


def momentum_energies(L: int) -> np.ndarray:
    q = 2 * np.pi * np.arange(L) / L
    xi = (-2 * (np.cos(q)[:, None] + np.cos(q)[None, :])).ravel()
    xi[np.abs(xi) < 1e-12] = 0.0
    return xi


def bdg_eigenpairs(h: np.ndarray, delta: np.ndarray):
    N = len(h)
    B = np.zeros((2 * N, 2 * N), order="F")
    B[:N, :N] = h
    B[N:, N:] = -h
    i = np.arange(N)
    B[i, i + N] = B[i + N, i] = delta
    E, vectors = eigh(B, driver="evd", overwrite_a=True, check_finite=False)
    return E, vectors[:N, :], vectors[N:, :]


def gap_rhs(E, u, v, U: float) -> np.ndarray:
    """Zhu (2.46), T->0: U/2 sum_ALL u_i,n v_i,n sign(E_n)."""
    return (U / 2) * np.einsum("in,in,n->i", u, v, np.sign(E))


def solve_gap(h, U, *, mix=0.8, atol=1e-10, rtol=1e-9,
              max_iter=500, seed=0.2, initial=None, verbose=False):
    """Iterate every Delta_i"""
    delta = (np.full(len(h), seed, dtype=float) if initial is None
             else np.array(initial, dtype=float, copy=True))
    if delta.shape != (len(h),) or not np.all(np.isfinite(delta)):
        raise ValueError("Initial field has the wrong shape or non-finite values.")
    if U == 0:
        delta.fill(0.0)
    history = []
    for step in range(1, max_iter + 1):
        E, u, v = bdg_eigenpairs(h, delta)
        rhs = gap_rhs(E, u, v, U)
        residual = float(np.max(np.abs(rhs - delta)))
        threshold = atol + rtol * float(np.max(np.abs(delta)))
        history.append(residual)
        if verbose and (step == 1 or step % 25 == 0 or residual <= threshold):
            print(f"  iteration {step:3d}: residual={residual:.3e}, "
                  f"mean Delta/t={delta.mean():.8f}", flush=True)
        if residual <= threshold:
            return delta, E, u, v, history
        if step < max_iter:
            delta = (1 - mix) * delta + mix * rhs
    raise RuntimeError(f"SCF did not converge in {max_iter} iterations; "
                       f"last residual={residual:.3e}, threshold={threshold:.3e}.")


def finite_bcs_gap(L: int, U: float) -> float:
    """Solve 1=U/(2 L^2) sum_k 1/sqrt(xi_k^2+Delta^2), T=0.

    This reference uses scalar root finding.
    """
    if U == 0:
        return 0.0
    xi = momentum_energies(L)

    def equation(log_delta):
        d = np.exp(log_delta)
        return U * np.mean(1 / (2 * np.hypot(xi, d))) - 1

    lo = math.log(min(1e-12, U / (100 * L * L)))
    hi = math.log(U + 1)
    return float(np.exp(brentq(equation, lo, hi, xtol=1e-12)))


def square_dos_positive(energy):
    """ rho(e)=K(1-(e/4)^2)/(2*pi^2). scipy uses the elliptic parameter m.
    ellipkm1(p) evaluates K(1-p) accurately near the van Hove singularity.
    """
    return ellipkm1((energy / 4) ** 2) / (2 * np.pi**2)


def bulk_gap_integral(delta: float) -> float:
    """Integral_0^4 rho(e)/sqrt(e^2+delta^2) de, with e=delta*sinh(s)."""
    upper = np.arcsinh(4 / delta)
    result, error = quad(
        lambda s: square_dos_positive(delta * np.sinh(s)),
        0, upper, epsabs=2e-11, epsrel=2e-11, limit=200,
    )
    if error > 2e-8 * max(1, abs(result)):
        raise RuntimeError("Bulk DOS quadrature did not meet its accuracy target.")
    return float(result)


def bulk_bcs_gap(U: float) -> float:
    if U == 0:
        return 0.0
    lo = min(-20.0, math.log(32) - 2 * np.pi / math.sqrt(U) - 5)
    root = brentq(lambda log_d: U * bulk_gap_integral(math.exp(log_d)) - 1,
                  lo, math.log(U + 1), xtol=2e-12)
    return float(math.exp(root))


def weak_coupling_gap(U: float) -> float:
    """Half-filled square-lattice asymptote; t=1, U->0+.

    32 exp(-2*pi/sqrt(U)); Langmann & Lenells (2026), Theorem 1.1.
    """
    return 0.0 if U == 0 else float(32 * np.exp(-2 * np.pi / np.sqrt(U)))


def numerical_checks(h, delta, E, u, v, U):
    N = len(h)
    L = math.isqrt(N)
    mean = float(delta.mean())
    reference = finite_bcs_gap(L, U)
    xi = momentum_energies(L)
    expected_E = np.sort(np.concatenate((-np.hypot(xi, mean), np.hypot(xi, mean))))
    columns = np.unique(np.linspace(0, 2 * N - 1, 9, dtype=int))
    uc, vc, ec = u[:, columns], v[:, columns], E[columns]
    ru = h @ uc + delta[:, None] * vc - uc * ec
    rv = delta[:, None] * uc - h @ vc - vc * ec
    occupation = np.where(E < -1e-11, 1.0, np.where(E > 1e-11, 0.0, 0.5))
    density = 2 * np.einsum("in,in,n->i", u, u, occupation)
    all_rhs = gap_rhs(E, u, v, U)
    positive = E > 1e-11
    positive_rhs = U * np.einsum("in,in->i", u[:, positive], v[:, positive])
    checks = {
        "finite_BCS_gap": reference,
        "gap_abs_error": abs(mean - reference),
        "gap_relative_error": abs(mean - reference) / max(reference, 1e-12),
        "field_spread": float(np.max(np.abs(delta - mean))),
        "particle_hole_error": float(np.max(np.abs(E + E[::-1]))),
        "spectrum_error": float(np.max(np.abs(E - expected_E))),
        "sampled_eigenpair_error": float(np.sqrt(np.sum(ru**2 + rv**2, axis=0)).max()),
        "electron_sum_rule_error": float(np.max(np.abs(np.sum(u**2, axis=1) - 1))),
        "density_error_from_one": float(np.max(np.abs(density - 1))),
        "positive_vs_signed_gap_rhs_error": float(np.max(np.abs(positive_rhs - all_rhs))),
        "density": float(density.mean()),
    }
    checks["passed"] = bool(
        checks["gap_abs_error"] <= 2e-8 + 2e-6 * reference
        and checks["field_spread"] <= 2e-7
        and checks["particle_hole_error"] <= 1e-8
        and checks["spectrum_error"] <= 3e-7
        and checks["sampled_eigenpair_error"] <= 1e-8
        and checks["electron_sum_rule_error"] <= 1e-9
        and checks["density_error_from_one"] <= 1e-8
        and checks["positive_vs_signed_gap_rhs_error"] <= 1e-8
    )
    return checks


def inverse_L_fit(sizes, gaps, fit_last=3):
    """Unweighted diagnostic fit Delta(L)=intercept+slope/L."""
    sizes = np.asarray(sizes, dtype=float)
    gaps = np.asarray(gaps, dtype=float)
    count = min(fit_last, len(sizes))
    if count < 3:
        raise ValueError("Use at least three sizes for the 1/L fit.")
    x, y = 1 / sizes[-count:], gaps[-count:]
    slope, intercept = np.polyfit(x, y, 1)
    rms = float(np.sqrt(np.mean((y - (intercept + slope * x)) ** 2)))
    return {"delta_infinity_fit": float(intercept), "coefficient": float(slope),
            "fit_sizes": [int(n) for n in sizes[-count:]], "rms_residual": rms}


def write_json(path, data):
    path = Path(path)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def code_hash():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def plan_fingerprint(plan):
    return hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()


def prepare(args):
    sizes, interactions = PRESETS[args.preset]
    sizes = sorted(set(args.sizes if args.sizes is not None else sizes))
    interactions = sorted(set(args.U if args.U is not None else interactions))
    if len(sizes) < 3 or any(L < 4 or L > 40 or L % 2 for L in sizes):
        raise ValueError("Choose at least three distinct even sizes, 4 <= L <= 40.")
    if not interactions or any(not math.isfinite(U) or (U != 0 and not 0.25 <= U <= 8)
                               for U in interactions):
        raise ValueError("This focused benchmark supports U=0 or 0.25 <= U/t <= 8.")
    if args.fit_last < 3 or args.fit_last > len(sizes):
        raise ValueError("fit-last must be between 3 and the number of sizes.")
    numbers = (args.mix, args.atol, args.rtol, args.seed)
    if not all(math.isfinite(x) for x in numbers):
        raise ValueError("Use finite solver parameters.")
    if not (0 < args.mix <= 1 and args.atol > 0 and args.rtol >= 0
            and args.seed > 0 and args.max_iter >= 2):
        raise ValueError("Require 0<mix<=1, atol>0, rtol>=0, seed>0, max-iter>=2.")
    plan = {
        "version": VERSION, "script_sha256": code_hash(),
        "model": {"geometry": "clean square", "boundary": "periodic", "t": 1.0,
                  "mu": 0.0, "temperature": 0.0, "onsite_energy": 0.0,
                  "mean_field": "pairing only; no Hartree channel"},
        "sizes": sizes, "U": interactions, "fit_last": args.fit_last,
        "solver": {"mix": args.mix, "atol": args.atol, "rtol": args.rtol,
                   "max_iter": args.max_iter, "seed": args.seed},
        "cases": [{"index": i + 1, "L": L, "U": U}
                  for i, (L, U) in enumerate((L, U) for L in sizes for U in interactions)],
    }
    run = args.run_dir
    run.mkdir(parents=True, exist_ok=False)
    (run / "cases").mkdir()
    write_json(run / "plan.json", plan)
    print(f"Prepared {len(plan['cases'])} real-space SCF cases in {run}.")
    print(f"L={sizes}; U/t={interactions}; mu=0; T=0; periodic boundaries.")


def read_plan(run, check_code=True):
    plan = json.loads((Path(run) / "plan.json").read_text(encoding="utf-8"))
    if plan["version"] != VERSION:
        raise ValueError("Unsupported plan version.")
    if check_code and plan["script_sha256"] != code_hash():
        raise ValueError("The script changed after prepare. Use its original version or prepare a new run.")
    return plan


def record_path(run, index):
    return Path(run) / "cases" / f"case_{index:04d}.json"


def read_record(run, plan, case):
    path = record_path(run, case["index"])
    if not path.is_file():
        return None
    result = json.loads(path.read_text(encoding="utf-8"))
    if result.get("plan_sha256") != plan_fingerprint(plan) or result.get("case") != case:
        raise ValueError(f"{path} belongs to a different plan.")
    return result


def run_case(run, index):
    plan = read_plan(run)
    if not 1 <= index <= len(plan["cases"]):
        raise ValueError("Case index is outside the plan.")
    case = plan["cases"][index - 1]
    existing = read_record(run, plan, case)
    if existing and existing.get("passed"):
        print(f"Case {index} is already verified; skipped.")
        return
    base = {"case": case, "plan_sha256": plan_fingerprint(plan)}
    start = perf_counter()
    result = None
    try:
        L, U = case["L"], case["U"]
        print(f"Case {index}: L={L}, U/t={U:g}, matrix={2 * L * L} x {2 * L * L}", flush=True)
        h = normal_matrix(L)
        delta, E, u, v, history = solve_gap(h, U, **plan["solver"], verbose=True)
        checks = numerical_checks(h, delta, E, u, v, U)
        result = dict(base, passed=checks["passed"], delta=float(delta.mean()),
                      delta_min=float(delta.min()), delta_max=float(delta.max()),
                      iterations=len(history), residual=history[-1], checks=checks,
                      seconds=perf_counter() - start)
        write_json(record_path(run, index), result)
        if not checks["passed"]:
            raise RuntimeError(f"Case {index}: numerical checks failed: {checks}")
        print(f"PASS: Delta/t={result['delta']:.10f}; finite-BCS error="
              f"{checks['gap_abs_error']:.3e}; {result['seconds']:.2f} s", flush=True)
    except Exception as error:
        failure = dict(base, passed=False, error=str(error), seconds=perf_counter() - start)
        if result is not None:
            failure.update(result)
            failure["error"] = str(error)
        write_json(record_path(run, index), failure)
        raise


def status(run, require_complete=False):
    plan = read_plan(run)
    complete, missing, failed = [], [], []
    for case in plan["cases"]:
        record = read_record(run, plan, case)
        (missing if record is None else complete if record.get("passed") else failed).append(case["index"])
    print(f"Verified: {len(complete)}/{len(plan['cases'])}; missing: {len(missing)}; failed: {len(failed)}.")
    if missing:
        print(f"Missing indices: {missing}")
    if failed:
        print(f"Failed indices: {failed}")
    if require_complete and (missing or failed):
        raise RuntimeError("Finish all cases before analysis. Inspect the corresponding PBS logs.")
    return plan


def analyze(run):
    plan = status(run, require_complete=True)
    records = [read_record(run, plan, c) for c in plan["cases"]]
    output = Path(run) / "analysis"
    output.mkdir(exist_ok=True)
    interactions, sizes = plan["U"], plan["sizes"]
    groups = {U: [r for r in records if r["case"]["U"] == U] for U in interactions}
    bulk = {U: bulk_bcs_gap(U) for U in interactions}
    fits = {}
    for U, rows in groups.items():
        fit = inverse_L_fit(sizes, [r["delta"] for r in rows], plan["fit_last"])
        fit["bulk_BCS"] = bulk[U]
        fit["weak_coupling_formula"] = weak_coupling_gap(U)
        fit["weak_formula_relative_error_from_bulk"] = (abs(weak_coupling_gap(U) - bulk[U]) / bulk[U]
                                                        if U > 0 else None)
        fit["absolute_error_from_bulk_BCS"] = abs(fit["delta_infinity_fit"] - bulk[U])
        fit["relative_error_from_bulk_BCS"] = (abs(fit["delta_infinity_fit"] - bulk[U]) / bulk[U]
                                               if bulk[U] > 0 else None)
        if len(sizes) > plan["fit_last"]:
            alternative = inverse_L_fit(sizes, [r["delta"] for r in rows], plan["fit_last"] + 1)
            fit["intercept_with_one_more_size"] = alternative["delta_infinity_fit"]
        fits[U] = fit
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["U_over_t", "L", "Delta_over_t", "finite_BCS_over_t", "BCS_abs_error",
                         "bulk_BCS_over_t", "fit_Delta_infinity_over_t", "fit_a_over_t",
                         "fit_L", "fit_RMS_over_t", "fit_relative_error_from_bulk", "iterations"])
        for row in records:
            U = row["case"]["U"]
            fit = fits[U]
            writer.writerow([U, row["case"]["L"], row["delta"], row["checks"]["finite_BCS_gap"],
                             row["checks"]["gap_abs_error"], bulk[U], fit["delta_infinity_fit"],
                             fit["coefficient"], ":".join(map(str, fit["fit_sizes"])),
                             fit["rms_residual"], fit["relative_error_from_bulk_BCS"], row["iterations"]])
    max_errors = {key: max(r["checks"][key] for r in records) for key in
                  ("gap_abs_error", "gap_relative_error", "field_spread", "particle_hole_error",
                   "spectrum_error", "sampled_eigenpair_error", "electron_sum_rule_error",
                   "density_error_from_one", "positive_vs_signed_gap_rhs_error")}
    write_json(output / "checks_and_fits.json", {
        "all_cases_verified": True, "max_errors": max_errors,
        "fit_note": "Delta_inf+a/L is a diagnostic ansatz, not an assumed scaling law or a statistical confidence interval.",
        "fits_by_U": fits,
    })
    make_figures(output, plan, records, bulk, fits)
    print(f"Analysis: {output.resolve()}")
    print("Figures: gap_vs_U.png, finite_size.png")
    print(f"Maximum real-space vs finite-BCS gap error: {max_errors['gap_abs_error']:.3e} t")
    for U in interactions:
        fit = fits[U]
        print(f"U/t={U:g}: fitted Delta_inf/t={fit['delta_infinity_fit']:.7f}; "
              f"bulk BCS={bulk[U]:.7f}")


def replot(run):
    """Redraw a completed archive after changes to comments or plot styling.

    Preserve its original plan and numerical records. The source-code hash is
    deliberately not enforced for this plotting-only command; case-to-plan
    fingerprints and completion checks still apply. New SCF work must use a
    new run plan when the script changes.
    """
    plan = read_plan(run, check_code=False)
    records = [read_record(run, plan, case) for case in plan["cases"]]
    if any(record is None or not record.get("passed") for record in records):
        raise ValueError("Replot requires a complete, verified archive.")
    output = Path(run) / "analysis"
    analysis = json.loads((output / "checks_and_fits.json").read_text(encoding="utf-8"))
    if not analysis.get("all_cases_verified"):
        raise ValueError("The archived analysis has not verified all cases.")
    fits = {float(U): fit for U, fit in analysis["fits_by_U"].items()}
    bulk = {U: fits[U]["bulk_BCS"] for U in plan["U"]}
    make_figures(output, plan, records, bulk, fits)
    print(f"Replotted archived results: {output.resolve()}")
    print("No SCF calculations were rerun; original numerical records were preserved.")


def make_figures(output, plan, records, bulk, fits):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update({"font.size": 11, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 180})
    sizes, interactions = plan["sizes"], plan["U"]
    fig, ax = plt.subplots(figsize=(8.8, 5.8))
    colors_L = plt.cm.viridis(np.linspace(0.08, 0.85, len(sizes)))
    for L, color in zip(sizes, colors_L):
        rows = [r for r in records if r["case"]["L"] == L]
        ax.plot(interactions, [r["delta"] for r in rows], "-", color=color, lw=1.5, alpha=0.8)
        ax.scatter(interactions, [r["delta"] for r in rows], color=color, s=32,
                   label=f"L = {L}", zorder=4)
        ax.scatter(interactions, [r["checks"]["finite_BCS_gap"] for r in rows],
                   marker="o", facecolors="none", edgecolors="#222222", s=66, lw=0.8, zorder=5)
    grid = np.unique(np.r_[np.linspace(min(interactions), max(interactions), 85), interactions])
    bulk_grid = [bulk[float(U)] if float(U) in bulk else bulk_bcs_gap(float(U)) for U in grid]
    ax.plot(grid, bulk_grid, "--", color="#222222", lw=2.0, zorder=3)
    handles, labels = ax.get_legend_handles_labels()
    handles += [Line2D([], [], marker="o", ls="none", mfc="none", mec="#222222",
                       label="BCS: same finite k grid"),
                Line2D([], [], color="#222222", ls="--", lw=2, label="BCS: infinite lattice")]
    positive_U = [U for U in interactions if U > 0]
    if positive_U and min(positive_U) < min(1.0, max(positive_U)):
        weak_grid = np.linspace(min(positive_U), min(1.0, max(positive_U)), 70)
        ax.plot(weak_grid, [weak_coupling_gap(U) for U in weak_grid], color="#777777", ls="-.", lw=1.6)
        handles.append(Line2D([], [], color="#777777", ls="-.", lw=1.6,
                              label=r"Weak coupling: $32e^{-2\pi/\sqrt{U/t}}$"))
    ax.legend(handles=handles, loc="upper left", frameon=False, ncol=2, fontsize=9)
    ax.set(xlabel=r"Attraction strength $U/t$", ylabel=r"Self-consistent pairing amplitude $\Delta/t$",
           title="Clean square lattice | real-space BdG vs BCS", ylim=(0, None))
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output / "gap_vs_U.png")
    plt.close(fig)

    fig, (ax_log, ax_fit) = plt.subplots(1, 2, figsize=(12.4, 5.5))
    colors_U = plt.cm.plasma(np.linspace(0.12, 0.82, len(interactions)))
    for U, color in zip(interactions, colors_U):
        if U == 0:
            continue  # log(Delta=0) is undefined; the zero-coupling check remains in CSV/JSON.
        rows = [r for r in records if r["case"]["U"] == U]
        delta = np.array([r["delta"] for r in rows])
        ax_log.plot(np.log(sizes), np.log(delta), "o-", color=color, label=f"U/t = {U:g}", ms=5)
        ax_log.axhline(np.log(bulk[U]), color=color, ls=":", lw=1.1, alpha=0.8)
        ax_fit.plot(1 / np.array(sizes), delta, "o", color=color, ms=5)
        fit = fits[U]
        x = np.linspace(0, 1 / min(fit["fit_sizes"]), 80)
        ax_fit.plot(x, fit["delta_infinity_fit"] + fit["coefficient"] * x,
                    color=color, ls="--", lw=1.4)
        ax_fit.plot(0, fit["delta_infinity_fit"], marker="s", color=color, ms=5, clip_on=False)
        ax_fit.plot(0, bulk[U], marker="*", color=color, ms=11, clip_on=False)
    ax_log.set(xlabel=r"$\ln L$", ylabel=r"$\ln(\Delta/t)$", title="A. Finite-size dependence")
    ax_log.legend(frameon=False, fontsize=9, loc="lower left", bbox_to_anchor=(0, 0.06))
    ax_log.grid(alpha=0.2)
    ax_fit.set(xlabel=r"$1/L$", ylabel=r"$\Delta/t$", title=r"B. Diagnostic fit: $\Delta_L=\Delta_\infty+a/L$")
    ax_fit.axvline(0, lw=0.7, color="#888888")
    ax_fit.grid(alpha=0.2)
    ax_fit.legend(handles=[Line2D([], [], marker="o", color="#555555", ls="none", label="Real-space SCF"),
                           Line2D([], [], color="#555555", ls="--", label=f"Fit: largest {plan['fit_last']} sizes"),
                           Line2D([], [], marker="s", color="#555555", ls="none", label="Fitted intercept"),
                           Line2D([], [], marker="*", color="#555555", ls="none", ms=10, label="Infinite-lattice BCS")],
                  frameon=False, fontsize=8, loc="upper right", bbox_to_anchor=(1, 0.8))
    fig.suptitle("Clean square lattice | finite-size analysis", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(output / "finite_size.png")
    plt.close(fig)


def environment_check():
    import scipy
    import matplotlib
    print(f"ENV_OK Python {sys.version.split()[0]}, NumPy {np.__version__}, "
          f"SciPy {scipy.__version__}, Matplotlib {matplotlib.__version__}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check-env")
    p = sub.add_parser("prepare", help="Create a new immutable run plan.")
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--preset", choices=PRESETS, default="local")
    p.add_argument("--sizes", nargs="+", type=int)
    p.add_argument("--U", nargs="+", type=float)
    p.add_argument("--fit-last", type=int, default=3)
    p.add_argument("--mix", type=float, default=0.8)
    p.add_argument("--atol", type=float, default=1e-10)
    p.add_argument("--rtol", type=float, default=1e-9)
    p.add_argument("--max-iter", type=int, default=500)
    p.add_argument("--seed", type=float, default=0.2)
    for name in ("case", "run", "status", "analyze", "replot", "count"):
        p = sub.add_parser(name)
        p.add_argument("--run-dir", type=Path, required=True)
        if name == "case":
            p.add_argument("--index", type=int, required=True)
        if name == "status":
            p.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    if args.command == "check-env":
        environment_check()
    elif args.command == "prepare":
        prepare(args)
    elif args.command == "case":
        run_case(args.run_dir, args.index)
    elif args.command == "run":
        for case in read_plan(args.run_dir)["cases"]:
            run_case(args.run_dir, case["index"])
    elif args.command == "status":
        status(args.run_dir, args.require_complete)
    elif args.command == "analyze":
        analyze(args.run_dir)
    elif args.command == "replot":
        replot(args.run_dir)
    elif args.command == "count":
        print(len(read_plan(args.run_dir)["cases"]))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, OSError, KeyError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2)
