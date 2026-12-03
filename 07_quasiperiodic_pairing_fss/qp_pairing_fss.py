#!/usr/bin/env python3
"""Fibonacci size sweep for onsite s-wave pairing with an AA potential along x.

Square lattice, periodic boundaries, t=1, mu=T=0, no Hartree term.
Use --help for the local and PBS workflow.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from time import perf_counter
from typing import NamedTuple

# These must be set before importing NumPy or SciPy.
for _variable in (
    "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
    "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_variable] = os.environ.get("QP_BLAS_THREADS", "1")

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import brentq


VERSION = 1
PRESETS = {"pilot": (13, 21, 34), "hpc": (34, 55, 89, 144)}
DEFAULT_U = (1.5, 3.0)
DEFAULT_V = (1.8, 2.0, 2.2)
SEED = 0.2
ATOL, RTOL = 1e-10, 1e-9
AMPLITUDE_FLOOR = 100 * ATOL
EPS = np.finfo(float).eps


class Solution(NamedTuple):
    delta: np.ndarray
    iterations: int
    residual: float
    qp_gap: float
    filling: float
    seconds: float


def fibonacci_numerator(L: int) -> int:
    """Return p for the periodic approximant beta_L=p/L, L=F_n."""
    p, denominator = 1, 2
    while denominator < L:
        p, denominator = denominator, p + denominator
    if denominator != L or L < 5:
        raise ValueError(f"L={L} is unsupported. Use 5, 8, 13, 21, 34, 55, 89, 144, 233, ...")
    return p


def cosine_potential(L: int, V: float, phi: float) -> np.ndarray:
    p = fibonacci_numerator(L)
    # Compute the phase modulo the finite period before taking the cosine.
    theta = 2 * np.pi * ((p * np.arange(L)) % L) / L + phi
    return -V * np.cos(theta)


def clean_bcs(L: int, U: float) -> tuple[float, float]:
    """Gap and filling of the clean finite square lattice at the same L and U."""
    dispersion = -2 * np.cos(2 * np.pi * np.arange(L) / L)
    xi = dispersion[:, None] + dispersion[None, :]

    def equation(d):
        return U * np.mean(0.5 / np.hypot(xi, d)) - 1

    if equation(AMPLITUDE_FLOOR) <= 0.0:
        raise ValueError(
            f"L={L}, U/t={U:g}: the finite clean BCS gap is zero or below "
            f"{AMPLITUDE_FLOOR:g} t. Choose a larger U for this normalized sweep."
        )
    d = brentq(equation, AMPLITUDE_FLOOR, max(1.0, U), xtol=5e-14)
    return float(d), float(np.mean(1 - xi / np.hypot(xi, d)))


def iterate(update, size: int, mix: float, max_iter: int) -> Solution:
    start = perf_counter()
    delta = np.full(size, SEED)
    for step in range(1, max_iter + 1):
        rhs, qp_gap, filling = update(delta)
        if not np.all(np.isfinite(rhs)):
            raise RuntimeError(f"Nonfinite pairing update at iteration {step}.")
        resid = float(np.max(np.abs(rhs - delta)))
        if resid <= ATOL + RTOL * float(np.max(np.abs(delta))):
            return Solution(delta, step, resid, qp_gap, filling, perf_counter() - start)
        delta += mix * (rhs - delta)
    raise RuntimeError(
        f"Did not converge in {max_iter} steps (max residual/t={resid:.3e}). "
        "Check the job log; use a new run with higher --max-iter or lower --mix if needed."
    )


def solve_mixed(W: np.ndarray, U: float, mix: float, max_iter: int) -> Solution:
    """Exact block reduction for the y-invariant, real pairing branch."""
    L = W.size
    x = np.arange(L)
    nxt = (x + 1) % L

    # q_y and -q_y contribute identical real blocks; sum each pair with weight 2.
    m = np.arange(L // 2 + 1)
    multiplicity = np.where((m == 0) | (2 * m == L), 1, 2)
    shifts = -2 * np.cos(2 * np.pi * m / L)

    B = np.zeros((2 * L, 2 * L), order="F")
    B[x, nxt] = B[nxt, x] = -1.0
    B[x + L, nxt + L] = B[nxt + L, x + L] = 1.0

    def update(delta):
        B[x, x + L] = B[x + L, x] = delta
        F = np.zeros(L)
        filling = 0.0
        qp_gap = float("inf")
        for shift, weight in zip(shifts, multiplicity):
            B[x, x] = W + shift
            B[x + L, x + L] = -B[x, x]
            E, vectors = eigh(B, driver="evd", check_finite=False)
            u, v = vectors[:L], vectors[L:]
            signs = np.sign(E)
            signs[np.abs(E) <= 32 * EPS * max(1.0, np.max(np.abs(E)))] = 0.0
            # Signed-spectrum form of U sum_{q_y,n:E>0} u*v / L.
            F += weight * np.einsum("in,in,n->i", u, v, signs)
            # Per-spin occupation (1-sgn(E))/2; include both spins.
            filling += weight * np.einsum("in,in,n->", u, u, 1 - signs)
            qp_gap = min(qp_gap, float(np.min(np.abs(E))))
        return (U / (2 * L)) * F, qp_gap, float(filling / L**2)

    return iterate(update, L, mix, max_iter)


def solve_dense_control(W: np.ndarray, U: float) -> Solution:
    """Small real-space reference. Use the positive branch and full 2D lattice."""
    L = W.size
    N = L**2
    i = np.arange(N)
    x, y = i % L, i // L
    h = np.diag(W[x])
    right, up = (x + 1) % L + L * y, x + L * ((y + 1) % L)
    h[i, right] = h[right, i] = h[i, up] = h[up, i] = -1.0
    B = np.zeros((2 * N, 2 * N), order="F")
    B[:N, :N], B[N:, N:] = h, -h

    def update(delta):
        B[i, i + N] = B[i + N, i] = delta
        E, vectors = eigh(B, driver="evd", check_finite=False)
        pos = E > 1e-13
        if pos.sum() != N:
            raise RuntimeError("The dense validation case should be gapped.")
        u, v = vectors[:N, pos], vectors[N:, pos]
        rhs = U * np.einsum("in,in->i", u, v)
        return rhs, float(E[pos].min()), float(2 * np.sum(v**2) / N)

    return iterate(update, N, mix=0.8, max_iter=500)


def validate():
    L, U, V = 13, 3.0, 2.0
    clean, clean_filling = clean_bcs(L, U)
    unmodulated = solve_mixed(np.zeros(L), U, 0.8, 500)
    W = cosine_potential(L, V, 0.0)
    dense = solve_dense_control(W, U)
    mixed = solve_mixed(W, U, 0.8, 500)
    errors = {
        "clean max pairing error/t (mixed vs finite BCS)":
            float(np.max(np.abs(unmodulated.delta - clean))),
        "clean filling error (mixed vs finite BCS)":
            abs(unmodulated.filling - clean_filling),
        "modulated max pairing error/t (mixed vs dense)":
            float(np.max(np.abs(np.tile(mixed.delta, L) - dense.delta))),
        "modulated excitation gap error/t (mixed vs dense)":
            abs(mixed.qp_gap - dense.qp_gap),
        "modulated filling error (mixed vs dense)":
            abs(mixed.filling - dense.filling),
    }
    for name, value in errors.items():
        print(f"{name}: {value:.3e}")
    if max(errors.values()) > 2e-8:
        raise RuntimeError("Validation failed.")
    print(f"PASS: L=13, U/t=3, V/t=2; mean |Delta|/t={np.mean(np.abs(mixed.delta)):.8f}")


def measure(solution: Solution, case: dict, V: float, phi: float) -> dict:
    d = np.abs(solution.delta)
    maximum = float(d.max())
    mean = float(d.mean())
    L = case["L"]
    # Below this scale shape and normalized ratio are not reported.
    resolved = maximum > AMPLITUDE_FLOOR
    ipr = None
    if resolved:
        squared = (d / maximum)**2
        p = squared / squared.sum()
        ipr = float(np.dot(p, p))
    return {
        "L": L, "beta_numerator": case["beta_numerator"],
        "U_over_t": case["U_over_t"], "V_over_t": V, "phi_rad": phi,
        "delta_mean_over_t": mean, "delta_min_over_t": float(d.min()),
        "delta_max_over_t": maximum, "delta_clean_over_t": case["delta_clean_over_t"],
        "R_delta": mean / case["delta_clean_over_t"] if resolved else None,
        "IPR_delta": ipr,
        "effective_columns": 1 / ipr if ipr is not None else None,
        "f_delta": 1 / (L * ipr) if ipr is not None else None,
        "pairing_resolved": resolved,
        "qp_gap_over_t": solution.qp_gap, "filling": solution.filling,
        "clean_filling": case["clean_filling"], "iterations": solution.iterations,
        "max_residual_over_t": solution.residual, "seconds": solution.seconds,
    }


def write_json(path: Path, payload: dict):
    """A completed JSON file becomes visible only after the write finishes."""
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as stream:
        tmp = Path(stream.name)
        try:
            json.dump(payload, stream, indent=2, allow_nan=False)
            stream.write("\n")
        except Exception:
            stream.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        if path.exists():
            raise FileExistsError(path)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def prepare(args):
    sizes = sorted(set(args.sizes or PRESETS[args.preset]))
    U_values, V_values = sorted(set(args.U)), sorted(set(args.V))
    if any(not math.isfinite(U) or U <= 0 for U in U_values):
        raise ValueError("All U/t values must be finite and positive.")
    if any(not math.isfinite(V) or V < 0 for V in V_values):
        raise ValueError("All V/t values must be finite and nonnegative.")
    if not math.isfinite(args.phi) or not 0 < args.mix <= 1 or args.max_iter < 1:
        raise ValueError("Use finite phi, 0 < mix <= 1, and positive max-iter.")
    settings = {
        "U_over_t": U_values, "V_over_t": V_values, "phi_rad": args.phi,
        "mix": args.mix, "max_iter": args.max_iter, "atol": ATOL, "rtol": RTOL,
        "seed_over_t": SEED, "mu_over_t": 0.0, "kBT_over_t": 0.0,
    }
    cases = []
    for L in sizes:
        p = fibonacci_numerator(L)
        for U in U_values:
            d, n = clean_bcs(L, U)
            cases.append({
                "index": len(cases) + 1, "L": L, "beta_numerator": p,
                "U_over_t": U, "delta_clean_over_t": d, "clean_filling": n,
            })
    args.run_dir.mkdir(parents=True, exist_ok=False)
    (args.run_dir / "cases").mkdir()
    write_json(args.run_dir / "plan.json", {"version": VERSION, "settings": settings, "cases": cases})
    print(f"Prepared {len(cases)} jobs, {len(cases) * len(V_values)} points | {args.run_dir}")
    print(f"L={sizes}; U/t={U_values}; V/t={V_values}; PBS indices 1-{len(cases)}.")


def load_plan(run_dir: Path):
    raw = (run_dir / "plan.json").read_bytes()
    plan = json.loads(raw)
    if plan.get("version") != VERSION:
        raise ValueError(f"Incompatible plan version in {run_dir}.")
    return plan, hashlib.sha256(raw).hexdigest()


def read_completed(run_dir: Path, index: int, digest: str):
    path = run_dir / "cases" / f"case_{index:03d}.json"
    if not path.exists():
        return None
    result = json.loads(path.read_text(encoding="utf-8"))
    if result["index"] != index or result["plan_sha256"] != digest:
        raise ValueError(f"Result does not match the plan: {path}")
    return result["rows"]


def run_case(run_dir: Path, plan: dict, digest: str, index: int):
    if not 1 <= index <= len(plan["cases"]):
        raise ValueError(f"Case index out of range: {index}.")
    if read_completed(run_dir, index, digest) is not None:
        print(f"Case {index:03d} already complete.")
        return
    config, case = plan["settings"], plan["cases"][index - 1]
    L, U, phi = case["L"], case["U_over_t"], config["phi_rad"]
    rows = []
    for V in config["V_over_t"]:
        print(f"Case {index:03d} | L={L}, U/t={U:g}, V/t={V:g}, phi={phi:g}", flush=True)
        solution = solve_mixed(cosine_potential(L, V, phi), U, config["mix"], config["max_iter"])
        row = measure(solution, case, V, phi)
        rows.append(row)
        summary = (
            f"R={row['R_delta']:.6f}, f={row['f_delta']:.6f}"
            if row["pairing_resolved"] else "pairing below numerical reporting floor"
        )
        print(f"  {summary} | {solution.iterations} iter | {solution.seconds:.2f} s", flush=True)
    write_json(run_dir / "cases" / f"case_{index:03d}.json",
               {"index": index, "plan_sha256": digest, "rows": rows})


def load_rows(run_dir: Path):
    plan, digest = load_plan(run_dir)
    rows, missing = [], []
    for case in plan["cases"]:
        index = case["index"]
        result = read_completed(run_dir, index, digest)
        if result is None:
            missing.append(index)
        else:
            rows.extend(result)
    return plan, rows, missing


def plot_results(rows: list[dict], config: dict, output: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter

    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(7.7, 6.0), layout="constrained")
    fig.suptitle(
        "Finite-size scaling of quasiperiodic pairing\n"
        + rf"$\beta_L=F_{{n-1}}/F_n,\quad \phi={config['phi_rad']:g},\quad \mu=T=0$",
        fontsize=14,
    )
    V_values, U_values = config["V_over_t"], config["U_over_t"]
    colors = ("#0072B2", "#C23342", "#007D62", "#8856A7", "#93632B")
    markers = ("o", "s", "^", "D", "P")
    styles = ("-", "--", "-.", ":")
    handles = [
        Line2D([], [], color=colors[j % len(colors)], marker=markers[j % len(markers)], lw=1.6,
               label=fr"$V/t={V:g}$")
        for j, V in enumerate(V_values)
    ] + [
        Line2D([], [], color="#222222", ls=styles[i % len(styles)], lw=1.6,
               label=fr"$U/t={U:g}$")
        for i, U in enumerate(U_values)
    ] + [Line2D([], [], color="0.5", ls=":", lw=1, label="Clean reference")]
    for axis, field in zip(axes, ("R_delta", "f_delta")):
        axis.axhline(1, color="0.5", ls=":", lw=1)
        for j, V in enumerate(V_values):
            for i, U in enumerate(U_values):
                group = sorted((r for r in rows if r["V_over_t"] == V and r["U_over_t"] == U),
                               key=lambda r: r["L"])
                axis.plot(
                    [r["L"] for r in group],
                    [np.nan if r[field] is None else r[field] for r in group],
                    color=colors[j % len(colors)], ls=styles[i % len(styles)],
                    lw=1.55, marker=markers[j % len(markers)], ms=4,
                )
        axis.set_axisbelow(True)
        axis.grid(axis="y", alpha=0.22)
    axes[0].set_ylabel(r"$R_\Delta=\overline{|\Delta|}/\Delta_{\rm clean}$")
    axes[0].legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.01),
                   frameon=False, ncol=min(4, len(handles)))
    axes[1].set_ylabel(r"$f_\Delta=N_{\rm eff}/L$")
    axes[1].set_xlabel(r"Fibonacci side length $L$")
    axes[1].set_xscale("log")
    axes[1].xaxis.set_major_locator(FixedLocator(sorted({r["L"] for r in rows})))
    axes[1].xaxis.set_major_formatter(ScalarFormatter())
    axes[1].xaxis.set_minor_formatter(NullFormatter())
    fig.savefig(output, dpi=180)
    plt.close(fig)


def collect(args):
    rows = []
    config = None
    for run_dir in [args.run_dir, *args.extra_run_dir]:
        plan, portion, missing = load_rows(run_dir)
        if missing:
            raise ValueError(f"Cases not complete in {run_dir}: {missing}")
        if config is not None and config != plan["settings"]:
            raise ValueError("Combine only runs with the same U, V, phi and solver settings.")
        config = plan["settings"]
        rows.extend(portion)
    keys = [(r["L"], r["U_over_t"], r["V_over_t"]) for r in rows]
    if len(set(keys)) != len(keys):
        raise ValueError("The requested runs contain duplicate points.")
    rows.sort(key=lambda r: (r["L"], r["U_over_t"], r["V_over_t"]))
    destination = args.output_dir or (args.run_dir / "analysis")
    destination.mkdir(parents=True, exist_ok=False)
    with (destination / "summary.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot_results(rows, config, destination / "qp_pairing_fss.png")
    print(f"Saved {len(rows)} points: {destination}/summary.csv and qp_pairing_fss.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("validate", help="Check small dense and clean references.")
    plan = commands.add_parser("prepare", help="Create a new run plan; no BdG diagonalization.")
    plan.add_argument("--preset", choices=PRESETS, default="pilot")
    plan.add_argument("--sizes", nargs="+", type=int, help="Override the Fibonacci sizes.")
    plan.add_argument("--U", nargs="+", type=float, default=DEFAULT_U)
    plan.add_argument("--V", nargs="+", type=float, default=DEFAULT_V)
    plan.add_argument("--phi", type=float, default=0.0)
    plan.add_argument("--mix", type=float, default=0.8)
    plan.add_argument("--max-iter", type=int, default=500)
    local = commands.add_parser("run-local", help="Solve all cases in an existing plan serially.")
    case = commands.add_parser("case", help="Solve one case in an existing plan.")
    case.add_argument("--index", type=int, required=True, help="PBS index, starting at 1.")
    status = commands.add_parser("status", help="List completed and missing case indices.")
    analysis = commands.add_parser("collect", help="Write one CSV and one two-panel plot.")
    analysis.add_argument("--extra-run-dir", type=Path, action="append", default=[])
    analysis.add_argument("--output-dir", type=Path, help="Write to a new directory.")
    for command in (plan, local, case, status, analysis):
        command.add_argument("--run-dir", type=Path, required=True)

    args = parser.parse_args()
    try:
        if args.command == "validate":
            validate()
        elif args.command == "prepare":
            prepare(args)
        elif args.command == "status":
            prepared, _, missing = load_rows(args.run_dir)
            count = len(prepared["cases"])
            print(f"{count - len(missing)}/{count} complete" +
                  (f" | missing indices: {missing}" if missing else ""))
        elif args.command == "collect":
            collect(args)
        else:
            prepared, digest = load_plan(args.run_dir)
            indices = [args.index] if args.command == "case" else range(1, len(prepared["cases"]) + 1)
            for index in indices:
                run_case(args.run_dir, prepared, digest, index)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
