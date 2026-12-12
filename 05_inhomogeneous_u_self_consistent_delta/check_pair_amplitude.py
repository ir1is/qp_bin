#!/usr/bin/env python3
"""Audit the local pair amplitude and dependence on the initial field in example 05."""
import argparse
import csv
import json
from pathlib import Path

import self_consistent_u_step as sc  # imports 03 and sets BLAS threads before NumPy
import numpy as np
from scipy.linalg import eigh, null_space


def corr(a, b):
    a, b = a.ravel() - a.mean(), b.ravel() - b.mean()
    den = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / den) if den > 1e-14 else None


def save_csv(path, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("x", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def grand(h, U, d):
    """Zero-temperature grand potential (t=1), up to a common constant; complex d allowed."""
    D = np.diag(d)
    E = eigh(np.block([[h, D], [D.conj().T, -h]]), eigvals_only=True, check_finite=False)
    return np.sum(abs(d)**2/U) - E[len(d):].sum()


def curvature(h, U, d, E, u, v, label):
    """Full static Hessian at a gapped real stationary point; see the accompanying README."""
    n = len(d)
    ep, em = E[n:], E[:n]
    if ep[0] < 1e-8 or em[-1] > -1e-8:
        raise ValueError("Curvature test requires a spectrally gapped stationary point.")
    rows = []
    for channel, sign in (("amplitude", 1), ("phase", -1)):
        H = np.diag(2/U)
        # Sum over positive/negative mode pairs in small blocks.
        for a in range(0, n, 8):
            s = slice(a, min(a+8,n))
            c = (u[:,n:][:,s,None]*v[:,None,:n] + sign*v[:,n:][:,s,None]*u[:,None,:n])
            c /= np.sqrt(ep[s,None] - em[None,:])[None,:,:]
            m = c.reshape(n,-1)
            H -= 2*(m @ m.T)
        if channel == "phase":
            # A common phase is arbitrary: project out the direction i*d.
            basis = null_space(d.reshape(1,-1))
            null_error = np.linalg.norm(H @ d)/np.linalg.norm(d)
            vals, vecs = eigh(basis.T @ H @ basis)
            direction = 1j*(basis @ vecs[:,0])
        else:
            null_error = None
            vals, vecs = eigh(H)
            direction = vecs[:,0]
        # Verify the predicted softest direction with actual energies, independent of the Hessian.
        step = 0.003
        fd = (grand(h,U,d+step*direction) + grand(h,U,d-step*direction) - 2*grand(h,U,d))/step**2
        if abs(fd-vals[0]) > 1e-4 or (null_error is not None and null_error > 2e-7):
            raise RuntimeError(f"{label} {channel}: energy/curvature check failed.")
        rows.append(dict(start=label, channel=channel, min_curvature=float(vals[0]),
                         finite_difference=float(fd), negative_directions=int(np.sum(vals < -1e-7)),
                         global_phase_null_error=null_error))
    return rows


def plot(out, cols, L):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 1, figsize=(7.1, 5.2), sharex=True, layout="constrained",
                             gridspec_kw={"height_ratios": [1.35, 1]})
    for key, color, ls in (("step", "#007570", "-"), ("reduced_step", "#b25200", "--")):
        rows = [r for r in cols if r["case"] == key]
        x = [r["x"] for r in rows]
        us = [rows[0]["U_over_t"],rows[-1]["U_over_t"]]
        lab = f"U/t = {us[0]:g}, {us[1]:g}"
        axes[0].plot(x,[r["F"] for r in rows],ls+"o",ms=3.5,color=color,label=lab)
        axes[0].hlines([rows[0]["F_hom"],rows[-1]["F_hom"]], [-.5,L/2-.5],
                       [L/2-.5,L-.5],color=color,linestyle=":",lw=1.5)
        axes[1].plot(x,[r["F_minus_hom"] for r in rows],ls+"o",ms=3.5,color=color)
    axes[0].plot([],[],":",color="0.35",label="Homogeneous finite-lattice reference")
    axes[0].legend(frameon=False,fontsize=9)
    axes[0].set_ylabel(r"Pair amplitude $F(x)$")
    axes[1].set(ylabel=r"$F(x)-F_{\rm hom}$",xlabel="Lattice column x")
    axes[1].axhline(0,color="0.45",lw=.8)
    for ax in axes:
        ax.axvline(L/2-.5,color="0.6",lw=.8)
        ax.set_xlim(-.5,L-.5)
        ax.grid(axis="y", alpha=.18)
    fig.suptitle(f"Local pair amplitude across an interaction step  |  L = {L}")
    fig.savefig(out/"F_profile.png", dpi=200)
    plt.close(fig)


def run(args):
    L, left, right = args.L, args.u_left, args.u_right
    if L < 4 or L % 2 or not (np.isfinite(left) and np.isfinite(right) and left > right > 0):
        raise ValueError("Require even L>=4 and finite U_left > U_right > 0.")
    if min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Supply unique, nonnegative random seeds.")
    args.out.mkdir(parents=True, exist_ok=False)
    n = L**2
    h = sc.normal_matrix(L)
    normal_sum = np.sum(abs(eigh(h,eigvals_only=True)))
    xx = np.tile(np.arange(L),L)
    U = np.where(xx < L//2,left,right)
    mid, half = (left+right)/2, (left-right)/2
    starts, cols, sites, curves, arrays = [], [], [], [], {}
    refs = {}

    def trial(group, name, U, initial, seed=None, mix=sc.MIX, baseline=None, profile=False, hessian=False):
        z = initial.reshape(L,L)
        info = dict(case=group, start=name, seed=seed, mix=mix, U_left=U[0], U_right=U[-1],
                    corr_initial_U=corr(initial,U), corr_initial_x=corr(z,np.roll(z,1,1)),
                    corr_initial_y=corr(z,np.roll(z,1,0)))
        try:
            d, steps, resid, _, _ = sc.solve_pairing(h,U,initial=initial,mix=mix)
        except RuntimeError as err:
            starts.append(dict(**info,status="failed",reason=str(err)))
            print(f"{group}/{name}: {err}",flush=True)
            return None
        E, u, v = sc.bdg_eigenpairs(h,d)
        pos = E > 0
        if pos.sum() != n:
            raise RuntimeError("Unexpected BdG spectrum.")
        F = np.einsum("ij,ij->i",u[:,pos],v[:,pos])
        for k in (U[0], U[-1]):
            if k not in refs:
                refs[k] = sc.finite_bcs_gap(L,float(k))/k
        reference = np.where(xx < L//2,refs[U[0]],refs[U[-1]])
        # Only one global sign may be aligned. All local sign changes survive.
        sign = (-1 if d @ baseline["d"] < 0 else 1) if baseline is not None else (1 if d.sum()>=0 else -1)
        d0, F0 = sign*d, sign*F
        omg = float((np.sum(d*d/U) - E[pos].sum() + normal_sum)/n)
        err = float(np.max(abs(U*F-d)))
        if err > sc.ATOL + sc.RTOL*np.max(abs(d)) + 1e-12:
            raise RuntimeError("Fresh eigenvectors do not reproduce the converged field.")
        result = dict(d=d0, F=F0, omega=omg)
        info.update(status="converged",iterations=steps,residual_t=resid,check_residual_t=err,global_sign=sign,
                    energy_vs_normal_per_site_t=omg, min_gap_t=float(E[pos].min()),
                    max_y_spread_t=float(np.ptp(d0.reshape(L,L),axis=0).max()))
        if baseline is not None:
            info.update(max_delta_difference_t=float(np.max(abs(d0-baseline["d"]))),
                        max_F_difference=float(np.max(abs(F0-baseline["F"]))),
                        energy_vs_uniform_start_per_site_t=omg-baseline["omega"])
        if np.all(U == U[0]):
            info["max_F_minus_BCS"] = float(np.max(abs(F0-reference)))
            info["max_delta_minus_BCS_t"] = float(np.max(abs(d0-U*reference)))
            if info["max_delta_minus_BCS_t"] > 2e-7:
                raise RuntimeError("Homogeneous lattice does not reproduce finite-momentum BCS.")
        starts.append(info)
        arrays[group+"__"+name] = np.stack([initial,d,F]) # raw signs; [initial, final, measured F]
        if profile:
            f = F0.reshape(L,L)
            for x in range(L):
                cols.append(dict(case=group, x=x, U_over_t=U[x], F=float(f[:,x].mean()),
                                 F_hom=reference[x], F_minus_hom=float(f[:,x].mean()-reference[x])))
            if group == "step":
                for i in range(n):
                    sites.append(dict(x=i%L,y=i//L,U_over_t=U[i],delta_over_t=d0[i],
                                      F=F0[i],F_hom=reference[i],F_minus_hom=F0[i]-reference[i]))
        if hessian and not args.skip_curvature:
            curves.extend(curvature(h,U,d,E,u,v,name))
        print(f"{group}/{name}: {steps} iterations, residual/t={err:.2g}, energy/Nt={omg:.10f}", flush=True)
        return result

    base = trial("step","uniform",U,sc.initial_field(n),profile=True,hessian=True)
    if base is None:
        raise RuntimeError("Uniform baseline did not converge.")
    # Check the shipped iteration record when its exact inputs match.
    archive = Path(__file__).with_name("self_consistent_u_step_L16_rerun_iterations.json")
    if (L,left,right) == (16,3,2) and archive.exists():
        old = json.loads(archive.read_text(encoding="utf-8"))["iterations"][-1]["sites"]
        for key, ref in (("pair_amplitude",base["F"]),("delta_in_over_t",base["d"])):
            np.testing.assert_allclose(old[key],ref,atol=5e-9,rtol=0)
    for k in args.seeds:
        for kind in ("positive","signed"):
            trial("step",f"{kind}_{k}",U,sc.initial_field(n,kind,k),k,baseline=base)
    trial("step","signed_half_mix",U,sc.initial_field(n,"signed",args.seeds[0]),
          args.seeds[0],mix=.4,baseline=base)
    # A sign wall across y, independent of the interaction step along x; stress test, not iid.
    wall = np.repeat(np.where(np.arange(L)<L//2,.2,-.2),L)
    trial("step","pi_wall_y",U,wall,baseline=base,hessian=True)
    trial("step","pi_wall_y_noisy",U,wall+.01*np.random.default_rng(42).standard_normal(n),42,baseline=base)
    rand = sc.initial_field(n,"positive",args.seeds[0])
    trial("reduced_step","iid",np.where(xx < L//2,mid+half/5,mid-half/5),rand,args.seeds[0],profile=True)
    for label, k in (("clean_left",left),("clean_right",right)):
        trial(label,"iid",np.full(n,k),rand,args.seeds[0],profile=True)
    save_csv(args.out/"multistart.csv",starts)
    save_csv(args.out/"F_columns.csv",cols)
    save_csv(args.out/"F_sites.csv",sites)
    if curves:
        save_csv(args.out/"curvature.csv",curves)
    np.savez_compressed(args.out/"fields.npz",**arrays)
    if any(row["status"] != "converged" for row in starts):
        raise RuntimeError(f"Unconverged start(s) recorded in {args.out}/multistart.csv.")
    plot(args.out,cols,L)
    print("\n x       F_BdG       F_hom    difference")
    for r in cols:
        if r["case"] == "step":
            print(f"{r['x']:2d}  {r['F']:10.7f}  {r['F_hom']:10.7f}  {r['F_minus_hom']:+11.7f}")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True,help="New output directory; existing results are kept.")
    p.add_argument("--L",type=int,default=16)
    p.add_argument("--u-left",type=float,default=3)
    p.add_argument("--u-right",type=float,default=2)
    p.add_argument("--seeds",type=int,nargs="+",default=[17,23,37,53,71,89])
    p.add_argument("--skip-curvature",action="store_true",help="Skip Hessian and finite-difference checks.")
    try:
        run(p.parse_args())
    except (OSError,ValueError,RuntimeError) as err:
        p.exit(2,f"{err}\n")
