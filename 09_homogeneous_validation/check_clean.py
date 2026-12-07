#!/usr/bin/env python3
"""Check the real-space BdG iteration against finite-lattice references (t=1)."""
import argparse
import csv
from pathlib import Path

import qp_pairing_2d as qp  # sets BLAS thread count before importing NumPy
from qp_pairing_fss import ATOL, RTOL, clean_bcs
import numpy as np

from clean_reference import dispersion, positive_branch, uniform_update


SITE_TOL = 2e-8       # agreement of the converged field with the finite BCS root
STEP_TOL = 2e-10      # comparison of two calculations at the same input


def seeds(L, d_ref, keys, signed):
    n = L**2
    yield 'fixed_point', np.full(n, d_ref)
    yield 'uniform_0p2', np.full(n, 0.2)
    # All sites positive; spatial mean equals d_ref before any diagonalization.
    wave = 1 + 0.5 * np.cos(2 * np.pi * np.arange(L) / L)
    yield 'same_mean_wave', d_ref * np.tile(wave, L)
    for k in keys:
        yield f'random_{k}', np.random.default_rng(k).uniform(0.02, 0.8, n)
    if signed:
        yield 'negative_fixed', np.full(n, -d_ref)
        for k in keys:
            yield f'signed_{k}', np.random.default_rng(k).uniform(-0.8, 0.8, n)


def write_csv(path, rows):
    with path.open('x', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def audit_seed(args, name, initial, ref, ref_n, xi):
    """Observe the original iteration without modifying either its input or output."""
    L, U = args.L, args.U
    ref_gap = np.min(np.hypot(xi, ref))
    uniform_seed = np.all(initial == initial[0])
    d_k = float(initial[0])  # independent momentum trajectory for uniform starts only
    expected_next = last_rhs = None
    history = []
    uniform_err = step_err = first_F_error = 0.0
    # This first-step reference applies even to a nonuniform or sign-changing seed.
    f0, e0, n0, _ = positive_branch(L, initial)

    def observe(m, delta, rhs, gap, filling):
        nonlocal d_k, expected_next, uniform_err, step_err, first_F_error, last_rhs
        if m == 1:
            first_F_error = np.max(np.abs(rhs/U-f0))
            step_err = max(np.max(np.abs(delta-initial)), first_F_error,
                           abs(gap-e0), abs(filling-n0))
        else:
            step_err = max(step_err, np.max(np.abs(delta-expected_next)))
        expected_next = delta + args.mix * (rhs-delta)
        if uniform_seed:
            rhs_k, gap_k, n_k = uniform_update(xi, d_k, U)
            uniform_err = max(uniform_err, np.max(np.abs(delta-d_k)),
                              np.max(np.abs(rhs/U-rhs_k/U)), abs(gap-gap_k), abs(filling-n_k))
            d_k += args.mix * (rhs_k-d_k)
        sign = 1 if delta.mean() >= 0 else -1
        r = float(np.max(np.abs(rhs-delta)))
        stop = ATOL + RTOL * float(np.abs(delta).max())
        history.append(dict(start=name, evaluation=m, mean_abs_delta=np.abs(delta).mean(),
                            mean_aligned_F=sign*rhs.mean()/U, field_range=np.ptp(delta),
                            max_bcs_error=np.max(np.abs(sign*delta-ref)),
                            residual=r, stopping_tolerance=stop, residual_over_tolerance=r/stop))
        last_rhs = rhs

    solution = qp.solve_full(np.zeros((L, L)), U, args.mix, args.max_iter,
                             initial=initial, observe=observe)
    delta = solution.delta
    sign = 1 if delta.mean() >= 0 else -1
    F, gap, filling, sum_E = positive_branch(L, delta)
    local_error = np.max(np.abs(sign*delta-ref))
    pair_error = np.max(np.abs(sign*F-ref/U))
    spectral_error = max(np.max(np.abs(F-last_rhs/U)), abs(gap-solution.qp_gap),
                         abs(filling-solution.filling))
    # Difference in mean-field grand potential per site; common Tr(h) cancels.
    omega = np.mean(delta**2)/U - sum_E/L**2
    omega_ref = ref**2/U - np.mean(np.hypot(xi, ref))
    sound_step = (max(step_err, uniform_err, spectral_error) <= STEP_TOL
                  and history[-1]['residual_over_tolerance'] <= 1
                  and (name not in ('fixed_point','negative_fixed') or solution.iterations == 1))
    clean = max(local_error, pair_error, abs(gap-ref_gap), abs(filling-ref_n)) <= SITE_TOL
    status = 'PASS' if sound_step and clean else 'FAIL'
    if sound_step and not clean and name.startswith('signed_'):
        status = 'OTHER_BRANCH'
    summary = dict(start=name,status=status,evaluations=solution.iterations,
                   clean_delta=ref,clean_F=ref/U,max_bcs_error=local_error,
                   max_F_error=pair_error,residual=solution.residual,qp_gap=gap,filling=filling,
                   initial_F_error=first_F_error,initial_F_range=float(np.ptp(f0)),
                   first_step_or_mixing_error=step_err,
                   uniform_path_error=uniform_err if uniform_seed else None,
                   final_spectral_check_error=spectral_error,
                   omega_minus_clean_per_site=omega-omega_ref,detail='')
    return summary, history, delta, F


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--L', type=int, default=16)
    p.add_argument('--U', type=float, default=1.5)
    p.add_argument('--seeds', type=int, nargs='*', default=[17,42,73])
    p.add_argument('--mix', type=float, default=0.8)
    p.add_argument('--max-iter', type=int, default=500)
    p.add_argument('--signed', action='store_true', help='also explore initial sign textures')
    p.add_argument('--print-iterations', metavar='START', help='e.g. uniform_0p2 or random_17')
    p.add_argument('--no-plots', action='store_true')
    p.add_argument('--out', type=Path, required=True, help='new directory; never overwritten')
    a = p.parse_args()
    if (a.L < 4 or not np.isfinite(a.U) or a.U <= 0 or not 0 < a.mix <= 1
            or a.max_iter < 1 or any(k < 0 for k in a.seeds)):
        p.error('Use L>=4, U>0, 0<mix<=1, positive max-iter and nonnegative seeds.')
    try:
        ref, ref_n = clean_bcs(a.L, a.U)
        starts = dict(seeds(a.L, ref, sorted(set(a.seeds)), a.signed))
        if a.print_iterations and a.print_iterations not in starts:
            p.error('Unknown start. Choose from: ' + ', '.join(starts))
        a.out.mkdir(parents=True, exist_ok=False)
    except (ValueError, OSError) as exc:
        p.exit(2, f'{exc}\n')
    xi = dispersion(a.L)
    print(f'L={a.L}, U/t={a.U:g}, V=0 | finite BCS: Delta/t={ref:.10f}, F={ref/a.U:.10f}')
    print('start               result          steps    max site error/t   residual/t')
    summaries, histories, sample = [], {}, None
    for name, initial in starts.items():
        try:
            row, hist, final, F = audit_seed(a, name, initial, ref, ref_n, xi)
        except (RuntimeError, np.linalg.LinAlgError) as exc:
            status = 'NONCONVERGED' if name.startswith('signed_') and str(exc).startswith('Did not converge') else 'FAIL'
            summaries.append(dict(start=name, status=status, detail=str(exc)))
            print(f'{name:20s}{status:16s} {exc}', flush=True)
            continue
        summaries.append(row)
        histories[name] = hist
        if name.startswith('random_') and sample is None:
            sample = (name, initial, final, F)
        print(f"{name:20s}{row['status']:16s}{row['evaluations']:4d}    "
              f"{row['max_bcs_error']:.3e}        {row['residual']:.3e}", flush=True)
        if name == a.print_iterations:
            print('  step   mean |Delta|/t    mean aligned F    max site error/t    residual/t')
            for h in hist:
                print(f"  {h['evaluation']:4d}    {h['mean_abs_delta']:.10f}    "
                      f"{h['mean_aligned_F']:.10f}    {h['max_bcs_error']:.3e}      {h['residual']:.3e}")
    fields = dict.fromkeys(k for row in summaries for k in row)
    inputs = dict(L=a.L, U_over_t=a.U, V_over_t=0, mix=a.mix, max_iter=a.max_iter,
                  step_tolerance=STEP_TOL, site_tolerance=SITE_TOL, atol=ATOL, rtol=RTOL)
    write_csv(a.out/'summary.csv', [dict(inputs, **{k:r.get(k) for k in fields}) for r in summaries])
    if histories:
        write_csv(a.out/'iterations.csv', [h for rows in histories.values() for h in rows])
    if sample:
        name, initial, final, F = sample
        write_csv(a.out/f'{name}_sites.csv',
                  [dict(x=i%a.L,y=i//a.L,initial_delta=initial[i],final_delta=final[i],
                        F_BdG=F[i],F_clean=ref/a.U) for i in range(a.L**2)])
    if not a.no_plots and histories:
        from clean_plots import plot_audit
        plot_audit(a.out, a.L, a.U, ref, SITE_TOL, histories, sample)
    required_ok = all(r['status'] != 'FAIL' for r in summaries)
    print(f"{'PASS' if required_ok else 'FAIL'}: required clean checks | {a.out.resolve()}")
    return 0 if required_ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
