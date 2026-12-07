#!/usr/bin/env python3
"""Self-consistent s-wave pairing with an RMS-matched 2D AA potential.

Square lattice, periodic BC, t=1, mu=T=0, no Hartree term.
Requires qp_pairing_fss.py beside this file or in ../07_quasiperiodic_pairing_fss.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if not (HERE / 'qp_pairing_fss.py').is_file():
    sys.path.insert(0, str(HERE.parent / '07_quasiperiodic_pairing_fss'))

# Import first: sets BLAS threads before NumPy/SciPy are loaded.
from qp_pairing_fss import (clean_bcs, cosine_potential, fibonacci_numerator,
                            iterate, solve_mixed, write_json, EPS, AMPLITUDE_FLOOR)
import numpy as np
from scipy.linalg import eigh


def potential(L, V, geometry):
    w = cosine_potential(L, V, 0.0)
    if geometry == 'x':
        return np.tile(w, (L, 1))
    return (w[None, :] + w[:, None]) / np.sqrt(2.0)


def solve_full(W, U, mix, max_iter, *, initial=None, observe=None):
    """Full real-space BdG: site i=x+L*y; update every lattice site."""
    L = W.shape[0]
    N = L * L
    i = np.arange(N)
    x, y = i % L, i // L
    right = (x + 1) % L + L * y
    up = x + L * ((y + 1) % L)
    B = np.zeros((2*N, 2*N), order='F')
    B[i, i] = W.ravel()
    B[i+N, i+N] = -W.ravel()
    for j in (right, up):
        B[i, j] = B[j, i] = -1.0
        B[i+N, j+N] = B[j+N, i+N] = 1.0

    def update(delta):
        B[i, i+N] = B[i+N, i] = delta
        E, vec = eigh(B, driver='evd', check_finite=False)
        u, v = vec[:N], vec[N:]
        signs = np.sign(E)
        signs[np.abs(E) <= 32*EPS*max(1.0, np.max(np.abs(E)))] = 0.0
        rhs = 0.5*U*np.einsum('in,in,n->i', u, v, signs)
        filling = np.einsum('in,in,n->', u, u, 1-signs)/N
        return rhs, float(np.min(np.abs(E))), float(filling)

    return iterate(update, N, mix, max_iter, initial=initial, observe=observe)


def validate():
    L, U, V = 8, 3.0, 2.0
    d0, n0 = clean_bcs(L, U)
    clean = solve_full(potential(L, 0.0, 'xy'), U, .8, 500)
    x = solve_full(potential(L, V, 'x'), U, .8, 500)
    mixed = solve_mixed(cosine_potential(L, V, 0.0), U, .8, 500)
    W = potential(L, V, 'xy')
    xy = solve_full(W, U, .8, 500)
    D = xy.delta.reshape(L, L)
    errors = {
        'clean gap': np.max(np.abs(clean.delta-d0)),
        'clean filling': abs(clean.filling-n0),
        'x profile vs mixed': np.max(np.abs(x.delta-np.tile(mixed.delta, L))),
        'x gap vs mixed': abs(x.qp_gap-mixed.qp_gap),
        'x filling vs mixed': abs(x.filling-mixed.filling),
        'xy transpose symmetry': np.max(np.abs(D-D.T)),
        'RMS matching': abs(np.sqrt(np.mean(W**2))-V/np.sqrt(2.0)),
    }
    for k, v in errors.items():
        print(f'{k}: {v:.3e}')
    if max(errors.values()) > 2e-8:
        raise RuntimeError('Validation failed')
    print('PASS: clean BCS, x-only mixed reference, xy symmetry and RMS')


def save_plot(path, W, d, d0, args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.1), layout='constrained')
    lim = np.sqrt(2)*args.V if args.V else 1.0
    a = axes[0].imshow(W, origin='lower', cmap='RdBu_r', vmin=-lim, vmax=lim,
                       interpolation='nearest')
    b = axes[1].imshow(d/d0, origin='lower', cmap='viridis', vmin=0,
                       vmax=max(1.0, float(d.max()/d0)), interpolation='nearest')
    for ax in axes:
        ax.set(xlabel='x', ylabel='y')
    axes[0].set_title('On-site potential')
    axes[1].set_title('Local pairing / clean reference')
    fig.colorbar(a, ax=axes[0], label=r'$W/t$')
    fig.colorbar(b, ax=axes[1], label=r'$|\Delta|/\Delta_{\rm clean}$')
    fig.suptitle(f'L={args.L}, U/t={args.U:g}, V/t={args.V:g}, geometry={args.geometry}')
    fig.savefig(path, dpi=250)
    plt.close(fig)


def run(args):
    L, U, V = args.L, args.U, args.V
    p = fibonacci_numerator(L)
    if not all(map(math.isfinite, (U, V, args.mix))) or U <= 0 or V < 0 or not 0 < args.mix <= 1 or args.max_iter < 1:
        raise ValueError('Require U>0, V>=0, 0<mix<=1 and max_iter>=1')
    if args.output.exists() or (args.plot and args.output.with_suffix('.png').exists()):
        raise FileExistsError('Choose a new output path')
    if args.output.suffix != '.json':
        raise ValueError('--output must end in .json')
    d0, n0 = clean_bcs(L, U)
    W = potential(L, V, args.geometry)
    if args.geometry == 'x':
        s = solve_mixed(W[0], U, args.mix, args.max_iter)
        D = np.tile(s.delta, (L, 1))
        method = 'mixed_qy'
    else:
        s = solve_full(W, U, args.mix, args.max_iter)
        D = s.delta.reshape(L, L)
        method = 'dense_real_space'
    d = np.abs(D)
    mean = float(d.mean())
    resolved = float(d.max()) > AMPLITUDE_FLOOR
    weights = (d/d.max())**2 if resolved else None
    ipr = float(np.sum((weights/weights.sum())**2)) if resolved else None
    payload = {
        'L': L, 'beta_numerator': p, 'U_over_t': U, 'V_over_t': V,
        'geometry': args.geometry, 'method': method,
        'potential_convention': 'RMS matched: V/sqrt(2) per axis for xy',
        'phi_rad': 0.0, 'mu_over_t': 0.0, 'kBT_over_t': 0.0,
        'hartree': False, 'array_order': '[y][x]',
        'delta_mean_over_t': mean, 'delta_min_over_t': float(d.min()),
        'delta_max_over_t': float(d.max()), 'delta_clean_over_t': d0,
        'R_delta': mean/d0 if resolved else None,
        'IPR_delta_sites': ipr, 'effective_sites': 1/ipr if resolved else None,
        'f_delta': 1/(L*L*ipr) if resolved else None,
        'pairing_resolved': resolved, 'qp_gap_over_t': s.qp_gap,
        'filling': s.filling, 'clean_filling': n0, 'iterations': s.iterations,
        'max_residual_over_t': s.residual, 'seconds': s.seconds,
        'potential_rms_over_t': float(np.sqrt(np.mean(W**2))),
        'potential_over_t': W.tolist(), 'delta_real_over_t': D.tolist(),
        'delta_abs_over_t': d.tolist(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, payload)
    if args.plot:
        save_plot(args.output.with_suffix('.png'), W, d, d0, args)
    print(f"R={payload['R_delta']} f={payload['f_delta']} E_min/t={s.qp_gap:.8g} | {s.iterations} iter | {s.seconds:.3f}s")
    print(f'Saved {args.output}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    sub.add_parser('validate')
    r = sub.add_parser('run')
    r.add_argument('--L', type=int, default=13)
    r.add_argument('--U', type=float, default=3.0)
    r.add_argument('--V', type=float, default=2.0)
    r.add_argument('--geometry', choices=('x', 'xy'), default='xy')
    r.add_argument('--mix', type=float, default=.8)
    r.add_argument('--max-iter', type=int, default=500)
    r.add_argument('--output', type=Path, required=True)
    r.add_argument('--plot', action='store_true')
    args = p.parse_args()
    try:
        validate() if args.command == 'validate' else run(args)
    except (ValueError, RuntimeError, OSError) as exc:
        p.exit(2, f'{exc}\n')


if __name__ == '__main__':
    main()
