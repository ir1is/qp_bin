import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument('folder', type=Path)
p.add_argument('--electron', action='store_true')
a = p.parse_args()
with (a.folder / 'audit_summary.csv').open() as f:
    rows = {r['phase']: r for r in csv.DictReader(f)}
phases = ['I', 'II', 'III']
labels = ['Extended', 'Localized', 'Critical']
col = 'edge_normalized_u_power' if a.electron else 'edge_total_power'
series = []
for phase in phases:
    r = rows[phase]
    N, num = int(r['N']), int(r['p'])
    d = np.genfromtxt(a.folder / f'phase_{phase}_audit.csv',
                      delimiter=',', names=True)
    if len(d) != N or not np.allclose(d['k_over_2pi'], np.arange(N)/N):
        raise ValueError(f'Unexpected momentum grid: {phase}')
    k = (d['k_over_2pi'] + .5) % 1 - .5
    order = np.argsort(k)
    series.append((r, k[order], d[col][order], d['delta_power_per_site'][order]))

floor = 1e-12  # display cutoff only; original CSV unchanged
kind = 'electron' if a.electron else 'corrected'
for log in (False, True):
    fig, axes = plt.subplots(3, 2, figsize=(10, 8), sharex=True,
                             sharey='col' if log else False,
                             layout='constrained')
    for i, (r, k, prob, delta) in enumerate(series):
        beta = int(r['p']) / int(r['N'])
        for j, values in enumerate((prob, delta)):
            ax = axes[i, j]
            shown = np.where(values >= floor, values, np.nan) if log else values
            ax.plot(k, shown, lw=.9, marker='.', ms=1.5)
            if log:
                ax.set_yscale('log')
                ax.set_ylim(floor, max(floor*10, 1.2*max(s[2+j].max() for s in series)))
            else:
                ax.set_ylim(bottom=0)
            ax.set_xlim(-.5, .5)
            ax.grid(alpha=.18)
            ax.set_title(f'({"abcdef"[i+3*j]}) {labels[i]} | V1={float(r["V1"]):g}, V2={float(r["V2"]):g}')
            ax.set_ylabel((r'$P_{u,\mathrm{edge}}(k)$' if a.electron else r'$P_{\mathrm{edge}}(k)$') if j==0 else r'$|\Delta_k/t|^2/N$')
            if j == 1:
                for n, style in [(2, '--'), (4, ':'), (6, '-.')]:
                    for sign in (-1, 1):
                        q = (sign*n*beta + .5) % 1 - .5
                        ax.axvline(q, ls=style, lw=.85, color='0.4', alpha=.65,
                                   label=f'{n}Q' if sign==1 else None)
                if i == 0:
                    ax.legend(loc='upper right', fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel(r'$k/(2\pi)$')
    r = series[0][0]
    fig.suptitle(f'1D {r["model"].upper()} | N={r["N"]}, U/t={float(r["U"]):g} | {r["analysis_state"]} edge' + (' | log scale' if log else ''))
    name = a.folder / f'fig2_{kind}_centered_{"log" if log else "linear"}'
    fig.savefig(name.with_suffix('.png'), dpi=300)
    fig.savefig(name.with_suffix('.svg'))
    plt.close(fig)
    print(name.with_suffix('.png'))
