"""English plots; all statistics come from the logged BdG fields."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def plot_audit(out, L, U, ref, tol, histories, sample):
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4), layout='constrained')
    labels = {'fixed_point':'BCS start', 'uniform_0p2':'Uniform 0.2',
              'same_mean_wave':'Same mean, spatial wave', 'negative_fixed':'Negative BCS start'}
    styles = {'fixed_point':('C0','o'), 'uniform_0p2':('C1','s'), 'same_mean_wave':('teal','D'),
              'negative_fixed':('0.4','x')}
    runs = [k for k in histories if k not in styles]
    for j,k in enumerate(runs):
        styles[k] = (['C2','C3','C4','C5','C6','C9'][j%6], ['^','v','P','X','<','>'][j%6])
    for name, rows in histories.items():
        color, marker = styles[name]
        x = np.array([r['evaluation'] for r in rows])
        for ax, key in zip(axes, ('mean_abs_delta','max_bcs_error','residual_over_tolerance')):
            y = np.array([r[key] for r in rows])
            keep = np.ones(len(x), bool) if ax is axes[0] else y > 0
            if keep.any():
                ax.plot(x[keep], y[keep], marker=marker, markersize=4, c=color, lw=1.5,
                        markevery=sorted(set([0,len(y[keep])-1]+list(range(3,len(y[keep]),8)))),
                        label=labels.get(name, name.replace('_',' ')))
    axes[0].axhline(ref, c='0.25', ls='--', lw=1.3, label='Finite BCS')
    axes[2].axhline(1, c='0.25', ls=':', lw=1.3)
    for ax, title, ylabel in zip(axes, ('Spatial mean','Worst site','Stopping test'),
                                 (r'$\overline{|\Delta|}/t$',r'$\max_i |s\Delta_i-\Delta_{\rm BCS}|/t$',
                                  'Residual / stopping tolerance')):
        ax.set(xlabel='BdG evaluation', title=title, ylabel=ylabel)
        if ax is not axes[0]:
            ax.set_yscale('log')
        ax.grid(axis='y', alpha=.2)
    fig.suptitle(f'Clean-limit validation   |   L = {L}, U/t = {U:g}, V = 0')
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles,names,loc='outside lower center',ncols=min(5,len(names)),frameon=False)
    fig.savefig(out/'convergence.png', dpi=180)
    plt.close(fig)
    if sample is None:
        return
    name, initial, final, _ = sample
    sign = 1 if final.mean() >= 0 else -1
    error = sign*final - ref
    lo, hi = min(0,initial.min(),(sign*final).min()), max(initial.max(),(sign*final).max(),ref)
    fig, ax = plt.subplots(1, 3, figsize=(11.2, 4), layout='constrained')
    for a,z,title in zip(ax[:2], (initial,sign*final), ('Initial field','Converged field')):
        im = a.imshow(z.reshape(L,L),origin='lower',interpolation='nearest',vmin=lo,vmax=hi,cmap='viridis')
        a.set_title(title)
    fig.colorbar(im,ax=list(ax[:2]),label=r'$\Delta_i/t$',shrink=.82)
    # A common acceptance scale, so roundoff and stopping errors are not exaggerated.
    im = ax[2].imshow(error.reshape(L,L),origin='lower',interpolation='nearest',
                      cmap='RdBu_r',vmin=-tol,vmax=tol)
    ax[2].set_title('Signed error vs finite BCS')
    fig.colorbar(im,ax=ax[2],label='Error / t',shrink=.82,extend='both' if np.abs(error).max()>tol else 'neither')
    for a in ax:
        a.set(xlabel='x',ylabel='y')
    fig.suptitle(f'Clean lattice   |   L = {L}, U/t = {U:g}, {name.replace("_"," ")}')
    fig.savefig(out/'random_field.png',dpi=180)
    plt.close(fig)
