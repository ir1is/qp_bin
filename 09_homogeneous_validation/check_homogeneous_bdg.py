#!/usr/bin/env python3
"""Homogeneous-limit regression test of the existing full real-space BdG solver.

Place in the numbered repository validation folder or beside the solver files.
No Fourier reduction in the tested solver. The independent clean reference
uses the finite periodic momentum grid. All energies in units of t.
"""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
from unittest.mock import patch

# Support the numbered sibling directories in qp_bin as well as a flat checkout.
import sys
HERE = Path(__file__).resolve().parent
for folder in ('08_quasiperiodic_pairing_2d', '07_quasiperiodic_pairing_fss'):
    candidate = HERE.parent / folder
    if candidate.is_dir():
        sys.path.append(str(candidate))
import qp_pairing_2d as qp  # imports BLAS settings before NumPy
import qp_pairing_fss as base
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def clean_trial(L, U, d):
    """Independent homogeneous update for a prescribed nonzero real gap."""
    k = 2*np.pi*np.arange(L)/L
    xi = -2*(np.cos(k[:,None])+np.cos(k[None,:]))
    E = np.hypot(xi, d)
    return U*np.mean(d/(2*E)), np.min(E), np.mean(1-xi/E)


def run_seed(L, U, initial, ref, mix, max_iter):
    """Use the production update AND production iterator, observing each step.

    Its current API does not expose a seed. Temporarily wrap the update
    callback to fill the iterator's allocated vector on the first call only.
    No source file, matrix construction, gap equation or stopping rule changes.
    """
    history = []
    original_iterate = qp.iterate
    def traced_iterate(update, size, mix, max_iter):
        def observed_update(delta):
            if not history:
                delta[:] = initial
            rhs, gap, filling = update(delta)
            if not history:
                first.update(rhs=rhs.copy(), gap=float(gap), filling=float(filling))
            first['last_rhs'] = rhs.copy()
            sign = 1.0 if np.mean(delta)>=0 else -1.0
            history.append(dict(iteration=len(history)+1,
                mean_abs_delta=float(np.mean(np.abs(delta))),
                std_signed_delta=float(np.std(delta)),
                max_bcs_error=float(np.max(np.abs(sign*delta-ref))),
                residual=float(np.max(np.abs(rhs-delta)))))
            return rhs, gap, filling
        return original_iterate(observed_update, size, mix, max_iter)
    first = {}
    with patch.object(qp, 'iterate', traced_iterate):
        s = qp.solve_full(np.zeros((L,L)), U, mix, max_iter)
    return s, history, first


def csv_out(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer=csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def plot_case(out, L, U, ref, histories, initial, final):
    fig, axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for name,h in histories.items():
        x=[r['iteration'] for r in h]
        axes[0].plot(x,[r['mean_abs_delta'] for r in h],label=name)
        axes[1].semilogy(x,np.maximum([r['max_bcs_error'] for r in h],1e-16),label=name)
    axes[0].axhline(ref,ls='--',color='0.25',label='Finite BCS reference')
    axes[0].set_ylabel(r'$\overline{|\Delta|}/t$')
    axes[1].set_ylabel(r'$\max_i |s\Delta_i-\Delta_{\rm BCS}|/t$')
    for ax in axes:
        ax.set_xlabel('Iteration'); ax.grid(alpha=.2); ax.legend(fontsize=8,frameon=False)
    fig.suptitle(f'Homogeneous limit: L={L}, U/t={U:g}, V=0')
    fig.savefig(out/'convergence.png',dpi=220); plt.close(fig)



def plot_overview(root, sizes, U_values, seeds):
    from matplotlib.ticker import MaxNLocator
    L=max(sizes)
    names=['fixed_point','uniform_0p2']+[f'random_{k}' for k in sorted(set(seeds))]
    styles=[('0.4','--','s'),('#0072B2','-','o'),('#009E73','--','^'),('#D55E00',':','v'),('#CC79A7','-.','D')]
    labels=['BCS fixed point','Uniform 0.2']+[f'Random {k}' for k in sorted(set(seeds))]
    styles=[styles[i%len(styles)] for i in range(len(names))]
    U_values=sorted(set(U_values))
    fig,axs=plt.subplots(len(U_values),3,figsize=(12,3.3*len(U_values)),layout='constrained',squeeze=False)
    allrows=[]
    for j,U in enumerate(U_values):
     d=root/f'L{L}_U{U:g}'
     for n,(color,ls,marker),label in zip(names,styles,labels):
      if not (d/f'{n}_history.csv').exists(): continue
      with (d/f'{n}_history.csv').open() as f: rows=list(csv.DictReader(f))
      allrows.extend([dict(L=L,U_over_t=U,seed=n,**r) for r in rows])
      x=np.array([int(r['iteration']) for r in rows]);ref=float(rows[0]['mean_abs_delta']) if n=='fixed_point' else ref
      for k,key in enumerate(['mean_abs_delta','std_signed_delta','max_bcs_error']):
       y=np.array([float(r[key]) for r in rows]); ax=axs[j,k]
       if k: y=np.maximum(y,1e-16);ax.set_yscale('log')
       ax.plot(x,y,c=color,ls=ls,marker=marker,markevery=(names.index(n)%4,6),ms=3.7,lw=1.35,label=label,zorder=3+names.index(n))
       if len(x)==1:ax.scatter(x,y,c=color,marker=marker,s=24,zorder=10)
     for k,ax in enumerate(axs[j]):
      ax.set(xlabel='Iteration',ylabel=[r'$\overline{|\Delta|}/t$',r'$\sigma_\Delta/t$',r'$\max_i|s\Delta_i-\Delta_{\rm BCS}|/t$'][k]);ax.xaxis.set_major_locator(MaxNLocator(integer=True,nbins=5));ax.grid(alpha=.18)
      ax.set_title(f'({chr(97+3*j+k)})  U/t = {U:g} — '+['Mean amplitude','Spatial variation','BCS error'][k],fontsize=10)
      if k==0:ax.axhline(ref,c='.4',ls='--',lw=.8,zorder=1)
      else:ax.set_ylim(5e-17,2)
    handles,leg=axs[0,0].get_legend_handles_labels()
    fig.suptitle(f'Homogeneous-limit validation | {L} × {L} lattice, V = 0',fontsize=15)
    fig.legend(handles,leg,loc='outside lower center',ncol=min(5,len(names)),frameon=False,fontsize=9)
    fig.savefig(root/'convergence.png',dpi=180)
    plt.close(fig)
    with (root/'iterations.csv').open('w',newline='') as f:
     w=csv.DictWriter(f,fieldnames=list(allrows[0]));w.writeheader();w.writerows(allrows)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sizes',nargs='+',type=int,default=[8,16]); p.add_argument('--U',nargs='+',type=float,default=[1.5,3.0])
    p.add_argument('--seeds',nargs='+',type=int,default=[17,42,73]); p.add_argument('--mix',type=float,default=.8)
    p.add_argument('--max-iter',type=int,default=500); p.add_argument('--tol',type=float,default=2e-8)
    p.add_argument('--signed',action='store_true',help='Also test sign-changing random seeds (diagnostic, not required PASS)')
    p.add_argument('--output',type=Path,required=True); a=p.parse_args()
    if any(L<4 for L in a.sizes) or any(not np.isfinite(u) or u<=0 for u in a.U) or not 0<a.mix<=1 or a.max_iter<1 or not np.isfinite(a.tol) or a.tol<=0 or any(s<0 for s in a.seeds):
        p.error('Require L>=4, finite U>0, 0<mix<=1, positive max-iter/tol and nonnegative seeds')
    a.output.mkdir(parents=True,exist_ok=False)
    rows=[]; required_pass=True
    for L in sorted(set(a.sizes)):
        for U in sorted(set(a.U)):
            ref,ref_n=base.clean_bcs(L,U); _,ref_gap,_=clean_trial(L,U,ref)
            out=a.output/f'L{L}_U{U:g}'; out.mkdir()
            seeds={'fixed_point':np.full(L*L,ref),'uniform_0p2':np.full(L*L,.2)}
            for k in sorted(set(a.seeds)):
                seeds[f'random_{k}']=np.random.default_rng(k).uniform(.02,.8,L*L)
                if a.signed: seeds[f'signed_{k}']=np.random.default_rng(k).uniform(-.8,.8,L*L)
            histories={}; sample=None
            print(f'\nL={L}, U/t={U:g}, clean Delta/t={ref:.10f}, F={ref/U:.10f}',flush=True)
            for name,initial in seeds.items():
                required=not name.startswith('signed_')
                try:
                    s,h,first=run_seed(L,U,initial,ref,a.mix,a.max_iter)
                    sign=1 if s.delta.mean()>=0 else -1
                    aligned=sign*s.delta
                    err=float(np.max(np.abs(aligned-ref)))
                    # F from final spectral update, not merely Delta/U.
                    # run_seed retains final RHS via its observed callback.
                    F=sign*first['last_rhs']/U
                    f_err=float(np.max(np.abs(F-ref/U)))
                    tol_res=base.ATOL+base.RTOL*np.max(np.abs(s.delta))
                    trial_err=trial_gap_err=trial_n_err=0.0
                    if name in ('fixed_point','uniform_0p2'):
                        rhs0,g0,n0=clean_trial(L,U,float(initial[0]))
                        trial_err=float(np.max(np.abs(first['rhs']-rhs0)))
                        trial_gap_err=abs(first['gap']-g0); trial_n_err=abs(first['filling']-n0)
                    homogeneous_history_ok=(max(r['std_signed_delta'] for r in h)<=a.tol) if name in ('fixed_point','uniform_0p2') else True
                    passed=(err<=a.tol and f_err<=a.tol and abs(s.qp_gap-ref_gap)<=a.tol and abs(s.filling-ref_n)<=a.tol and s.residual<=tol_res*1.01 and max(trial_err,trial_gap_err,trial_n_err)<=a.tol and homogeneous_history_ok and (name!='fixed_point' or s.iterations==1))
                    status='PASS' if passed else 'FAIL' if required else 'OTHER_BRANCH'
                    row=dict(L=L,U_over_t=U,seed=name,required=required,status=status,iterations=s.iterations,clean_gap_over_t=ref,mean_abs_delta=float(np.mean(np.abs(s.delta))),max_bcs_error=err,max_F_error=f_err,residual=s.residual,gap_error=abs(s.qp_gap-ref_gap),filling_error=abs(s.filling-ref_n),initial_rhs_error=trial_err,initial_gap_error=trial_gap_err,initial_filling_error=trial_n_err)
                    histories[name]=h; csv_out(out/f'{name}_history.csv',h)
                    csv_out(out/f'{name}_sites.csv',[dict(x=i%L,y=i//L,initial_delta=initial[i],final_delta=s.delta[i],aligned_delta=aligned[i],F_BdG=F[i],F_clean=ref/U) for i in range(L*L)])
                    if name.startswith('random_') and sample is None: sample=(initial,s.delta)
                except RuntimeError as e:
                    status='FAIL' if required else 'NONCONVERGED'
                    row=dict(L=L,U_over_t=U,seed=name,required=required,status=status,iterations='',clean_gap_over_t=ref,mean_abs_delta='',max_bcs_error='',max_F_error='',residual='',gap_error='',filling_error='',initial_rhs_error='',initial_gap_error='',initial_filling_error='')
                    print(str(e),flush=True)
                rows.append(row); required_pass &= (not required or status=='PASS')
                print(f"{name:18s} {status:12s} iterations={row['iterations']} max_error={row['max_bcs_error']} residual={row['residual']}",flush=True)
            # Site and iteration CSVs preserve the complete validation evidence.
    csv_out(a.output/'validation_summary.csv',rows)
    (a.output/'validation.json').write_text(json.dumps({'required_pass':bool(required_pass),'tolerance':a.tol,'cases':len(rows),'note':'Signed seeds are diagnostic only; PASS is not a global energy-minimum proof.'},indent=2)+'\n')
    if required_pass: plot_overview(a.output, a.sizes, a.U, a.seeds)
    print('\n'+('PASS' if required_pass else 'FAIL')+f': homogeneous limit; results: {a.output.resolve()}')
    return 0 if required_pass else 1

if __name__=='__main__':
    raise SystemExit(main())
