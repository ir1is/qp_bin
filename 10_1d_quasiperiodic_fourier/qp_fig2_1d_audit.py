#!/usr/bin/env python3
"""Audit and correct Fig. 2 spectra from existing qp_fig2_1d phase_*.npz.
No self-consistency rerun: one final BdG diagonalization per saved field.
Uses original model and evaluate(), never changes the source files.
All energies in t=1 units. Edge cluster tolerance matches original script.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import qp_fig2_1d as base  # loads the original solver and BLAS settings first
import numpy as np

PHASES = ('I', 'II', 'III')


def require(name, value, limit):
    value = float(value)
    if not np.isfinite(value) or value > limit:
        raise RuntimeError(f'{name}: {value:.6e} exceeds {limit:.6e}')
    return value


def err(a, b):
    return float(np.max(np.abs(np.asarray(a)-np.asarray(b))))


def distributions(Z):
    """Columns are orthonormal Nambu vectors spanning one energy cluster.
    Traces of the projector, normalized over the cluster; u separately
    normalized only if total electronic weight is numerically resolved.
    """
    N, r = Z.shape[0]//2, Z.shape[1]
    u, v = Z[:N], Z[N:]
    uk, vk = np.fft.fft(u, axis=0, norm='ortho'), np.fft.fft(v, axis=0, norm='ortho')
    Ux, Vx = np.mean(abs(u)**2, axis=1), np.mean(abs(v)**2, axis=1)
    Uk, Vk = np.mean(abs(uk)**2, axis=1), np.mean(abs(vk)**2, axis=1)
    wu, wv = float(Ux.sum()), float(Vx.sum())
    px, pk = Ux+Vx, Uk+Vk
    require('orthonormal edge basis', err(Z.conj().T @ Z, np.eye(r)), 1e-10)
    require('total probability, x', abs(px.sum()-1), 1e-10)
    require('total probability, k', abs(pk.sum()-1), 1e-10)
    require('u Parseval', abs(Uk.sum()-wu), 1e-10)
    require('v Parseval', abs(Vk.sum()-wv), 1e-10)
    return dict(px=px, pk=pk, Uk=Uk, Vk=Vk, wu=wu, wv=wv,
                pu=Uk/wu if wu>1e-12 else np.full(N,np.nan))


def rotation_test(Z, d):
    """Projector invariance under arbitrary unitary mixing of edge vectors."""
    r=Z.shape[1]
    rng=np.random.default_rng(42)
    A=rng.normal(size=(r,r))+1j*rng.normal(size=(r,r))
    Q,_=np.linalg.qr(A)
    q=distributions(Z@Q)
    e=max(err(d[k],q[k]) for k in ('px','pk','Uk','Vk'))
    require('edge basis rotation', e, 1e-11)
    return e


def validate():
    """Independent exact reference states + original analytic validator."""
    tests=base.validate()
    N=34; x=np.arange(N); m=5
    wave=np.exp(2j*np.pi*m*x/N)/np.sqrt(N)
    site=np.eye(N)[:,7]
    expected=np.eye(N)[:,m]
    a=distributions(np.r_[wave,np.zeros(N)][:,None])
    b=distributions(np.r_[np.zeros(N),site][:,None])
    Z=np.column_stack([np.r_[wave,np.zeros(N)],np.r_[np.zeros(N),site]])
    c=distributions(Z)
    checks={
      'plane wave k':err(a['pk'],expected),
      'plane wave x':err(a['px'],np.full(N,1/N)),
      'single-site k':err(b['pk'],np.full(N,1/N)),
      'single-site x':err(b['px'],site),
      'projector analytical k':err(c['pk'],(expected+1/N)/2),
      'projector analytical x':err(c['px'],(site+1/N)/2),
      'projector electronic weight':abs(c['wu']-.5),
      'projector normalized u':err(c['pu'],expected),
      'projector rotation invariance':rotation_test(Z,c),
    }
    # Finite AA chain, even N and p odd: A=staggering * half translation.
    # At mu=0, A h A^T=-h; for half-period Delta, S=tau_x A commutes with BdG.
    N=34; h,_,_=base.normal_h(N,3.,0.)
    A=np.diag((-1.)**np.arange(N))@np.roll(np.eye(N),N//2,axis=0)
    D=np.diag(.2+.03*np.cos(4*np.pi*21*np.arange(N)/N))
    B=np.block([[h,D],[D,-h]])
    S=np.block([[np.zeros_like(A),A],[A,np.zeros_like(A)]])
    checks.update({'AA anticommuting h':err(A@h@A.T,-h),
                   'AA symmetry commutator':err(S@B,B@S),
                   'AA symmetry square':err(S@S,-np.eye(2*N))})
    for key,value in checks.items():
        require(key,value,2e-11)
        print(f'{key:43s} {value:.3e} PASS')
    return {'original':tests,'additional':checks}


def audit(path, edge_tol, state):
    with np.load(path,allow_pickle=False) as f:
        m=json.loads(str(f['metadata']))
        W,bonds,delta,u,v,Eold,ukold,dkold,k=(f[key].copy() for key in
            ('W','bonds','delta','u','v','all_energies','u_k','delta_k','k_over_2pi'))
    N=int(m['N']); U=float(m['U']); x=np.arange(N)
    if any(a.shape!=(N,) for a in (W,bonds,delta,u,v,ukold,dkold,k)) or Eold.shape!=(2*N,):
        raise ValueError(f'Invalid dimensions in {path}')
    if not all(np.isfinite(a).all() for a in (W,bonds,delta,u,v,Eold,ukold,dkold,k)):
        raise ValueError(f'Nonfinite input: {path}')
    require('momentum grid',err(k,x/N),1e-12)
    sha=hashlib.sha256(Path(base.core.__file__).read_bytes()).hexdigest()
    if m['parent_sha256']!=sha:
        raise RuntimeError('Parent solver SHA256 differs from run; use exact original qp_pairing_fss.py')
    h,Wref,bref=base.normal_h(N,m['V1'],m['V2'])
    require('potential reconstruction',err(W,Wref),1e-12)
    require('bond reconstruction',err(bonds,bref),1e-12)
    h-=m['mu']*np.eye(N)
    rhs,gap,filling,E,Z=base.evaluate(h,delta,U)
    residual=err(rhs,delta)
    require('saved field residual',residual,1.02*(base.core.ATOL+base.core.RTOL*np.max(abs(delta))))
    require('saved spectrum',err(E,Eold),1e-9)
    require('saved gap',abs(gap-m['qp_gap']),1e-9)
    require('saved filling',abs(filling-m['filling']),1e-9)
    require('saved state norm',abs(np.sum(abs(u)**2+abs(v)**2)-1),1e-10)
    require('saved u FFT',err(base.ft(u),ukold),1e-11)
    require('saved Delta FFT',err(base.ft(delta),dkold),1e-11)
    idx=0 if m['state']=='lower' else int(np.flatnonzero(E>1e-12)[0])
    target=E[idx]
    require('saved edge energy',abs(target-m['edge_energy']),1e-9)
    require('saved eigenvector residual',err(np.r_[h@u+delta*v,delta*u-h@v],target*np.r_[u,v]),1e-9)
    analysis_state=m['state'] if state=='saved' else state
    if analysis_state not in ('lower','upper','gap'):
        raise ValueError(f'Unsupported state selection: {analysis_state}')
    selected_idx={'lower':0,'upper':len(E)-1,'gap':int(np.flatnonzero(E>1e-12)[0])}[analysis_state]
    target=E[selected_idx]
    selected_raw=abs(ukold)**2 if analysis_state==m['state'] else abs(base.ft(Z[:N,selected_idx]))**2
    mask=abs(E-target)<=edge_tol*max(1.,abs(target))
    Zedge=Z[:,mask]; r=Zedge.shape[1]
    d=distributions(Zedge); rot=rotation_test(Zedge,d)
    # Particle-hole conjugate cluster: PHS swaps u/v, reverses momentum.
    opposite=np.abs(E+target)<=edge_tol*max(1.,abs(target))
    if int(opposite.sum())!=r: raise RuntimeError('Unmatched particle-hole cluster')
    ph=distributions(Z[:,opposite]); neg=(-x)%N
    pherr=max(err(d['Uk'],ph['Vk'][neg]),err(d['Vk'],ph['Uk'][neg]),err(d['px'],ph['px']))
    require('particle-hole projector relation',pherr,1e-8)
    dp=abs(dkold)**2; normd=float(np.sum(abs(delta)**2))
    require('pairing Parseval',abs(dp.sum()-normd),1e-9*max(1,normd))
    require('DC pairing power',abs(dp[0]-N*abs(np.mean(delta))**2),1e-9*max(1,normd))
    row=dict(m, analysis_state=analysis_state, analysis_energy=float(target),
             raw_basis='saved' if analysis_state==m['state'] else 'rediagonalized',
             audited_multiplicity=r, cluster_span=float(np.ptp(E[mask])),
             cluster_separation=float(np.min(abs(E[~mask]-target))) if (~mask).any() else None,
             original_wu=float(np.sum(abs(u)**2)), original_wv=float(np.sum(abs(v)**2)),
             selected_raw_wu=float(selected_raw.sum()),
             cluster_wu=d['wu'],cluster_wv=d['wv'],rotation_error=rot,
             ph_projector_error=pherr, audited_residual=residual,
             IPR_edge_projector_x=float(np.sum(d['px']**2)),
             IPR_edge_projector_k=float(np.sum(d['pk']**2)),
             IPR_delta=float(np.sum(abs(delta)**4)/normd**2),
             odd_delta_power_fraction=float(dp[1::2].sum()/dp.sum()) if N%2==0 else None,
             half_shift_delta_error=err(delta,np.roll(delta,N//2)) if N%2==0 else None)
    # Check exact AA half-translation symmetry when applicable; report, don't impose.
    if N%2==0 and m['V2']==0 and m['p']%2==1:
        # S acts on [u,v] by swapping components then translating/staggering.
        perm=(x+N//2)%N; sign=(-1.)**x
        row['AA_h_antisymmetry_error']=err(sign[:,None]*h[np.ix_(perm,perm)]*sign[None,:],-h)
        row['AA_delta_symmetry_error']=err(delta,np.roll(delta,N//2))
        row['AA_S_square_sign']=(-1)**(N//2)
        row['AA_cluster_weight_imbalance']=abs(d['wu']-d['wv'])
    else:
        row.update(AA_h_antisymmetry_error=None,AA_delta_symmetry_error=None,AA_S_square_sign=None,AA_cluster_weight_imbalance=None)
    print(f"{m['phase']}: r={r}, original wu={row['original_wu']:.8g}, cluster wu={d['wu']:.8g}, rotation err={rot:.2e}, IPR_x={row['IPR_edge_projector_x']:.6g}")
    return row,k,selected_raw,dp,d,delta


def run(source, output, edge_tol, state):
    if source.resolve()==output.resolve(): raise ValueError('Choose a separate output directory')
    if output.exists(): raise FileExistsError('Output exists; choose a fresh directory')
    data=[audit(source/f'phase_{p}.npz',edge_tol,state) for p in PHASES]
    for i,(m,*_) in enumerate(data):
        if m['phase']!=PHASES[i]: raise RuntimeError('Phase label mismatch')
        if any(m[key]!=data[0][0][key] for key in ('N','U','model','mu_mode','state','parent_sha256','mix')):
            raise RuntimeError('Mixed input configuration')
    output.mkdir(parents=True,exist_ok=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for m,k,raw,dp,d,delta in data:
        np.savetxt(output/f"phase_{m['phase']}_audit.csv",np.c_[k,raw,d['Uk'],d['Vk'],d['pu'],d['pk'],dp,dp/m['N'],d['px'],delta],delimiter=',',comments='',header='k_over_2pi,selected_raw_u_power,edge_mean_u_power,edge_mean_v_power,edge_normalized_u_power,edge_total_power,delta_power_over_t2,delta_power_per_site,edge_realspace_probability,delta_realspace_over_t')
    with (output/'audit_summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0][0]));w.writeheader();w.writerows(a[0] for a in data)
    for kind in ('corrected','electron','raw_reference'):
        fig,axes=plt.subplots(3,2,figsize=(10,8),sharex=True,layout='constrained')
        for i,(m,k,raw,dp,d,delta) in enumerate(data):
            left={'corrected':d['pk'],'electron':d['pu'],'raw_reference':raw}[kind]
            right=dp if kind=='raw_reference' else dp/m['N']
            labels={'corrected':r'$P_{\rm edge}(k)$','electron':r'$P_{u,\rm edge}(k)$','raw_reference':r'$|u_k|^2$'}
            for j,(val,label) in enumerate(((left,labels[kind]),(right,r'$|\Delta_k/t|^2$' if kind=='raw_reference' else r'$|\Delta_k/t|^2/N$'))):
                ax=axes[i,j]; ax.plot(k,val,lw=.85);ax.set_xlim(0,1);ax.set_ylim(bottom=0);ax.grid(alpha=.15);ax.set_ylabel(label)
                ax.set_title(f'({"abcdef"[i+3*j]}) {base.LABELS[m["phase"]]} | V1={m["V1"]:g}, V2={m["V2"]:g}',fontsize=10)
            if kind=='electron' and not np.isfinite(left).any(): axes[i,0].text(.5,.5,'Electron weight unresolved',transform=axes[i,0].transAxes,ha='center')
        for ax in axes[-1]: ax.set_xlabel(r'$k/(2\pi)$')
        m=data[0][0];fig.suptitle(f"1D {m['model'].upper()} | N={m['N']}, U/t={m['U']:g} | {m['analysis_state']} edge — {kind.replace('_',' ')}")
        for ext in ('png','svg'): fig.savefig(output/f'fig2_{kind}.{ext}',dpi=250)
        plt.close(fig)
    (output/'audit.json').write_text(json.dumps({'edge_relative_tolerance':edge_tol,'source':str(source),'selection':state,'cases':[a[0] for a in data]},indent=2,allow_nan=False)+'\n')
    print(f'Saved {output}')


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    v=sub.add_parser('validate');v.add_argument('--output',type=Path,required=True)
    r=sub.add_parser('audit');r.add_argument('--input',type=Path,required=True);r.add_argument('--output',type=Path,required=True);r.add_argument('--edge-tol',type=float,default=1e-9);r.add_argument('--state',choices=('saved','lower','upper','gap'),default='saved')
    a=p.parse_args()
    if a.command=='validate':
        a.output.mkdir(parents=True,exist_ok=False)
        result=validate();(a.output/'validation.json').write_text(json.dumps(result,indent=2)+'\n');print('PASS: all original and additional tests')
    else:
        if not np.isfinite(a.edge_tol) or not 1e-13<=a.edge_tol<=1e-5: p.error('edge-tol must lie in [1e-13,1e-5]')
        run(a.input,a.output,a.edge_tol,a.state)

if __name__=='__main__':main()
