#!/usr/bin/env python3
"""Fig. 2-style Fourier spectra, t=1, T=0.
Reuse iterate() and fibonacci_numerator() from qp_pairing_fss.py.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

# Import before NumPy/SciPy: the parent sets BLAS thread limits.
import qp_pairing_fss as core
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import brentq

POINTS = {'aa': ((1., 0.), (3., 0.), (2., 0.)),
          'paper': ((1., .5), (3., .5), (1., 2.))}
LABELS = {'I': 'Extended', 'II': 'Localized', 'III': 'Critical'}


def normal_h(N, V1, V2, t=1.):
    """Paper Eq. (1), positive onsite cosine, PBC; mu set separately."""
    p = core.fibonacci_numerator(N)
    x = np.arange(N)
    theta = 2*np.pi*((p*x) % N)/N
    W = V1*np.cos(theta)
    bonds = t+V2*np.cos(theta+np.pi*p/N)
    h = np.diag(W)
    j = (x+1) % N
    h[x,j] = h[j,x] = -bonds
    return h, W, bonds


def normal_half_mu(h):
    """Normal-state half-filling convention: midpoint of the central levels.
    Odd N: central energy; at T=0 the zero level has half occupation.
    """
    e = np.linalg.eigvalsh(h)
    return float((e[(len(e)-1)//2]+e[len(e)//2])/2)


def spectrum(h, delta):
    """One 2N Nambu block in the parent's +Delta sign convention."""
    D = np.diag(delta)
    B = np.block([[h,D],[D,-h]])
    E, Z = eigh(B, driver='evd', check_finite=False)
    return E, Z


def evaluate(h, delta, U):
    """Positive-energy BdG gap equation, with half occupation of exact zeros.
    For zero modes use the full signed-spectrum expression, basis invariant.
    """
    N = len(h)
    E, Z = spectrum(h, delta)
    signs = np.sign(E)
    signs[np.abs(E)<=32*np.finfo(float).eps*max(1.,np.max(np.abs(E)))] = 0.
    u,v = Z[:N],Z[N:]
    F = .5*np.einsum('in,in,n->i',u,v,signs)
    n = float(np.einsum('in,in,n->',u,u,1-signs)/N)
    return U*F, float(np.min(np.abs(E))), n, E, Z


def solve(h, U, mix=.8, max_iter=1000):
    def update(d):
        rhs, gap, n, _, _ = evaluate(h,d,U)
        return rhs,gap,n
    return core.iterate(update, len(h), mix, max_iter)


def ft(a):
    """Unitary FFT, k/(2pi)=m/N, m=0,...,N-1."""
    return np.fft.fft(a,norm='ortho')


def validate():
    """Analytic/independent references. Raise on any failed test."""
    errs = {}
    def check(name, actual, expected, tol=2e-11):
        err = float(np.max(np.abs(np.asarray(actual)-np.asarray(expected))))
        print(f'{name:43s} {err:.3e}   {"PASS" if err<=tol else "FAIL"}')
        errs[name] = {'error':err,'tolerance':tol,'pass':bool(err<=tol)}
        if not np.isfinite(err) or err>tol:
            raise RuntimeError(f'Validation failed: {name}')
    N,U,d0 = 8,1.,.2
    x = np.arange(N)
    p = core.fibonacci_numerator(N)
    h,_,_ = normal_h(N,0.,0.)
    xi = -2*np.cos(2*np.pi*x/N)
    check('clean normal dispersion',np.linalg.eigvalsh(h),np.sort(xi))
    # Exact constant-Delta spectrum and local update, for ALL three paper points.
    for i,(V1,V2) in enumerate(POINTS['paper'],1):
        h,W,bonds = normal_h(N,V1,V2)
        # Independent literal matrix construction (including wrap bond).
        ref = np.zeros_like(h)
        for j in range(N):
            ref[j,j] = V1*np.cos(2*np.pi*p*j/N)
            b = -(1+V2*np.cos(2*np.pi*p*(j+.5)/N))
            ref[j,(j+1)%N] = ref[(j+1)%N,j] = b
        check(f'phase {i}: AA matrix',h,ref)
        mu = normal_half_mu(h)
        h = h-mu*np.eye(N)
        eps,phi = np.linalg.eigh(h)
        En = np.sqrt(eps**2+d0**2)
        refF = (np.abs(phi)**2) @ (d0/(2*En))
        rhs,gap,n,E,Z = evaluate(h,np.full(N,d0),U)
        check(f'phase {i}: exact BdG spectrum',E,np.sort(np.r_[-En,En]))
        check(f'phase {i}: exact local update',rhs,U*refF)
        check(f'phase {i}: exact filling',n,np.mean(1-eps/En))
        check(f'phase {i}: PHS',E,-E[::-1])
    # 1D BCS root independent of real-space iterative solver (N=8 has k=pi/2).
    h,_,_ = normal_h(N,0.,0.)
    bcs = brentq(lambda d: U*np.mean(.5/np.hypot(xi,d))-1,1e-12,U)
    s = solve(h,U)
    check('clean self-consistent 1D BCS',s.delta,bcs,5e-8)
    check('clean excitation gap',s.qp_gap,np.min(np.hypot(xi,bcs)),5e-8)
    # Atomic limit, includes sites with finite and zero equilibrium pairing.
    # Values deliberately separated from the threshold |xi|=U/2.
    W = np.array([-.8,-.25,0.,.2,.9,-.15,.75,-.3])
    s = solve(np.diag(W),U)
    exact = np.sqrt(np.maximum(0.,(U/2)**2-W**2))
    check('atomic limit: every local Delta',s.delta,exact,5e-8)
    # FFT of exact constant + cosine; indices distinct for N=8,p=5.
    A=.4
    d=d0*(1+A*np.cos(2*np.pi*p*x/N))
    expect=np.zeros(N,complex); expect[0]=np.sqrt(N)*d0
    expect[p]=expect[-p]=np.sqrt(N)*d0*A/2
    check('FFT: analytic three coefficients',ft(d),expect)
    check('FFT: direct DFT',ft(d),np.exp(-2j*np.pi*np.outer(x,x)/N)@d/np.sqrt(N))
    check('FFT: Parseval',np.sum(np.abs(ft(d))**2),np.sum(np.abs(d)**2))
    # Translation covariance for a nonuniform trial field in a QP Hamiltonian.
    h,_,_=normal_h(N,3.,.5); h-=normal_half_mu(h)*np.eye(N)
    perm=np.roll(x,2)
    r,*_=evaluate(h,d,U)
    rr,*_=evaluate(h[np.ix_(perm,perm)],d[perm],U)
    check('QP local update: translation covariance',rr,r[perm])
    print(f'PASS: {len(errs)} analytic/numerical checks')
    return errs


def run_case(args, phase):
    N,U=args.N,args.U
    V1,V2=POINTS[args.model][list(LABELS).index(phase)]
    h,W,bonds=normal_h(N,V1,V2)
    mu=normal_half_mu(h) if args.mu=='half' else 0.
    h-=mu*np.eye(N)
    path=args.output/f'phase_{phase}.npz'
    if path.exists(): raise FileExistsError(f'{path} exists; use a new output directory')
    print(f'{phase}: N={N}, U={U:g}, V1={V1:g}, V2={V2:g}, mu={mu:.8g}',flush=True)
    s=solve(h,U,args.mix,args.max_iter)
    rhs,gap,n,E,Z=evaluate(h,s.delta,U)
    residual=float(np.max(np.abs(rhs-s.delta)))
    if residual>1.01*(core.ATOL+core.RTOL*np.max(np.abs(s.delta))):
        raise RuntimeError('Final residual failed')
    if np.max(np.abs(s.delta))<=core.AMPLITUDE_FLOOR:
        raise RuntimeError('Pairing amplitude unresolved; cannot interpret Delta spectrum')
    # Paper caption: LOWER SPECTRAL EDGE, not minimum positive excitation gap.
    idx=0 if args.state=='lower' else int(np.flatnonzero(E>1e-12)[0])
    u,v=Z[:N,idx],Z[N:,idx]
    mult=int(np.sum(np.abs(E-E[idx])<=1e-9*max(1.,abs(E[idx]))))
    if mult>1: print(f'NOTE: edge degeneracy {mult}; individual eigenvector is basis dependent')
    uk,dk=ft(u),ft(s.delta)
    Bz=np.r_[h@u+s.delta*v,s.delta*u-h@v]
    eigerr=float(np.max(np.abs(Bz-E[idx]*Z[:,idx])))
    phserr=float(np.max(np.abs(E+E[::-1])))
    parseerr=float(max(abs(np.sum(abs(uk)**2)-np.sum(abs(u)**2)),
                       abs(np.sum(abs(dk)**2)-np.sum(abs(s.delta)**2))))
    if eigerr>1e-9 or phserr>1e-9 or parseerr>1e-9:
        raise RuntimeError('Final spectral/FFT check failed')
    metadata=dict(N=N,p=core.fibonacci_numerator(N),U=U,V1=V1,V2=V2,
        model=args.model,phase=phase,mu=mu,mu_mode=args.mu,state=args.state,
        edge_energy=float(E[idx]),edge_multiplicity=mult,qp_gap=gap,filling=n,
        iterations=s.iterations,residual=residual,seconds=s.seconds,
        mean_delta=float(np.mean(abs(s.delta))),max_delta=float(np.max(abs(s.delta))),
        eigerr=eigerr,phserr=phserr,parseval_error=parseerr,mix=args.mix,
        parent_sha256=hashlib.sha256(Path(core.__file__).read_bytes()).hexdigest())
    tmp=path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,metadata=json.dumps(metadata),x=np.arange(N),
        k_over_2pi=np.arange(N)/N,W=W,bonds=bonds,delta=s.delta,u=u,v=v,
        u_k=uk,delta_k=dk,all_energies=E)
    tmp.replace(path)
    print(f'Saved {path} | {s.iterations} evaluations | residual={residual:.3e}',flush=True)


def plot(output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    data=[]
    for phase in LABELS:
        with np.load(output/f'phase_{phase}.npz',allow_pickle=False) as f:
            data.append((json.loads(str(f['metadata'])),f['k_over_2pi'].copy(),
                         abs(f['u_k'])**2,abs(f['delta_k'])**2))
    keys=('N','U','model','mu_mode','state','parent_sha256','mix')
    for m,_,_,_ in data:
        if any(m[k]!=data[0][0][k] for k in keys):
            raise RuntimeError('Do not mix different model/solver configurations')
    fig,axes=plt.subplots(3,2,figsize=(9,8),sharex=True,layout='constrained')
    for i,(m,k,up,dp) in enumerate(data):
        for j,values in enumerate((up,dp)):
            ax=axes[i,j]
            ax.plot(k,values,lw=.85)
            ax.set_xlim(0,1); ax.set_ylim(bottom=0)
            ax.set_ylabel(r'$|u_k|^2$' if j==0 else r'$|\Delta_k/t|^2$')
            ax.set_title(f'({"abcdef"[i+3*j]}) {LABELS[m["phase"]]}: V1={m["V1"]:g}, V2={m["V2"]:g}',fontsize=10)
            ax.grid(alpha=.15)
        # Separate inspectable power data for each panel pair.
        np.savetxt(output/f'phase_{m["phase"]}_fourier.csv',np.c_[k,up,dp],delimiter=',',
                   header='k_over_2pi,u_power,delta_power_over_t2',comments='')
    for ax in axes[-1]: ax.set_xlabel(r'$k/(2\pi)$')
    m=data[0][0]
    fig.suptitle(f'1D {m["model"].upper()} | N={m["N"]}, U/t={m["U"]:g} | {m["state"]} spectral edge')
    for ext in ('png','svg'): fig.savefig(output/f'fig2_1d.{ext}',dpi=300)
    plt.close(fig)
    with (output/'summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(m)); writer.writeheader()
        writer.writerows(row[0] for row in data)
    print(f'Saved figure and CSV files in {output}')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    v=sub.add_parser('validate'); v.add_argument('--output',type=Path)
    r=sub.add_parser('run'); r.add_argument('--N',type=int,default=89)
    r.add_argument('--U',type=float,default=1.)
    r.add_argument('--model',choices=POINTS,default='aa')
    r.add_argument('--phase',choices=['all',*LABELS],default='all')
    r.add_argument('--mu',choices=['half','zero'],default='half')
    r.add_argument('--state',choices=['lower','gap'],default='lower')
    r.add_argument('--mix',type=float,default=.8); r.add_argument('--max-iter',type=int,default=1000)
    r.add_argument('--output',type=Path,required=True)
    q=sub.add_parser('plot'); q.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.command=='validate':
        result=validate()
        if a.output:
            a.output.mkdir(parents=True,exist_ok=True)
            (a.output/'validation.json').write_text(json.dumps(result,indent=2)+'\n')
    elif a.command=='plot': plot(a.output)
    else:
        if not np.isfinite(a.U) or a.U<=0 or not 0<a.mix<=1 or a.max_iter<1:
            p.error('Require U>0, 0<mix<=1, max-iter>=1')
        core.fibonacci_numerator(a.N)
        a.output.mkdir(parents=True,exist_ok=True)
        for phase in (LABELS if a.phase=='all' else [a.phase]): run_case(a,phase)
        if a.phase=='all': plot(a.output)

if __name__=='__main__': main()
