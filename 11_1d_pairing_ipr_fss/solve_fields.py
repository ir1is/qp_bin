"""Regenerate the fields from project 10, with dense or accelerated SC steps.
Run from the project directory. For a compiler-free analysis of the saved
fields use pairing_ipr.py. The optional quadrature is for field proposals
only: pairing_ipr.py checks the full residual by direct diagonalization.
"""
from pathlib import Path
import sys, argparse, ctypes as ct
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'10_1d_quasiperiodic_fourier'))
import qp_fig2_1d as q
import numpy as np

ARCHIVE = Path(__file__).resolve().parent / 'supplementary' / 'data'

def backend(path, nfreq):
    # For B real symmetric, sign(B)/2 = -integral_0^inf Re(i*w-B)^(-1) dw/pi.
    # Tangent map and Gauss-Legendre; off-diagonal Nambu blocks give F.
    z,w = np.polynomial.legendre.leggauss(nfreq)
    om = np.tan(np.pi*(z+1)/4)
    coeff = w*(1+om**2)/4
    fn = ct.CDLL(str(path.resolve())).anomalous
    ptr = np.ctypeslib.ndpointer(np.float64, ndim=1, flags='C_CONTIGUOUS')
    fn.argtypes = [ct.c_int,ct.c_int]+[ptr]*6
    fn.restype = None
    def field(xi, bonds, d):
        out = np.empty_like(d)
        fn(len(xi),nfreq,xi,bonds,d,om,coeff,out)
        return out
    # Compare a complete nonuniform update with the dense calculation.
    for a,b in q.POINTS['paper']:
        h,W,bonds = q.normal_h(34,a,b)
        mu = q.normal_half_mu(h)
        d = .19+.08*np.cos(np.arange(len(h)))
        exact = q.evaluate(h-mu*np.eye(len(h)),d,1.)[0]
        np.testing.assert_allclose(field(W-mu,bonds,d),exact,atol=2e-12,rtol=0.)
    return field

def critical_tolerance_test(fast, target):
    """Refine the N=2584 critical field and verify it once by dense BdG."""
    import csv
    N=2584
    h,W,bonds=q.normal_h(N,1.,2.)
    mu=q.normal_half_mu(h)
    h-=mu*np.eye(N)
    with np.load(ARCHIVE / 'fields.npz') as fields:
        d0=fields['N2584_III']
    d=d0.copy()
    for i in range(100):
        new=fast(W-mu,bonds,d) if fast else q.evaluate(h,d,1.)[0]
        if max(abs(new-d))<=1.e-13: break
        d+=.8*(new-d)
    else:
        raise ArithmeticError('Refinement failed')
    rhs,_,_,e,_=q.evaluate(h,d,1.)
    with np.load(ARCHIVE / 'edge_III.npz') as edge:
        old=edge['E']
    record=dict(N=N,phase='III',additional_updates=i,max_field_change=max(abs(d-d0)),
                dense_residual=max(abs(rhs-d)),old_splitting=old[1]-old[0],
                E0=e[0],E1=e[1],E2=e[2],new_splitting=e[1]-e[0])
    if not (record['dense_residual']<2.e-13 and
            abs(record['new_splitting']-record['old_splitting'])<2.e-12):
        raise ArithmeticError(record)
    with target.open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=record)
        writer.writeheader()
        writer.writerow(record)
    print(record)

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--library',type=Path,help='Optional shared library compiled from supplementary/green.cpp')
    ap.add_argument('--nfreq',type=int,default=80)
    ap.add_argument('--sizes',nargs='+',type=int,default=[34,55,89,144,233,377,610,987,1597,2584])
    ap.add_argument('--out',type=Path,default=Path('recomputed.npz'))
    ap.add_argument('--critical-test',type=Path,metavar='CSV',help='Only tighten the archived critical field and check the splitting')
    args = ap.parse_args()
    target = args.critical_test or args.out
    if target.exists(): ap.error('Choose an unused output path.')
    fast = backend(args.library,args.nfreq) if args.library else None
    if args.critical_test: return critical_tolerance_test(fast, target)
    fields = {}
    for N in args.sizes:
        if N<8: ap.error('Choose Fibonacci lengths >= 8.')
        for phase,(a,b) in zip(q.LABELS,q.POINTS['paper']):
            h,W,bonds = q.normal_h(N,a,b)
            mu = q.normal_half_mu(h)
            if fast:
                def update(d):
                    return fast(W-mu,bonds,d),float('nan'),float('nan')
                sol = q.core.iterate(update,N,.8,3000)
            else:
                sol = q.solve(h-mu*np.eye(N),1.,.8,3000)
            tag = f'N{N}_{phase}'
            fields[tag] = sol.delta
            fields[tag+'_iter'] = sol.iterations
            print(tag,sol.iterations,sol.delta.mean(),sol.delta.max(),flush=True)
        tmp = args.out.with_suffix('.partial.npz')
        np.savez_compressed(tmp,**fields)
    tmp.replace(args.out)
if __name__ == '__main__':
    main()
