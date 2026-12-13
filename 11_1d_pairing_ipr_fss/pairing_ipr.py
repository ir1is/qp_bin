"""Figs. 2 and 3 of Oliveira et al.: analyse saved real fields by full BdG.
Default: read supplementary/data/fields.npz; write fresh CSVs + figures under ./results/.
Requires project 10 next to this directory. Units t=1, g=1, T=0, PBC.
"""
from pathlib import Path
import argparse, csv, sys
import re
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'10_1d_quasiperiodic_fourier'))
import qp_fig2_1d as q
import numpy as np

PROJECT = Path(__file__).resolve().parent
ARCHIVE = PROJECT / 'supplementary' / 'data'

def ipr(a):
    w = np.abs(a)**2
    if not np.all(np.isfinite(w)) or w.sum() == 0:
        raise ValueError('IPR needs a finite nonzero field')
    return (w @ w)/w.sum()**2

def write(file,rows):
    with open(file,'w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

def final_check(N,phase,d,iterations,out):
    if d.shape!=(N,) or not np.isrealobj(d) or d.max()<=q.core.AMPLITUDE_FLOOR:
        raise ValueError('Expected one resolved real field per chain')
    a,b=q.POINTS['paper'][list(q.LABELS).index(phase)]
    h,W,bonds=q.normal_h(N,a,b)
    mu=q.normal_half_mu(h)
    h-=mu*np.eye(N)
    rhs,gap,filling,E,Z=q.evaluate(h,d,1.)
    res=np.max(abs(rhs-d))
    ph=np.max(abs(E+E[::-1]))
    limit=q.core.ATOL+q.core.RTOL*np.max(abs(d))
    if not (res<=limit and ph<=1e-10):
        raise RuntimeError(f'{phase} {N}: spectral residual {res:g} or PHS {ph:g} failed')
    # Eq. (11): sum fourth powers separately, THEN average over all 2N states.
    mipr=np.sum([np.square(np.square(z)).sum() for z in Z.T])/(2*N)
    mult=np.count_nonzero(abs(E-E[0])<=1.e-9*max(1.,abs(E[0])))
    row=dict(N=N,p=q.core.fibonacci_numerator(N),phase=phase,V1=a,V2=b,mu=mu,
             iterations=int(iterations),mean_delta=np.mean(abs(d)),max_delta=max(abs(d)),
             IPR_delta=ipr(d),N_IPR_delta=N*ipr(d),MIPR_BdG=mipr,edge_energy=E[0],
             edge_multiplicity=mult,qp_gap=gap,filling=filling,residual=res,phs_error=ph)
    if N==2584:
        np.savez_compressed(out/f'edge_{phase}.npz',delta=d,E=E[:max(mult+1,3)],
                            U=Z[:N,:mult],V=Z[N:,:mult])
    return row

def analyse(fields,out):
    rows=[]
    with np.load(fields,allow_pickle=False) as archive:
        sizes=sorted({int(m[1]) for key in archive if (m:=re.fullmatch(r'N(\d+)_I',key))})
        for N in sizes:
            for phase in q.LABELS:
                key=f'N{N}_{phase}'
                row=final_check(N,phase,archive[key],archive[key+'_iter'],out)
                print(key,'IPR, MIPR, residual, multiplicity:',
                      row['IPR_delta'],row['MIPR_BdG'],row['residual'],row['edge_multiplicity'],flush=True)
                rows.append(row)
            write(out/'fss.csv',rows)
    return rows

def power(a):
    return abs(q.ft(a))**2

def checks(out,rows,reference=None):
    """Test both sides independently, using direct Fourier sums and spectral identities."""
    tests=[]
    def test(tag,val,ref=0.,tol=2e-11):
        err=float(np.max(abs(np.asarray(val)-np.asarray(ref))))
        tests.append(dict(check=tag,error=err,tolerance=tol))
        if not (err<=tol):
            raise ArithmeticError(f'{tag}: {err} > {tol}')
    N=34
    m=np.arange(N)
    p=q.core.fibonacci_numerator(N)
    wave=np.exp(2j*np.pi*p*m/N)/np.sqrt(N)
    test('plane wave',power(wave),m==p)
    test('single site',power((m==3).astype(float)),1/N)
    test('IPR uniform',ipr(np.ones(N)),1/N)
    test('IPR single site',ipr(m==3),1)
    a=.6
    d=.2*(1+a*np.cos(2*np.pi*p*m/N))
    v=np.zeros(N); v[0]=.2*np.sqrt(N); v[[p,-p]]=v[0]*a/2
    test('constant and cosine',q.ft(d),v)
    test('IPR of cosine',ipr(d),(1+3*a*a+3*a**4/8)/(N*(1+a*a/2)**2))
    for phase,(v1,v2) in zip(q.LABELS,q.POINTS['paper']):
        h,_,_=q.normal_h(N,v1,v2)
        h-=q.normal_half_mu(h)*np.eye(N)
        rhs,_,_,e,Z=q.evaluate(h,d,1.)
        assert np.all(e[N:]>1e-10)
        uk=np.fft.fft(Z[:N,N:],axis=0,norm='ortho')
        vk=np.fft.fft(Z[N:,N:],axis=0,norm='ortho')
        # Fourier transform of the single update, not of its input d.
        direct=[np.sum(np.roll(uk,-j,axis=0)*vk.conj())/np.sqrt(N) for j in m]
        test('full gap convolution '+phase,direct,q.ft(rhs))
    if reference:
        with open(reference,encoding='utf-8-sig') as f:
            original={r['phase']:r for r in csv.DictReader(f)}
        for row in rows:
            if row['N']!=2584: continue
            phase=row['phase']
            for key in ('N','p','V1','V2','mu','mean_delta','max_delta','edge_energy',
                        'qp_gap','filling','edge_multiplicity','iterations'):
                test('summary '+phase+' '+key,row[key],float(original[phase][key]),5e-9)
    if not any(r['N']==2584 for r in rows):
        write(out/'checks.csv',tests)
        return
    N=2584; m=np.arange(N); p=q.core.fibonacci_numerator(N)
    # Roots of unity indexed by integer residues: DFT independent of the FFT implementation.
    roots=np.exp(-2j*np.pi*m/N)/np.sqrt(N)
    table=[]; harmonics=[]
    for phase,(a,b) in zip(q.LABELS,q.POINTS['paper']):
        r=next(r for r in rows if r['N']==N and r['phase']==phase)
        with np.load(out/f'edge_{phase}.npz') as raw:
            u,v,d,e=(raw[k] for k in ('U','V','delta','E'))
        z=np.vstack([u,v])
        h,_,_=q.normal_h(N,a,b)
        h-=float(r['mu'])*np.eye(N)
        test('Gram '+phase,z.T@z,np.eye(z.shape[1]))
        arrays=np.column_stack([d,u,v])
        via_fft=np.fft.fft(arrays,axis=0,norm='ortho')
        via_sum=np.vstack([roots[(m[i:i+128,None]*m)%N]@arrays for i in range(0,N,128)])
        test('direct DFT u and v '+phase,via_fft[:,1:],via_sum[:,1:])
        test('direct DFT delta '+phase,via_fft[:,0],via_sum[:,0])
        test('Parseval '+phase,np.sum(abs(via_fft)**2,axis=0),np.sum(arrays**2,axis=0))
        test('DC '+phase,power(d)[0],N*d.mean()**2)
        test('fftshift '+phase,np.fft.ifftshift(np.fft.fftshift(via_fft,axes=0),axes=0),via_fft,0.)
        Q=2*np.pi*p/N; k=2*np.pi*m/N
        def hk(y):
            return (-2*np.cos(k)-float(r['mu']))*y+sum(
                (a/2-b*np.cos(k-s*Q/2))*np.roll(y,s*p) for s in (-1,1))
        for j in range(u.shape[1]):
            l,rh=u[:,j],v[:,j]
            res=np.r_[h@l+d*rh,d*l-h@rh]-e[j]*z[:,j]
            tag=f'{phase} vector {j}'
            test('real-space residual '+tag,res)
            test('momentum upper '+tag,hk(q.ft(l))+q.ft(d*rh),e[j]*q.ft(l))
            test('momentum lower '+tag,q.ft(d*l)-hk(q.ft(rh)),e[j]*q.ft(rh))
            table.append(dict(phase=phase,index=j,E=e[j],next_spacing=e[j+1]-e[j],
                u_norm2=l@l,v_norm2=rh@rh,res_inf=max(abs(res)),
                parity_expectation=(l@l[-m]+rh@rh[-m]),n_eff_x=1/ipr(l),
                u_P0=power(l)[0],u_max=max(power(l)),k_max=np.argmax(power(l))/N,
                n_eff_k=1/ipr(q.ft(l)),delta_P0=power(d)[0],delta_total=d@d))
        if phase=='III':
            if u.shape[1]!=2: raise ArithmeticError('Expected the N=2584 critical pair')
            rot=np.array([[1.,-1.],[1.,1.]])/np.sqrt(2)
            def avg(x): return np.mean(abs(np.fft.fft(x,axis=0,norm='ortho'))**2,axis=1)
            test('critical projector rotation',avg(u),avg(u@rot))
            test('critical orthogonality',z[:,0]@z[:,1])
            np.savetxt(out/'critical_fourier.csv',
                np.c_[m/N,power(u[:,0]),power(u[:,1]),avg(u),avg(u@rot)],
                delimiter=',',header='k_over_2pi,u0,u1,pair_average,rotated_average',comments='')
        for order in range(13):
            i=(order*p)%N
            harmonics.append(dict(phase=phase,order=order,bin=i,
                signed_k_over_2pi=(i+N//2)%N/N-.5,delta_power=power(d)[i],
                pair_fraction=(1 if order==0 else 2)*power(d)[i]/(d@d)))
    write(out/'edge_checks.csv',table)
    write(out/'harmonics.csv',harmonics)
    write(out/'checks.csv',tests)

def symmetry_check(N,phase,d):
    """Reflection x -> -x. Resolve even and odd sectors before diagonalization.
    Near-degenerate states can otherwise be mixed by the eigensolver.
    """
    from scipy.sparse import csr_matrix
    a,b=q.POINTS['paper'][list(q.LABELS).index(phase)]
    h,_,_=q.normal_h(N,a,b)
    mu=q.normal_half_mu(h)
    h-=mu*np.eye(N)
    m=np.arange(N)
    err=max(np.max(abs(d-d[-m])),np.max(abs(h-h[np.ix_(-m,-m)])))
    if err>1e-12: raise ValueError('Reflection symmetry is required for this check')
    # Symmetrise round-off only.
    h=.5*(h+h[np.ix_(-m,-m)])
    d=.5*(d+d[-m])
    pair=np.arange(1,(N+1)//2)
    fixed=np.array([0,N//2] if N%2==0 else [0])
    tot=0.; record=dict(N=N,phase=phase,reflection_error=err)
    for parity,label in [(1,'even'),(-1,'odd')]:
        # Columns are (|x> +/- |-x>)/sqrt(2) plus even fixed points.
        sites=fixed if parity==1 else fixed[:0]
        M=len(pair)+len(sites)
        j=np.arange(len(pair))
        P=csr_matrix((np.r_[np.ones(len(pair))/np.sqrt(2),
                      np.full(len(pair),parity/np.sqrt(2)),np.ones(len(sites))],
                     (np.r_[pair,N-pair,sites],np.r_[j,j,np.arange(len(pair),M)])),shape=(N,M))
        H=(P.T@h)@P
        E,Z=q.spectrum(H,d[np.r_[pair,sites]])
        # For a reflected pair: 2 |c/sqrt(2)|^4 = |c|^4 / 2.
        wt=np.ones(M);wt[:len(pair)]=.5
        for block in (Z[:M],Z[M:]):
            tot+=sum(wt@np.square(np.square(col)) for col in block.T)
        record['E0_'+label]=E[0]
        record['E1_'+label]=E[1]
        record['u_DC_'+label]=power(P@Z[:M,0])[0]
    record['MIPR_parity']=tot/(2*N)
    return record

def parity_all(fields,out,rows):
    data=[]
    with np.load(fields,allow_pickle=False) as archive:
        for row in rows:
            N,ph=int(row['N']),row['phase']
            p=symmetry_check(N,ph,archive[f'N{N}_{ph}'])
            if abs(min(p['E0_even'],p['E0_odd'])-row['edge_energy'])>2e-11:
                raise ArithmeticError('Parity sector edge disagrees with full diagonalization')
            if N==2584 and ph=='III':
                with np.load(out/'edge_III.npz') as edge:
                    np.testing.assert_allclose(edge['E'][:2],[p['E0_even'],p['E0_odd']],
                                               atol=2e-11,rtol=0.)
            data.append(p)
            print('Parity',N,ph,p['MIPR_parity'],flush=True)
    write(out/'parity.csv',data)
    return data

def scaling(rows,parity,out):
    curves={}
    fits=[]
    for phase in q.LABELS:
        group=sorted([r for r in rows if r['phase']==phase],key=lambda r:r['N'])
        ns=np.array([r['N'] for r in group])
        alt={int(r['N']):float(r['MIPR_parity']) for r in parity if r['phase']==phase}
        measures={k:np.array([r[k] for r in group]) for k in ('IPR_delta','MIPR_BdG')}
        measures['MIPR_parity']=np.array([alt[int(n)] for n in ns])
        curves[phase]=(ns,measures)
        for key,y in measures.items():
            for nmin in [34,144,233,377,610]:
                sel=ns>=nmin
                if sel.sum()<3: continue
                xlog,ylog=np.log(ns[sel]),np.log(y[sel])
                slope,intercept=np.polyfit(xlog,ylog,1)
                fits.append(dict(phase=phase,observable=key,N_min=min(ns[sel]),N_max=max(ns),
                    points=len(xlog),alpha=-slope,prefactor=np.exp(intercept),
                    rms_log_error=np.sqrt(np.mean((ylog-intercept-slope*xlog)**2))))
    if fits: write(out/'fits.csv',fits)
    return curves

def compare_localized(out,csvpath):
    original=np.loadtxt(csvpath,delimiter=',',skiprows=1)
    with np.load(out/'edge_II.npz') as raw:
        expected=np.c_[np.arange(2584)/2584,power(raw['U'][:,0]),power(raw['delta'])]
    np.testing.assert_allclose(expected,original,atol=2e-10,rtol=0.)
    with open(out/'checks.csv','a',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        for label,err in zip(['k','u','delta'],np.max(abs(original-expected),axis=0)):
            w.writerow(['HPC phase II '+label,err,2e-10])

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fields',type=Path,default=ARCHIVE / 'fields.npz')
    parser.add_argument('--out',type=Path,default=Path('results'))
    parser.add_argument('--no-reference',action='store_true',help='Skip comparison with archived N=2584 HPC files')
    args=parser.parse_args()
    args.out.mkdir(exist_ok=False,parents=True)
    out=args.out
    rows=analyse(args.fields,out)
    checks(out,rows,None if args.no_reference else PROJECT / 'data' / 'summary.csv')
    if not args.no_reference and any(r['N']==2584 for r in rows):
        compare_localized(out,ARCHIVE / 'phase_II_fourier.csv')
    parity=parity_all(args.fields,out,rows)
    scaling(rows,parity,out)
    from plot_results import draw
    draw(out,out/'figures')
    print('Checks passed. Results:',out)

if __name__=='__main__':
    main()
