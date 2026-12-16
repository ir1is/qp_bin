"""Independent real-space fit and Fourier comparison for Fig. 2(b).
Usage: python localized_analysis.py --data data --out localized_analysis
All energies are in units t=1. Original NPZ is not modified.
"""
import argparse, csv
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def main(src, out):
    out.mkdir(parents=True, exist_ok=True)
    with np.load(src/"edge_II.npz") as z:
        u, v, delta, E = z["U"][:,0], z["V"][:,0], z["delta"], float(z["E"][0])
    N = len(u)
    summary = src/"summary.csv" if (src/"summary.csv").exists() else src.parent/"summary.csv"
    with summary.open(newline="", encoding="utf-8-sig") as f:
        row = next(r for r in csv.DictReader(f) if r["phase"]=="II" and int(r["N"])==N)
    p = int(row["p"])
    V1, V2, mu = (float(row[s]) for s in ("V1","V2","mu"))
    x = np.arange(N)
    x0 = int(np.argmax(abs(u)))
    j = (x-x0+N//2)%N-N//2
    d = abs(j)
    def fit(q):
        g = q**d
        C = np.vdot(g,u)/np.vdot(g,g)
        return np.linalg.norm(u-C*g)**2, C
    q = minimize_scalar(lambda q:fit(q)[0], bounds=(0,0.99999), method="bounded",
                        options={"xatol":1e-14}).x
    err,C = fit(q)
    ell = -1/np.log(q)
    model = C*q**d
    r = u-model
    theta = 2*np.pi*((p*x)%N)/N
    W = V1*np.cos(theta)
    tr = 1+V2*np.cos(theta+np.pi*p/N)
    tl = np.roll(tr,1)
    def h(a):
        return -tr*np.roll(a,-1)-tl*np.roll(a,1)+(W-mu)*a
    ru = h(u)+delta*v-E*u
    rv = delta*u-h(v)-E*v
    rm = h(model)+delta*v-E*model
    fft = lambda a: np.fft.fftshift(np.fft.fft(a,norm="ortho"))
    k = 2*np.pi*np.fft.fftshift(np.fft.fftfreq(N))
    uk, mk, rk = fft(u),fft(model),fft(r)
    P = abs(uk)**2
    A = abs(C)**2/N*((1-q*q)/(1-2*q*np.cos(k)+q*q))**2
    cross = 2*np.real(np.conj(mk)*rk)
    ratio = np.full(N,np.nan)
    np.divide(np.roll(u,-1),u,out=ratio,where=abs(u)>1e-12)
    # CSVs preserve signed real amplitudes and complex Fourier coefficients.
    np.savetxt(out/"edge_II_real.csv",np.column_stack([x,j,u,v,delta,W,tl,tr,model,r,ratio,ru,rv,rm]),
               delimiter=",",header="x,x_minus_x0,u,v,delta,W,t_left,t_right,u_exp,u_minus_exp,u_next_over_u,res_u,res_v,res_u_exp_same_v",comments="",fmt=["%d","%d"]+["%.17g"]*12)
    np.savetxt(out/"edge_II_fourier.csv",np.column_stack([k,k/(2*np.pi),uk.real,uk.imag,P,A,abs(mk)**2,abs(rk)**2,cross,P-A]),
               delimiter=",",header="k,k_over_2pi,u_k_real,u_k_imag,P_BdG,P_exp_analytic,P_exp_FFT,P_residual,interference,P_difference",comments="",fmt="%.17g")
    met=dict(N=N,p=p,V1=V1,V2=V2,mu=mu,E=E,x0=x0,q=q,ell=ell,C=C,
             electron_norm2=np.vdot(u,u).real,fit_norm2=np.vdot(model,model).real,
             rel_L2_real=np.sqrt(err)/np.linalg.norm(u),
             rel_L2_power=np.linalg.norm(P-A)/np.linalg.norm(P),
             P0_BdG=P[N//2],P0_exp=A[N//2],Ppi_BdG=P[0],Ppi_exp=A[0],
             sum_u=u.sum(),sum_exp=model.sum(),sum_residual=r.sum(),
             BdG_res_u_inf=max(abs(ru)),BdG_res_v_inf=max(abs(rv)),
             exp_res_u_same_v_inf=max(abs(rm)),
             analytic_vs_discrete_fft_max=max(abs(A-abs(mk)**2)),
             power_decomposition_max=max(abs(P-abs(mk)**2-abs(rk)**2-cross)),
             parseval_error=abs(P.sum()-np.vdot(u,u).real))
    for lo,hi in [(1,5),(2,10),(5,20),(10,30)]:
        mask=(j>=lo)&(j<=hi)&(abs(u)>1e-12)
        if mask.sum()>1:
            slope=np.polyfit(j[mask],np.log(abs(u[mask])),1)[0]
            met[f"ell_logfit_{lo}_{hi}"]=-1/slope
    with (out/"fit_summary.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f);w.writerow(["quantity","value"]);w.writerows(met.items())
    # Round-trip checks of the primary CSV exports.
    rr=np.loadtxt(out/"edge_II_real.csv",delimiter=",",skiprows=1)
    ff=np.loadtxt(out/"edge_II_fourier.csv",delimiter=",",skiprows=1)
    assert np.array_equal(rr[:,2],u) and np.array_equal(rr[:,3],v) and np.array_equal(rr[:,4],delta)
    assert np.array_equal(ff[:,4],P)
    assert met["analytic_vs_discrete_fft_max"]<1e-14
    assert max(met["BdG_res_u_inf"],met["BdG_res_v_inf"])<1e-9
    fig,ax=plt.subplots(1,2,figsize=(10,4.2))
    mask=abs(j)<=15
    ii=np.argsort(j[mask])
    ax[0].semilogy(j[mask][ii],abs(u[mask][ii]),"o-",label="BdG")
    ax[0].semilogy(j[mask][ii],abs(model[mask][ii]),"--",label="Exponential fit")
    ax[0].set(xlabel="x - x0 (sites)",ylabel="|u(x)|",title="(a) Real-space profile")
    ax[1].plot(k/(2*np.pi),P,label="BdG FFT")
    ax[1].plot(k/(2*np.pi),A,"--",label=fr"Exponential, $\ell={ell:.3f}$")
    ax[1].set(xlabel=r"$k/(2\pi)$",ylabel=r"$|u_k|^2$",title="(b) Fourier intensity",xlim=(-.5,.5),ylim=(0,None))
    for a in ax: a.legend(frameon=False);a.grid(alpha=.2)
    fig.tight_layout();fig.savefig(out/"localized_comparison.png",dpi=220);plt.close(fig)
    for name,value in met.items(): print(name,value)
    print("x-x0, u, exponential, W, t_left, t_right, delta, u_next/u, residual")
    for a in range(7):
        i=(x0+a)%N
        print(a,*[f"{z:.8g}" for z in (u[i],model[i],W[i],tl[i],tr[i],delta[i],ratio[i],ru[i])])
    print("CSV round trip and BdG/FFT identities PASS")

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data",type=Path,default=Path("data"))
    ap.add_argument("--out",type=Path,default=Path("localized_analysis"))
    args=ap.parse_args()
    main(args.data,args.out)

