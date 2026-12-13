"""Redraw plots without an eigensolve: python plot_results.py [--data data --out replotted]."""
import argparse, csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ink,quiet='#142E42','#546D7C'
blue,red,teal='#1266A4','#BD4D28','#008277'
phases=['I','II','III']
labels=['I   Extended','II   Localized','III   Critical']
colors=[blue,red,teal]
markers=['o','s','^']
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
    'axes.edgecolor':'#A1B2BA','axes.labelcolor':ink,'text.color':ink,
    'xtick.color':quiet,'ytick.color':quiet,'xtick.labelsize':9,'ytick.labelsize':9,
    'axes.titleweight':'bold','axes.titlesize':11,'mathtext.fontset':'dejavusans',
    'legend.frameon':False,'legend.fontsize':9,'axes.axisbelow':True})

def save(fig,path):
    fig.savefig(path,dpi=200,bbox_inches='tight',pad_inches=.12,facecolor='white')
    plt.close(fig)

def base(ax):
    ax.grid(axis='y',color='#DDE6EB',linewidth=.65)
    ax.set_xlim(-.5,.5)
    ax.set_xticks([-.5,-.25,0,.25,.5])
    ax.set_ylim(bottom=0)

def source_file(src, name):
    """Use fresh analysis outputs first; fall back to the archived supplementary data."""
    primary = src / name
    if primary.is_file():
        return primary
    if src.resolve() == (Path(__file__).resolve().parent / 'data'):
        return src.parent / 'supplementary' / 'data' / name
    return primary

def fourier(src,out):
    N,p=2584,1597
    f=np.fft.fftshift(np.fft.fftfreq(N))
    def P(d): return np.fft.fftshift(abs(np.fft.fft(d,norm='ortho'))**2)
    fig,aa=plt.subplots(3,2,figsize=(10.2,7.15),sharex=True)
    fig.subplots_adjust(hspace=.47,wspace=.25)
    for i,phase in enumerate(phases):
        with np.load(source_file(src, f'edge_{phase}.npz')) as raw:
            u,d=raw['U'][:,0],raw['delta']
        for j,y in enumerate([P(u),P(d)]):
            ax=aa[i,j]
            letter='abcdef'[i+3*j]
            ax.set_title('('+letter+')   '+labels[i],loc='left',pad=6)
            if i==1 and j==0:
                ax.plot(f,y,lw=1.65,color=blue)
            else:
                ax.vlines(f,0,y,color=[blue,teal][j],lw=.95,zorder=3)
            ax.set_ylim(0,1.10*max(y))
            ax.set_ylabel([r'$|u_{0,k}|^2$',r'$|\Delta_k/t|^2$'][j])
            if i==2: ax.set_xlabel(r'$k/(2\pi)$')
            base(ax)
    save(fig,out/'centered_linear.png')
    # Markers are at calculated bins independent of FFT maxima.
    fig,aa=plt.subplots(3,1,figsize=(10.1,6.45),sharex=True)
    fig.subplots_adjust(hspace=.53)
    for i,phase in enumerate(phases):
        with np.load(source_file(src, f'edge_{phase}.npz')) as raw: y=P(raw['delta'])
        ax=aa[i]
        ax.set_title(labels[i],loc='left',pad=7)
        ax.set_ylabel(r'$|\Delta_k/t|^2$')
        ax.vlines(f,0,y,color=blue,lw=1.5,zorder=3)
        base(ax)
        ax.set_ylim(0,max(y)*1.32)
        orders=[[0,1,2],[0,2,4,6,8,10,12],[0,1,2,3]][i]
        for j in orders:
            for sign in ([1,-1] if j else [1]):
                idx=(sign*j*p+N//2)%N
                x=f[idx]
                ax.axvline(x,color=red,ls=(0,(3,3)),lw=.83,alpha=.83,zorder=2)
                ax.text(x,1.17*max(y),str(j),ha='center',va='center',fontsize=9,
                        color=red,bbox=dict(facecolor='white',edgecolor='none',pad=.65))
    aa[-1].set_xlabel(r'Folded momentum $k/(2\pi)$')
    aa[0].legend(handles=[Line2D([],[],color=blue,label='Computed power'),
                     Line2D([],[],color=red,ls='--',label=r'Predicted position  •  label $=|j|$ for $jQ$')],
                     ncol=2,loc='lower right',bbox_to_anchor=(1,1.005),borderaxespad=0)
    save(fig,out/'pairing_harmonics.png')
    with np.load(source_file(src, 'edge_III.npz')) as raw:
        a,b=[P(u) for u in raw['U'].T]
    fig,aa=plt.subplots(1,3,figsize=(10.25,2.7),sharey=True)
    fig.subplots_adjust(wspace=.14)
    for i,(ax,v,title) in enumerate(zip(aa,[a,b,.5*(a+b)],
                ['0   Even state','1   Odd state','Two-state average'])):
        base(ax)
        ax.vlines(f,0,v,color=[blue,red,teal][i],lw=.82)
        ax.set_title(title,loc='left')
        ax.set_ylim(0,1.08*max(a.max(),b.max()))
        ax.set_xlabel(r'$k/(2\pi)$')
        ax.set_xticks([-.5,-.25,0,.25,.5])
    aa[0].set_ylabel('Electron Fourier power')
    save(fig,out/'critical_pair.png')

def fss(src,out):
    def read(name):
        with open(source_file(src,name),encoding='utf-8-sig') as f: return list(csv.DictReader(f))
    rows=read('fss.csv')
    parity={(r['phase'],int(r['N'])):float(r['MIPR_parity']) for r in read('parity.csv')}
    fig,aa=plt.subplots(2,2,figsize=(10,7.35))
    fig.subplots_adjust(hspace=.47,wspace=.27,top=.88)
    n=np.array(sorted({int(r['N']) for r in rows}))
    for i,phase in enumerate(phases):
        group=sorted([r for r in rows if r['phase']==phase],key=lambda r:int(r['N']))
        mipr=np.array([parity[phase,j] for j in n])
        direct=np.array([float(r['MIPR_BdG']) for r in group])
        ipr=np.array([float(r['IPR_delta']) for r in group])
        for ax,y in zip(aa.flat,[mipr,ipr,direct,n*ipr]):
            ax.plot(n,y,marker=markers[i],ms=4.8,lw=1.6,color=colors[i],label=labels[i])
    aa[0,1].plot(n,1/n,ls='--',color=quiet,lw=1.3)
    aa[1,1].axhline(1,ls='--',color=quiet,lw=1.3)
    if len(n)>1:
        aa[0,0].axhline(.26,ls=':',color=quiet)
        aa[0,0].plot(n,1/n,'--',color=quiet,lw=1.3)
    titles=['(a)   BdG modes by reflection parity','(b)   Pairing field in real space',
            '(c)   BdG modes without parity resolution','(d)   Test for a constant prefactor']
    lines=['Dotted: constant guide.  Dashed: slope −1.','Dashed: uniform field, 1/N.',
           'Same spectrum; near-degenerate vectors may mix.','Dashed: uniform field, C = 1.']
    for i,ax in enumerate(aa.flat):
        ax.set_xscale('log')
        if i!=3: ax.set_yscale('log')
        else: ax.set_ylim(0,9.3)
        ax.set_xlabel('Chain length  N',labelpad=2)
        ax.set_ylabel([r'$\mathrm{MIPR}_{\rm BdG}$',r'$\mathrm{IPR}_{\Delta}$',
                       r'$\mathrm{MIPR}_{\rm BdG}$',r'$N\,\mathrm{IPR}_{\Delta}$'][i])
        ax.set_title(titles[i],loc='left',pad=19)
        ax.text(0,1.027,lines[i],transform=ax.transAxes,color=quiet,fontsize=8.5)
        ax.grid(axis='y',color='#DDE6EB',linewidth=.65)
        ticks=n[::2] if len(n)>6 else n
        ticks=np.unique(np.r_[ticks[ticks<n[-1]/1.8],n[-1]])
        ax.set_xticks(ticks,labels=[str(k) for k in ticks])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    fig.legend(*aa[0,0].get_legend_handles_labels(),loc='upper center',ncol=3,
               bbox_to_anchor=(.5,1.01),fontsize=10)
    save(fig,out/'ipr_fss.png')

def draw(src,out):
    out.mkdir(exist_ok=True,parents=True)
    if all(source_file(src,f'edge_{p}.npz').is_file() for p in phases): fourier(src,out)
    fss(src,out)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=Path('data'))
    parser.add_argument('--out',type=Path,default=Path('replotted'))
    args=parser.parse_args()
    draw(args.data,args.out)
