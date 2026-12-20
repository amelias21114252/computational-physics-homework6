"""Computational Physics HW6: MCMC, simulated annealing, and random processes."""
from pathlib import Path
import math
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from scipy.stats import rankdata, norm

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 130})
GD = np.array([-2.56822, 10.97623, -1.00939])
LABELS = [r"$\log_{10}\phi^*$", r"$\log_{10}(M^*/M_\odot)$", r"$\alpha$"]

def save(fig, name):
    fig.savefig(FIG / (name + ".pdf"), bbox_inches="tight")
    plt.close(fig)

def schechter(x, theta):
    p, m, a = theta
    r = 10**(x - m)
    return np.log(10) * 10**p * r**(a + 1) * np.exp(-r)

def basic_rhat(a):
    m, n = a.shape
    W = a.var(axis=1, ddof=1).mean()
    B = n * a.mean(axis=1).var(ddof=1)
    return np.sqrt(((n-1)/n*W+B/n)/W)

def rank_rhat(a):
    half = a.shape[1] // 2
    a = np.concatenate((a[:, :half], a[:, -half:]), axis=0)
    def transform(y):
        r = rankdata(y.ravel(), method="average")
        return norm.ppf((r-3/8)/(r.size+1/4)).reshape(y.shape)
    return max(basic_rhat(transform(a)),
               basic_rhat(transform(np.abs(a-np.median(a)))))

def mcmc():
    x, y, sig = np.loadtxt(HERE / "smf_cosmos.dat").T
    lower = np.array([-5, 9, -3])
    upper = np.array([-1, 13, 1])
    def logp(t):
        if np.any(t < lower) or np.any(t > upper):
            return -np.inf
        return -.5*np.sum(((y-schechter(x,t))/sig)**2)
    # Fixed symmetric proposal, estimated from the HW2 optimum.
    h = 1e-5
    J = np.column_stack([(schechter(x, GD+h*e)-schechter(x, GD-h*e))/(2*h*sig)
                         for e in np.eye(3)])
    cov = np.linalg.inv(J.T @ J)
    chol = np.linalg.cholesky(cov*(2.38**2/3))
    starts = GD + np.array([[.16,-.15,.25],[-.15,.14,-.25],
                             [.10,.13,-.18],[-.10,-.12,.18]])
    n, burn = 30000, 5000
    chains = np.empty((4, n, 3)); rates = []
    for j, t in enumerate(starts):
        rng = np.random.default_rng(600+j)
        t = t.copy(); lp = logp(t); acc = 0
        for i in range(n):
            prop = t+chol @ rng.normal(size=3)
            trial = logp(prop)
            if np.log(rng.random()) < trial-lp:
                t, lp = prop, trial
                if i >= burn: acc += 1
            chains[j,i] = t
        rates.append(acc/(n-burn))
    post = chains[:,burn:]; flat = post.reshape(-1,3)
    q = np.percentile(flat, [16,50,84], axis=0)
    rh = [rank_rhat(post[:,:,i]) for i in range(3)]
    print("GD chi2:", -2*logp(GD))
    print("posterior [16,50,84]:\n",q, "\nRhat:",rh,"\nacceptance:",rates)
    assert max(rh) < 1.01, "Convergence criterion failed"
    fig, axs = plt.subplots(3,3,figsize=(8,8))
    for i in range(3):
        for j in range(3):
            ax = axs[i,j]
            if j>i: ax.axis("off"); continue
            if i==j:
                ax.hist(flat[:,i],bins=48,histtype="stepfilled",color="#5085a5",alpha=.8,density=True)
                ax.axvline(GD[i],color="#ba4c28",ls="--",label="HW2 best fit")
                for z in q[[0,2],i]: ax.axvline(z,color="0.35",ls=":",lw=1)
                ax.set_yticks([])
                if i==0: ax.legend(fontsize=8,frameon=False)
            else:
                ax.hexbin(flat[:,j],flat[:,i],gridsize=43,mincnt=1,cmap="Blues")
                ax.plot(GD[j],GD[i],"x",color="#ba4c28",ms=8,mew=2)
                if j==0: ax.set_ylabel(LABELS[i])
            if i==2: ax.set_xlabel(LABELS[j])
            else: ax.tick_params(labelbottom=False)
            ax.tick_params(axis="both",labelsize=9)
    fig.suptitle("Marginal posterior distributions and HW2 best fit")
    fig.tight_layout(); save(fig,"mcmc_corner")
    fig, axs = plt.subplots(3,1,figsize=(9,6),sharex=True)
    for i,ax in enumerate(axs):
        for j in range(4):
            ax.plot(np.arange(0,n,10),chains[j,::10,i],lw=.45,alpha=.75,label=f"Chain {j+1}")
        ax.axvline(burn,color="k",ls="--",lw=1)
        ax.set_ylabel(LABELS[i])
    axs[0].legend(ncol=4,fontsize=8,loc="upper right")
    axs[-1].set_xlabel("MCMC iteration"); fig.tight_layout(); save(fig,"mcmc_trace")
    grid = np.linspace(9.5,11.85,200)
    ensemble = np.array([schechter(grid,t) for t in flat[::100]])
    band = np.percentile(ensemble,[16,50,84],axis=0)
    fig,ax = plt.subplots(figsize=(7.5,4.5))
    ax.errorbar(x,y,yerr=sig,fmt="o",ms=4,color="k",label="COSMOS data")
    ax.fill_between(grid,band[0],band[2],color="#5085a5",alpha=.25,label="68% posterior model band")
    ax.plot(grid,band[1],color="#28628a",label="Posterior median model")
    ax.plot(grid,schechter(grid,GD),"--",color="#ba4c28",label="HW2 gradient descent")
    ax.set(yscale="log",xlabel=r"$\log_{10}(M_{\rm gal}/M_\odot)$",ylabel=r"$n$ (Mpc$^{-3}$ dex$^{-1}$)")
    ax.legend(fontsize=9); fig.tight_layout(); save(fig,"mcmc_fit")
    np.savetxt(HERE/"mcmc_summary.csv",np.column_stack((GD,q.T,rh)),delimiter=",",
               header="HW2,q16,median,q84,rank_folded_split_Rhat",comments="")
    return q,rh,rates

def make_edges(L):
    grid = np.arange(L*L).reshape(L,L)
    return np.concatenate((np.column_stack((grid[:,:-1].ravel(),grid[:,1:].ravel())),
                           np.column_stack((grid[:-1,:].ravel(),grid[1:,:].ravel()))))

def anneal(tau, seed, capture=False):
    L=50; T0=2.; Tf=.01
    steps=math.ceil(tau*math.log(T0/Tf))
    edges=make_edges(L).tolist()
    rng=np.random.default_rng(seed)
    partner=[-1]*(L*L); N=0; early=None
    times=np.unique(np.r_[0, np.linspace(1,steps,180,dtype=int), min(3000,steps)])
    recorded=[]; it=iter(times[1:]); target=next(it,None)
    recorded.append((0,N))
    # Chunked random arrays, keeping memory bounded.
    for start in range(0,steps,100000):
        stop=min(start+100000,steps)
        ids=rng.integers(len(edges),size=stop-start)
        u=rng.random(stop-start)
        prob=np.exp(-np.exp(np.arange(start,stop)/tau)/T0)
        for off,(eid,rand,p) in enumerate(zip(ids,u,prob)):
            a,b=edges[eid]
            if partner[a]==-1 and partner[b]==-1:
                partner[a]=b;partner[b]=a;N+=1
            elif partner[a]==b and rand<p:
                partner[a]=partner[b]=-1;N-=1
            step=start+off+1
            if capture and step==3000: early=partner.copy()
            if step==target:
                recorded.append((step,N));target=next(it,None)
    assert sum(x!=-1 for x in partner)==2*N
    for a,b in enumerate(partner):
        if b!=-1: assert partner[b]==a and abs(a//L-b//L)+abs(a%L-b%L)==1
    return N,steps,early,partner,np.asarray(recorded)

def dimer_plot(ax,partner,title):
    L=50
    segments=[]; holes=[]
    for a,b in enumerate(partner):
        if b>a: segments.append([(a%L,a//L),(b%L,b//L)])
        elif b==-1: holes.append((a%L,a//L))
    ax.add_collection(LineCollection(segments,colors="#28628a",linewidths=1.25))
    if holes:
        x,y=np.array(holes).T
        ax.scatter(x,y,s=3,color="#ce612f",label="Empty site")
    ax.set(xlim=(-.6,49.6),ylim=(-.6,49.6),aspect="equal",title=title,xlabel="Lattice column",ylabel="Lattice row")
    ax.set_xticks([0,10,20,30,40,49]);ax.set_yticks([0,10,20,30,40,49])

def dimers():
    taus=[1000,10000,100000,500000]; rows=[]
    fig,ax=plt.subplots(figsize=(7.4,4.5))
    for tau in taus:
        nums=[]
        for i in range(5):
            n,steps,early,partner,trace=anneal(tau,712+i,capture=(tau==taus[-1] and i==0))
            nums.append(n)
            if i==0:
                ax.plot(trace[:,0]/tau,trace[:,1]/1250,label=fr"$\tau={tau:,}$")
                if early is not None:
                    early_n=sum(p!=-1 for p in early)//2
                    f,aa=plt.subplots(1,2,figsize=(10,5))
                    dimer_plot(aa[0],early,f"Early: step 3,000 ({early_n} dimers)")
                    dimer_plot(aa[1],partner,f"Final: step {steps:,} ({n} dimers)")
                    f.tight_layout();save(f,"dimer_states")
        rows.append([tau,steps,*nums,np.mean(nums),np.std(nums,ddof=1),np.mean(nums)/1250*100])
    ax.set(xlabel=r"Attempted moves / $\tau$",ylabel="Occupied site fraction",ylim=(0,1.015))
    ax.legend();fig.tight_layout();save(fig,"dimer_cooling")
    np.savetxt(HERE/"dimer_summary.csv",rows,delimiter=",",header="tau,steps,trial1,trial2,trial3,trial4,trial5,mean_dimers,sd_dimers,mean_coverage_percent",comments="")
    print("Dimer results:",np.array(rows)); return rows

class LCG:
    a=1664525; c=1013904223; m=2**32
    def __init__(self,seed): self.state=seed%self.m
    def uniform(self):
        self.state=(self.a*self.state+self.c)%self.m
        return self.state/self.m
    def gaussian(self,n):
        out=[]
        while len(out)<n:
            u=self.uniform()
            while u==0: u=self.uniform()
            v=self.uniform()
            r=math.sqrt(-2*math.log(u))
            out.extend((r*math.cos(2*math.pi*v),r*math.sin(2*math.pi*v)))
        return np.array(out[:n])

def power(x):
    # Identical one-sided DFT and unnormalized power convention to HW3.
    c=np.fft.rfft(x)
    return np.arange(1,len(c)),np.abs(c[1:])**2

def binned(k,p):
    edges=np.unique(np.geomspace(1,k[-1]+1,40).astype(int))
    xx=[]; yy=[]
    for lo,hi in zip(edges[:-1],edges[1:]):
        m=(k>=lo)&(k<hi)
        if m.any(): xx.append(np.exp(np.mean(np.log(k[m])))); yy.append(p[m].mean())
    return np.array(xx),np.array(yy)

def spectrum_plot(x,title,name,expected):
    k,p=power(x); kb,pb=binned(k,p)
    fit=(kb>=5)&(kb<=500)
    slope,intercept=np.polyfit(np.log10(kb[fit]),np.log10(pb[fit]),1)
    amp=10**np.mean(np.log10(pb[fit])-expected*np.log10(kb[fit]))
    fig,ax=plt.subplots(figsize=(7.4,4.5))
    ax.loglog(k,p,".",ms=2,alpha=.23,color="#5085a5",label="Raw Fourier power")
    ax.loglog(kb,pb,"o",ms=4,color="#174a6c",label="Log-bin mean")
    ax.loglog(kb[fit],10**intercept*kb[fit]**slope,color="#ce612f",lw=2,label=f"Fit: slope {slope:.3f}")
    ax.loglog(kb,amp*kb**expected,"--",color="k",label=fr"Expected $k^{{{expected}}}$")
    ax.set(xlabel="Fourier mode k",ylabel=r"Power $|c_k|^2$",title=title)
    ax.legend(fontsize=9); fig.tight_layout();save(fig,name)
    return slope

def random_processes():
    z=LCG(2026).gaussian(10000)
    fig,ax=plt.subplots(figsize=(7.4,4.4))
    ax.hist(z,bins=np.linspace(-4.5,4.5,46),density=True,histtype="step",lw=1.7,label="10,000 LCG / Box-Muller samples")
    x=np.linspace(-4.5,4.5,300)
    ax.plot(x,np.exp(-x*x/2)/np.sqrt(2*np.pi),"--",color="#ce612f",label="Standard normal")
    ax.set(yscale="log",ylim=(1e-5,1),xlabel="Gaussian value",ylabel="Probability density")
    ax.legend();fig.tight_layout();save(fig,"gaussian_hist")
    s1=spectrum_plot(z,"Gaussian white noise","gaussian_power",0)
    walk=np.cumsum(z)
    fig,ax=plt.subplots(figsize=(7.4,4.4))
    ax.plot(np.arange(len(walk)+1),np.r_[0,walk],lw=.7)
    ax.axhline(0,color="0.5",lw=.7,ls=":")
    ax.set(xlabel="Iteration i",ylabel="Random walk position",title="Cumulative Gaussian random walk")
    fig.tight_layout();save(fig,"random_walk")
    s2=spectrum_plot(walk,"Random walk spectrum","walk_power",-2)
    print("Gaussian mean, sample sd; slopes white/walk; final position:",z.mean(),z.std(ddof=1),s1,s2,walk[-1])
    return z.mean(), z.std(ddof=1),s1,s2,walk[-1]

if __name__=="__main__":
    mcmc()
    dimers()
    random_processes()
