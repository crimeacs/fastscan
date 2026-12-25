"""Recall gap to fastscan at 16 million, resampling the query proteins 2,000 times."""
import numpy as np, os
D=os.path.expanduser('~/.cache/fastscan-planetary/scaling/'); n=16002194
def heads(f):
    a=np.loadtxt(D+f,dtype=np.int64,delimiter='\t'); h=np.empty(n,np.int64); h[a[:,1]]=a[:,0]; return h
t=np.loadtxt(D+'truth.tsv'); q,o,s=t[:,0].astype(int),t[:,1].astype(int),t[:,2]
H={'fastscan':'bd.16002194.tsv','Linclust2':'mm2.16002194.1/out.tsv','Linclust1':'mm1.16002194.1/out.tsv','DIAMOND':'dm.16002194.1/out.tsv'}
hit={k:(lambda h:(h[q]==h[o]).astype(float))(heads(f)) for k,f in H.items()}
r=np.random.default_rng(1)
for lo,hi in [(.9,.95),(.95,.98),(.98,1.01),(.9,1.01)]:
    m=(s>=lo-1e-6)&(s<hi-1e-6); u,ix=np.unique(q[m],return_inverse=True); c=np.bincount(ix)
    k=r.integers(0,len(u),(2000,len(u)))
    for name in H:
        a=np.bincount(ix,hit[name][m]); f=np.bincount(ix,hit['fastscan'][m])
        gap=(f[k].sum(1)-a[k].sum(1))/c[k].sum(1); l,h=np.quantile(gap,[.025,.975])
        print(f'{lo}-{hi} {name}: recall {a.sum()/c.sum():.3f} fastscan ahead by {100*(f.sum()-a.sum())/c.sum():.1f} points [{100*l:.1f}, {100*h:.1f}] pairs {m.sum()} proteins {len(u)}')
