import pickle,numpy as np
from scipy import signal
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
S0=1543209050.;SOL=88775.244
def ls(t):
    d=(t/86400+2440587.5+69.184/86400)-2451545.0;M=np.radians(19.3871+.52402073*d)
    return (270.3871+.524038496*d+(10.691+3e-7*d)*np.sin(M)+.623*np.sin(2*M)+.05*np.sin(3*M)+.005*np.sin(4*M))%360
d=pickle.load(open('scan/raw.pkl','rb'));X=d['X'].astype('f8');T=d['T'];sol=(T-S0)/SOL;L=ls(T);sr=80
G={'19 early':(sol<600)&(L>38)&(L<73),'21 early':(sol>600)&(L>48)&(L<83),'19 late':(sol<600)&(L>100),'21 late':(sol>600)&(L>100)}
def bp(x,a,b,causal=True):
    s=signal.butter(2,[a,b],'band',fs=sr,output='sos'); return signal.sosfilt(s,x,axis=-1) if causal else signal.sosfiltfilt(s,x,axis=-1)
def pol(s,t0,t1):
    w=s[:,int((t0+12)*sr):int((t1+12)*sr)]; C=w@w.T; l,v=np.linalg.eigh(C); p=v[:,-1]
    # P from below: up motion goes with motion away from the source -> source is opposite the horizontal
    p=p*np.sign(p[0]) if p[0] else p; baz=np.degrees(np.arctan2(-p[2],-p[1]))%360; inc=np.degrees(np.arccos(abs(p[0]))); rect=1-(l[0]+l[1])/(2*l[2]); return baz,inc,rect
rng=np.random.default_rng(1)
Y={}
for (a,b) in ((2,4),(3,6),(4,9),(2,9)):
    y=bp(X,a,b); nz=(y[:,:,240:800]**2).mean((1,2)); w=1/nz; Y[(a,b)]=(y,w)
st=lambda y,w,i:(y[i]*w[i,None,None]).sum(0)/w[i].sum()
for win in ((2.35,2.75),(2.35,2.95),(2.6,3.0),(3.4,3.8)):
    print('window',win)
    for bd,(y,w) in Y.items():
        o=[]
        for n,k in G.items():
            i=np.flatnonzero(k); s=st(y,w,i); sn=np.sqrt((s[:,240:800]**2).mean()); z=s[:,int((win[0]+12)*sr):int((win[1]+12)*sr)]; b0,inc,r=pol(s,*win)
            bs=np.radians([pol(st(y,w,rng.choice(i,len(i))),*win)[0] for _ in range(200)]); R=np.hypot(np.cos(bs).mean(),np.sin(bs).mean()); o.append('%s baz %3.0f±%2.0f inc %2.0f rect %.2f snr %.0f'%(n,b0,np.degrees(np.sqrt(-2*np.log(min(R,.99999)))),inc,r,np.sqrt((z**2).mean())/sn))
        print('  ',bd,' | '.join(o))
f,ax=plt.subplots(4,1,figsize=(15,15)); t=np.arange(X.shape[2])/sr-12
for r,(n,k) in enumerate(G.items()):
    y,w=Y[(2,9)]; s=st(y,w,np.flatnonzero(k)); sn=np.sqrt((s[:,240:800]**2).mean())
    for m,c in enumerate('krb'): ax[r].plot(t,np.clip(s[m]/sn,-25,25)+(2-m)*40,c,lw=1,label='ZNE'[m])
    ax[r].set_xlim(1,5.5);ax[r].set_title(n+' causal 2-9 Hz, noise units, clipped 25');ax[r].grid(alpha=.3);ax[r].set_xticks(np.arange(1,5.6,.25))
plt.tight_layout();plt.savefig('pol3.png',dpi=60)
