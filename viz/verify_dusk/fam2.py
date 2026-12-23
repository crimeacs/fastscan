import pickle,numpy as np
from scipy import signal
S0=1543209050.;SOL=88775.244;sr=80
d=pickle.load(open('scan/clus.pkl','rb')); F=pickle.load(open('scan/fams.pkl','rb')); ti={t:i for i,t in enumerate(d['t'])}
m=pickle.load(open('scan/raw.pkl','rb'))
bp=lambda x,a=2,b=6:signal.sosfilt(signal.butter(2,[a,b],'band',fs=sr,output='sos'),x)
# list of (name, upsampled raw events 120 s, times)
G=[[signal.resample(d['raw'][ti[t]]-d['raw'][ti[t]].mean(1,keepdims=True),9600,axis=1) for t in f['idx']] for f in F]; T=[list(f['idx']) for f in F]
MX=np.pad(m['X'],((0,0),(0,0),(4000,9600-4000-m['X'].shape[2]))); 
def ncc(z,ref):
    n=ref.shape[1]; u=sum(signal.fftconvolve(z[b],ref[b][::-1],'valid') for b in range(3)); e=np.cumsum(np.pad((z**2).sum(0),(1,0))); u=u/np.sqrt(np.maximum(e[n:]-e[:-n],1e-9))/np.sqrt((ref**2).sum()); return u
def align(X,ref,pre=20*sr,post=16*sr):
    o=[];w=[];k=[];n=ref.shape[1]
    for i,x in enumerate(X):
        u=ncc(bp(x,3,7.8),ref); u[:1300]=0; j=int(u.argmax())
        if j<pre or j+post>9600: continue
        y=x[:,j-pre:j+post]; f=bp(y); nz=(f[:,80:9*sr]**2).mean(); o.append(y); w.append(1/nz); k.append((i,u[j]))
    return np.array(o),np.array(w),k
def stack(X,seed):
    ref=seed
    for _ in range(3):
        o,w,k=align(X,ref); s=(o*w[:,None,None]).sum(0)/w.sum(); ref=bp(s,3,7.8)[:,20*sr:30*sr]
    return o,w,k,s,ref
R=[]
for X in G:
    Z=[bp(x,3,7.8) for x in X]; seeds=[]
    x=Z[0]; e=np.convolve((x**2).sum(0),np.ones(800),'same'); e[:2400]=0;e[-2400:]=0; j=e.argmax(); R.append(list(stack(X,x[:,j-400:j+400])))
R.append(list(stack(list(MX),bp(MX[0],3,7.8)[:,4000+14*sr:4000+24*sr]))); T.append(list(m['T']))
n=len(R); C=np.eye(n);V=np.eye(n)
for i in range(n):
    for j in range(n):
        if i!=j:
            s=bp(R[j][3],3,7.8); C[i,j]=ncc(s,R[i][4]).max(); V[i,j]=ncc(s,R[i][4][:,::-1]).max()
C=np.maximum(C,C.T);V=np.maximum(V,V.T); print('stack similarity: forward>.6 links',int(((C>.6)&(C>V+.15)).sum()-0)//2,'reversed max',V[~np.eye(n,dtype=bool)].max().round(2))
from scipy.sparse.csgraph import connected_components
k,l=connected_components((C>.6)&(C>V+.15)|np.eye(n,dtype=bool)); out=[]
def pol(w):
    a,v=np.linalg.eigh(w@w.T); p=v[:,-1]*np.sign(v[0,-1]); return np.degrees(np.arctan2(-p[2],-p[1]))%360,np.degrees(np.arccos(abs(p[0]))),1-(a[0]+a[1])/(2*a[2])
r=np.random.default_rng(0)
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
for c in range(k):
    mem=np.flatnonzero(l==c); b=max(mem,key=lambda q:len(R[q][0])); X=[x for q in mem for x in (G[q] if q<n-1 else list(MX))]; tt=np.array([t for q in mem for t in T[q]]); o,w,kk,s,ref=stack(X,R[b][4]); f=np.array([bp(y) for y in o]); st=lambda i:(f[i]*w[i,None,None]).sum(0)/w[i].sum(); s=st(np.arange(len(f))); nz=np.sqrt((s[:,80:9*sr]**2).mean()); e=np.sqrt(np.convolve((s**2).mean(0),np.ones(12)/12,'same'))/nz
    hot=e>3.5; q=np.flatnonzero(np.convolve(hot[9*sr:],np.ones(24),'valid')>=22); 
    if not len(q): continue
    on=9*sr+q[0]; so=(tt-S0)/SOL; h=so%1*24; W=slice(on,on+int(.4*sr)); p=pol(s[:,W]); bs=np.array([pol(st(r.choice(len(f),len(f)))[:,W])[0] for _ in range(200)]); z=np.exp(2j*np.radians(bs)).mean()
    out.append(dict(mem=mem.tolist(),n=len(tt),y=[int((so<668).sum()),int((so>=668).sum())],lm=round(float(np.median(h)),1),pk=round(float(e.max())),ax=round(float(np.degrees(np.angle(z))/2%180)),sd=round(float(np.degrees(np.sqrt(-2*np.log(min(abs(z),.99999))))/2),1),side=round(float(np.mean(np.cos(np.radians(bs-p[0]))>0)),2),baz=round(float(p[0])),inc=round(float(p[1])),rect=round(float(p[2]),2),s=s/nz,on=on,main=bool((n-1) in mem),t=tt))
out.sort(key=lambda a:-a['n']); pickle.dump(out,open('scan/src.pkl','wb')); print('distinct sources',k,'measured',len(out))
for a in out: print({x:v for x,v in a.items() if x not in('s','t','on')})
g,ax=plt.subplots(min(12,len(out)),1,figsize=(15,22))
for a,q in zip(ax,out):
    t=(np.arange(q['s'].shape[1])-q['on'])/sr
    for c,co in enumerate('krb'): a.plot(t,np.clip(q['s'][c],-14,14)+(2-c)*24,co,lw=.9)
    a.set_xlim(-1.5,4);a.set_xticks(np.arange(-1.5,4.1,.5));a.grid(alpha=.3);a.set_title(f"{'MAIN ' if q['main'] else ''}n={q['n']} {q['y']} axis {q['ax']}±{q['sd']} rect {q['rect']} pk {q['pk']}",fontsize=9)
plt.tight_layout();plt.savefig('src.png',dpi=55)
