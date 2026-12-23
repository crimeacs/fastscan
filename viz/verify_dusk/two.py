# Robustness of the two best sources: direction by band, window and half-samples; polarity of the P sense; second-wave time
import pickle,numpy as np
from scipy import signal
S0=1543209050.;SOL=88775.244;sr=80
O=pickle.load(open('scan/src.pkl','rb')); F=pickle.load(open('scan/fams.pkl','rb')); d=pickle.load(open('scan/clus.pkl','rb')); ti={t:i for i,t in enumerate(d['t'])}; m=pickle.load(open('scan/raw.pkl','rb'))
bp=lambda x,a=2,b=6:signal.sosfilt(signal.butter(2,[a,b],'band',fs=sr,output='sos'),x)
def ncc(z,ref):
    n=ref.shape[1]; u=sum(signal.fftconvolve(z[b],ref[b][::-1],'valid') for b in range(3)); e=np.cumsum(np.pad((z**2).sum(0),(1,0))); return u/np.sqrt(np.maximum(e[n:]-e[:-n],1e-9))/np.sqrt((ref**2).sum())
def pol(w):
    a,v=np.linalg.eigh(w@w.T); p=v[:,-1]*np.sign(v[0,-1]); return np.degrees(np.arctan2(-p[2],-p[1]))%360,np.degrees(np.arccos(abs(p[0]))),1-(a[0]+a[1])/(2*a[2])
r=np.random.default_rng(1)
for q in O[:7]:
    if q['main']: X=np.pad(m['X'],((0,0),(0,0),(4000,5600-m['X'].shape[2]))); t=m['T']
    else: t=q['t']; X=np.array([signal.resample(d['raw'][ti[a]]-d['raw'][ti[a]].mean(1,keepdims=True),9600,axis=1) for a in t])
    ref=signal.sosfiltfilt(signal.butter(2,[3,7.8],'band',fs=sr,output='sos'),q['s'])[:,20*sr:30*sr]; o=[];k=[]
    for x,a in zip(X,t):
        u=ncc(signal.sosfiltfilt(signal.butter(2,[3,7.8],'band',fs=sr,output='sos'),x),ref); u[:1600]=0; j=int(u.argmax())
        if j>=1600 and j+1280<=9600: o.append(x[:,j-1600:j+1280]); k.append((a-S0)/SOL)
    o=np.array(o);k=np.array(k); print('\nSOURCE n',len(o),'main' if q['main'] else '', 'yrs',q['y'])
    for b in ((2,4),(2.5,5),(3,6),(4,9)):
        f=bp(o,*b); w=1/(f[:,:,80:9*sr]**2).mean((1,2)); st=lambda i:(f[i]*w[i,None,None]).sum(0)/w[i].sum(); s=st(np.arange(len(f))); sn=np.sqrt((s[:,80:9*sr]**2).mean()); L=[]
        for dt in (.3,.4,.6): W=slice(q['on'],q['on']+int(dt*sr)); p=pol(s[:,W]); L.append('%3.0f/inc%2.0f/r%.2f'%p)
        W=slice(q['on'],q['on']+int(.4*sr)); hy=[pol(st(np.flatnonzero(g))[:,W])[0] if g.sum()>2 else -1 for g in (k<668,k>=668)]; bs=np.array([pol(st(r.choice(len(f),len(f)))[:,W])[0] for _ in range(150)]); sd=abs(np.exp(1j*np.radians(bs)).mean())
        print(b,'windows .3/.4/.6:',*L,'| years %.0f %.0f'%tuple(hy),'| sense stability %.2f'%sd,'snr %.0f'%(np.sqrt((s[:,W]**2).mean())/sn))
