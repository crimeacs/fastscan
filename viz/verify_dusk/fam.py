import pickle,numpy as np
from scipy import signal
from scipy.cluster.hierarchy import linkage,fcluster
from scipy.spatial.distance import squareform
S0=1543209050.;SOL=88775.244;R=20
d=pickle.load(open('scan/clus.pkl','rb'));t,raw,C,J,V,pk=(d[k] for k in('t','raw','C','J','V','pk')); sol=(t-S0)/SOL
Vm=np.maximum(V,V.T); S=np.minimum(np.maximum(C,C.T),1); S=np.where(S>Vm+.12,S,np.minimum(S,.2)); np.fill_diagonal(S,1)
D=np.clip(1-S,0,1); g=fcluster(linkage(squareform(D,checks=False),'average'),.42,'distance'); k,c=np.unique(g,return_counts=True); print('sizes',sorted(c[c>=5])[::-1])
def pol(w):
    l,v=np.linalg.eigh(w@w.T); p=v[:,-1]*np.sign(v[0,-1]); return np.degrees(np.arctan2(-p[2],-p[1]))%360,np.degrees(np.arccos(abs(p[0]))),1-(l[0]+l[1])/(2*l[2])
r=np.random.default_rng(0); UP=4; sr=80; fams=[]
for q in k[np.argsort(-c)]:
    i=np.flatnonzero(g==q)
    if len(i)<6: break
    h=i[S[np.ix_(i,i)].sum(1).argmax()]; X=[]
    for a in i:   # align each to the hub template (10 s window starting at pk-100)
        x=signal.resample(raw[a]-raw[a].mean(1,keepdims=True),2400*UP,axis=1); X.append(x)
    X=np.array(X); sos=signal.butter(2,[3,7.8],'band',fs=sr,output='sos'); Z=signal.sosfiltfilt(sos,X); m=10*sr; ref=Z[list(i).index(h)][:,(pk[h]-100)*UP:(pk[h]+100)*UP]
    A=[]
    for it in range(2):
        A=[];W=[]
        for z in Z:
            u=sum(signal.fftconvolve(z[b],ref[b][::-1],'valid') for b in range(3)); e=np.cumsum(np.pad((z**2).sum(0),(1,0))); u=u/np.sqrt(np.maximum(e[m:]-e[:-m],1e-9)); u[:1300]=0;u[-1300:]=0; j=int(u.argmax()); A.append(j); W.append(z[:,j:j+m]/np.sqrt((z[:,j:j+m]**2).sum()))
        ref=np.mean(W,0)
    pre=15*sr; keep=[n for n,j in enumerate(A) if j>pre+80 and j+m+400<9600]
    Y=np.array([signal.sosfilt(signal.butter(2,[2,6],'band',fs=sr,output='sos'),X[n])[:,A[n]-pre:A[n]+m] for n in keep]); nz=(Y[:,:,80:7*sr]**2).mean((1,2)); w=1/nz
    st=lambda ix:(Y[ix]*w[ix,None,None]).sum(0)/w[ix].sum(); s=st(np.arange(len(Y))); sn=np.sqrt((s[:,80:7*sr]**2).mean()); en=np.sqrt(np.convolve((s**2).mean(0),np.ones(8)/8,'same'))/sn
    p0=en.argmax(); b=np.flatnonzero(en[80:p0]<4); on=80+b[-1] if len(b) else 80
    ii=sol[i]; hh=(ii%1)*24; row=dict(n=len(i),y=[int((ii<668).sum()),int((ii>=668).sum())],lm=np.median(hh).round(1),lm10=np.percentile(hh,[10,90]).round(1),f=np.median(S[np.ix_(i,i)][~np.eye(len(i),dtype=bool)]).round(2),rv=np.median(Vm[np.ix_(i,i)]).round(2),snr=en.max().round(0),on=round((on-pre)/sr,2),idx=t[i],Y=Y,w=w,onset=on)
    w0=slice(on,on+int(.6*sr)); bz=pol(s[:,w0]); bs=[pol(st(r.choice(len(Y),len(Y)))[:,w0])[0] for _ in range(200)]; z=np.exp(2j*np.radians(bs)).mean(); ax=np.degrees(np.angle(z))/2%180; sd=np.degrees(np.sqrt(-2*np.log(max(1e-6,min(abs(z),.999999)))))/2; same=np.mean(np.cos(np.radians(np.array(bs)-bz[0]))>0)
    row.update(baz=round(bz[0]),inc=round(bz[1]),rect=round(bz[2],2),ax=round(ax),sd=round(sd,1),same=round(same,2)); fams.append(row); print({a:b for a,b in row.items() if a not in('idx','Y','w','onset')})
pickle.dump(fams,open('scan/fams.pkl','wb'))
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
F=fams[:12]; f,ax=plt.subplots(len(F),1,figsize=(15,2*len(F)))
for a,q in zip(ax,F):
    s=(q['Y']*q['w'][:,None,None]).sum(0)/q['w'].sum(); sn=np.sqrt((s[:,80:560]**2).mean()); T=(np.arange(s.shape[1])-q['onset'])/80
    for c,co in enumerate('krb'): a.plot(T,np.clip(s[c]/sn,-25,25)+(2-c)*40,co,lw=.8)
    a.set_xlim(-3,6); a.set_title(f"n={q['n']} yrs {q['y']} axis {q['ax']}±{q['sd']} lmst {q['lm']}",fontsize=9); a.grid(alpha=.3)
plt.tight_layout();plt.savefig('fams.png',dpi=55)
