import sys,os,pickle
os.environ['OMP_NUM_THREADS']='1';os.environ['VECLIB_MAXIMUM_THREADS']='1'
from common import *
from scipy import fft as F
from multiprocessing import Pool
C=json.load(open('/Users/artemii/Documents/fastscan/viz/data/mars_census.json'))
def templates():
    T=[]
    for n in C['nests']:
        ev=n['events']; cls=n['discovery_class'][:3]
        idx=range(len(ev))
        if cls=='d02' or n['id'] in (4,7): idx=np.unique(np.linspace(0,len(ev)-1,12).astype(int))
        elif cls=='d03': idx=np.unique(np.linspace(0,len(ev)-1,4).astype(int))
        for i in idx: T.append(dict(fam=n['id'],cls=cls,i=int(i),t=float(ev[i][0]),scale=n['source_scale'],ev=[float(e[0]) for e in ev]))
    return T
def cut(f):
    T=templates(); 
    t0,x,ok=load(f); t1=t0+x.shape[1]/R; out=[]
    for s,(lo,hi,h) in BANDS.items():
        w=[(k,t) for k,t in enumerate(T) if t['scale']==s and t0+h<t['t']<t1-h]
        if not w: continue
        y=filt(x,lo,hi)
        for k,t in w:
            i=int(round((t['t']-h-t0)*R)); m=int(2*h*R); out.append((k,y[:,i:i+m].copy(),bool(ok[i:i+m].all())))
    return out
L=1<<17
def run(f):
    T,W=pickle.load(open('scan/tpl.pkl','rb')); t0,x,ok=load(f); N=x.shape[1]; res={}; nb=N//200
    for s,(lo,hi,h) in BANDS.items():
        ks=[k for k,t in enumerate(T) if t['scale']==s and W[k] is not None]
        if not ks: continue
        m=int(2*h*R); y=filt(x,lo,hi)
        e=np.r_[0,np.cumsum((y.astype('f8')**2).sum(0))]; en=np.sqrt(np.maximum(e[m:]-e[:-m],1e-3)).astype('f4')
        b=np.r_[0,np.cumsum(~ok)]; vm=(b[m:]-b[:-m])==0
        Q=np.array([W[k] for k in ks]); Q=np.concatenate([Q,Q[:,:,::-1]]); Q/=np.sqrt((Q**2).sum((1,2)))[:,None,None]
        QF=np.conj(F.rfft(Q,L,axis=2)).astype('c8'); step=(L-m)//200*200
        best=np.full((len(Q),nb+1),-1,'f4'); arg=np.zeros((len(Q),nb+1),'i4')
        for a in range(0,N-m,step):
            seg=y[:,a:a+L]; 
            v=min(step,N-m+1-a); 
            if not vm[a:a+v].any(): continue
            X=F.rfft(seg,L,axis=1).astype('c8')
            for j in range(0,len(Q),32):
                cc=F.irfft((QF[j:j+32]*X).sum(1),L,axis=1)[:,:v]/en[a:a+v]
                cc[:,~vm[a:a+v]]=-1
                p=v//200*200
                if p:
                    z=cc[:,:p].reshape(len(cc),-1,200); g=z.argmax(2); q=np.take_along_axis(z,g[...,None],2)[...,0]
                    best[j:j+32,a//200:a//200+p//200]=q; arg[j:j+32,a//200:a//200+p//200]=g+a+np.arange(p//200)*200
        nK=len(ks)
        for j in range(len(Q)):
            k=ks[j%nK]; B=best[j].copy(); tt=t0+arg[j]/R+h
            own=np.abs(tt-T[k]['t'])<60; B[own]=-1
            top=np.argsort(-B)[:150]
            mem={}
            for te in T[k]['ev']:
                c=int((te-h-t0)*R)//200
                if 2<=c<nb-2 and te!=T[k]['t']:
                    sl=slice(c-2,c+3); mem[te]=(float(best[j][sl].max()), float(tt[sl][best[j][sl].argmax()]))
            res[(k,j>=nK)]=(B[top],tt[top],mem,np.histogram(B[B>-1],np.linspace(-.2,1,241))[0])
    return res
if __name__=='__main__':
    T=templates(); print(len(T),'templates',flush=True); W=[None]*len(T)
    with Pool(10) as p:
        for o in p.imap_unordered(cut,FILES):
            for k,w,okk in o:
                if okk: W[k]=w
        print('cut',sum(w is not None for w in W),flush=True); pickle.dump((T,W),open('scan/tpl.pkl','wb'))
        R_=[]
        for i,r in enumerate(p.imap_unordered(run,FILES)): R_.append(r); print(i,flush=True)
    pickle.dump(R_,open('scan/res.pkl','wb'))
