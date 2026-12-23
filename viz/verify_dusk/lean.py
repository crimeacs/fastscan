import os,pickle,sys
os.environ['OMP_NUM_THREADS']='1';os.environ['VECLIB_MAXIMUM_THREADS']='1'
from common import *
from obspy import UTCDateTime as U
from scipy import fft as F
from multiprocessing import Pool
from pair_fn import mx
S0=1543209050.;SOL=88775.244;L=1<<17
def pick():
    T,W=pickle.load(open('scan/tpl.pkl','rb')); P=[]
    for fam,n in {4:3,12:3,3:1,18:1,16:1,28:1,7:3,1:1,79:1,37:2,55:1}.items():
        k=[i for i,t in enumerate(T) if t['fam']==fam and W[i] is not None]
        s=[np.mean([mx(W[a],W[b]) for b in k if b!=a]) for a in k]
        for j in np.argsort(s)[::-1][:n]: t=dict(T[k[j]]); t.pop('ev'); P.append((t,W[k[j]]))
    return P
def loadwin(f,a,b):
    s=obspy.read(f,starttime=U(a),endtime=U(b)); n=int(round((b-a)*R)); x=np.zeros((3,n),'f4'); ok=np.zeros((3,n),bool)
    for t in s:
        k='UVW'.index(t.stats.channel[-1]); i=int(round((t.stats.starttime.timestamp-a)*R)); d=t.data
        if i<0: d=d[-i:]; i=0
        d=d[:n-i]; x[k,i:i+len(d)]=d; ok[k,i:i+len(d)]=True
    g=ok.all(0); bad=np.zeros(n,bool); e=np.flatnonzero(np.diff(np.r_[0,(~g).astype('i1'),0])).reshape(-1,2)
    for p,q in e:
        l=x[:,p-1] if p>0 else (x[:,q] if q<n else 0*x[:,0]); r=x[:,q] if q<n else l
        x[:,p:q]=l[:,None]+(r-l)[:,None]*np.linspace(0,1,q-p,dtype='f4'); bad[max(0,p-100):q+100]=True
    return INV@x,~bad
def go(f):
    o='scan/lean/'+os.path.basename(f)[:9]+'.pkl'
    if os.path.exists(o): return
    P=pickle.load(open('scan/pick.pkl','rb')); h=obspy.read(f,headonly=True)
    A=min(t.stats.starttime.timestamp for t in h); B=max(t.stats.endtime.timestamp for t in h)
    det=[];noise=[];a=A
    while a<B:
        b=min(a+2*86400+60,B)
        if b-a<200: break
        x,ok=loadwin(f,a,b); N=x.shape[1]
        if ok.sum()>5000:
          for s in ('upper_crust','impulsive_short'):
            lo,hi,hw=BANDS[s]; m=int(2*hw*R); y=filt(x,lo,hi)
            ids=[i for i,p in enumerate(P) if p[0]['scale']==s]; Q=np.array([P[i][1] for i in ids]); Q=np.concatenate([Q,Q[:,:,::-1]]); Q/=np.sqrt((Q**2).sum((1,2)))[:,None,None]
            QF=np.conj(F.rfft(Q,L,axis=2)).astype('c8')
            e=np.r_[0,np.cumsum((y.astype('f8')**2).sum(0))]; E=np.maximum(e[m:]-e[:-m],1e-3); en=np.sqrt(E).astype('f4')
            c=np.r_[0,np.cumsum(~ok)]; vm=(c[m:]-c[:-m])==0; step=(L-m)//200*200
            for q in range(0,N-m,step):
                v=min(step,len(en)-q)//200*200
                if v<=0 or not vm[q:q+v].any(): continue
                X=F.rfft(y[:,q:q+L],L,axis=1).astype('c8')
                cc=F.irfft((QF*X).sum(1),L,axis=1)[:,:v]/en[q:q+v]; cc[:,~vm[q:q+v]]=-1
                z=cc.reshape(len(cc),-1,200); g=z.argmax(2); w=np.take_along_axis(z,g[...,None],2)[...,0]
                for r,cbin in zip(*np.nonzero(w>.3)):
                    i=q+cbin*200+g[r,cbin]; det.append((ids[r%len(ids)],r>=len(ids),a+i/R+hw,float(w[r,cbin]),float(E[i])))
            if s=='upper_crust':
                i=np.arange(0,len(E),400); i=i[vm[i]]; so=(a+i/R+hw-S0)/SOL; lm=so%1*24; k=(lm>15)&(lm<21)
                noise.append(np.c_[so[k],E[i][k]])
        a=b-60
    pickle.dump((det,np.concatenate(noise) if noise else None),open(o,'wb'))
if __name__=='__main__':
    pickle.dump(pick(),open('scan/pick.pkl','wb'))
    with Pool(3) as p:
        for i,_ in enumerate(p.imap_unordered(go,FILES)): print(i,flush=True)
