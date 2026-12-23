"""Search the whole archive, at every hour, for the stacked waveform of both sources (and the same waveforms reversed).
Also stores window energy every 30 s so audibility by hour can be computed. Run from the folder that holds scan/src.pkl."""
import sys,os,pickle
os.environ['OMP_NUM_THREADS']='1';os.environ['VECLIB_MAXIMUM_THREADS']='1'
sys.path.insert(0,'/Users/artemii/Documents/fastscan/viz/verify_dusk')
from common import *
from scipy import fft as F
from multiprocessing import Pool
S0=1543209050.;SOL=88775.244;L=1<<17;LO,HI=3.2,7.8;m=200
def tpl():
    src=pickle.load(open('scan/src.pkl','rb'));o=[]
    main=next(a for a in src if a['main']);B=max((a for a in src if not a['main'] and 107<0+a['n']),key=lambda a:a['n'])
    for a in(main,B):
        s=signal.sosfiltfilt(signal.butter(2,[LO,HI],'band',fs=80,output='sos'),a['s'],axis=1)
        w=s[:,a['on']-40:a['on']-40+800][:,::4];o.append(w/np.sqrt((w**2).sum()));print('source n',a['n'],a['y'],'lm',a['lm'],a['mem'])
    return np.array(o),[main['t'],B['t']]
def run(f):
    W=np.load('scan/two_tpl.npy').astype('f4');Q=np.concatenate([W,W[:,:,::-1]]);QF=np.conj(F.rfft(Q,L,axis=2)).astype('c8')
    t0,x,ok=load(f);y=filt(x,LO,HI);N=x.shape[1]
    e=np.r_[0,np.cumsum((y.astype('f8')**2).sum(0))];en=np.sqrt(np.maximum(e[m:]-e[:-m],1e-3)).astype('f4')
    b=np.r_[0,np.cumsum(~ok)];vm=(b[m:]-b[:-m])==0;hit=[]
    for a in range(0,N-m,L-m):
        v=min(L-m,N-m+1-a)
        if not vm[a:a+v].any():continue
        X=F.rfft(y[:,a:a+L],L,axis=1).astype('c8');cc=F.irfft((QF*X).sum(1),L,axis=1)[:,:v]/en[a:a+v];cc[:,~vm[a:a+v]]=-1
        for q in range(4):
            z=cc[q]
            i=np.flatnonzero(z>.42)
            while len(i):
                j=i[z[i].argmax()];hit.append((q,t0+(a+j)/R,float(z[j]),float(en[a+j])));i=i[np.abs(i-j)>200]
    k=np.arange(0,len(en),600);return hit,np.c_[t0+k/R,np.where(vm[k],en[k],np.nan)]
if __name__=='__main__':
    W,_=tpl();np.save('scan/two_tpl.npy',W);H=[];E=[]
    with Pool(4) as p:
        for h,e in p.imap_unordered(run,FILES):H+=h;E.append(e)
    np.savez('scan/allhours.npz',H=np.array(H),E=np.concatenate(E))
