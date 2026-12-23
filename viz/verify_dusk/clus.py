# Group all other catalogued super-high-frequency events by 3-component waveform; reversed waveforms are the control
import pickle
from ext import *
from datetime import datetime,timezone
from scipy.signal import resample
L=[l.rstrip('\n').split('|') for l in open('/Users/artemii/.cache/fastscan/mars_insight/mqs_v14.txt')][1:]
O=np.sort([datetime.fromisoformat(r[1][:19]).replace(tzinfo=timezone.utc).timestamp() for r in L if 'SUPER' in r[-1]]); O=np.array([t for t in O if np.abs(T-t).min()>60])
def cut(ts):
    f=ts[0]; o=[]
    for t in ts[1]:
        x,ok=loadwin(f,t-60,t+60)
        if ok[300:2100].all(): o.append((t,x))
    return o
if __name__=='__main__':
    jobs=[(f,[t for t in O if a<=t<b]) for a,b,f in rng]; jobs=[j for j in jobs if j[1]]
    with Pool(4) as p: E=[e for q in p.imap_unordered(cut,jobs) for e in q]
    E.sort(key=lambda e:e[0]); t=np.array([e[0] for e in E]); raw=np.array([e[1] for e in E],'f4'); print('events',len(t))
    Y=np.array([filt(x,3.2,7.8) for x in raw]); m=int(10*R); n=2048*2
    # template = 10 s around the energy peak; search +-20 s in partner
    en=np.array([np.convolve((y**2).sum(0),np.ones(m),'same') for y in Y]); en[:,:500]=0; en[:,-500:]=0; pk=en.argmax(1); Q=np.array([y[:,i-m//2:i+m//2] for y,i in zip(Y,pk)]); Q/=np.sqrt((Q**2).sum((1,2)))[:,None,None]
    FY=np.fft.rfft(Y,n,axis=2); cs=np.cumsum(np.pad((Y**2).sum(1),((0,0),(1,0))),1); nr=np.sqrt(np.maximum(cs[:,m:]-cs[:,:-m],1e-9))
    def cc(q): return (np.fft.irfft((FY*np.conj(np.fft.rfft(q,n,axis=1))[None]).sum(1),n,axis=1)[:,:nr.shape[1]]/nr)
    C=np.zeros((len(t),)*2,'f4');J=np.zeros_like(C,int);V=C.copy()
    for i in range(len(t)):
        c=cc(Q[i])[:,200:-200]; C[i]=c.max(1); J[i]=c.argmax(1)+200; V[i]=cc(Q[i][:,::-1])[:,200:-200].max(1)
    od=~np.eye(len(t),dtype=bool); S=np.maximum(C,C.T); print('reversed max',V[od].max().round(3),'99.99%',np.percentile(V[od],99.99).round(3)); pickle.dump(dict(t=t,raw=raw,C=C,J=J,V=V,pk=pk),open('scan/clus.pkl','wb'))
    from scipy.cluster.hierarchy import linkage,fcluster
    from scipy.spatial.distance import squareform
    D=1-S; np.fill_diagonal(D,0)
    for th in (.6,.7): 
        g=fcluster(linkage(squareform(D,checks=False),'average'),1-th,'distance'); k,c=np.unique(g,return_counts=True); print(th,'groups>=5:',sorted(c[c>=5])[::-1])
        if th==.6:
            for q in k[np.argsort(-c)][:14]:
                i=np.flatnonzero(g==q); s=(t[i]-S0)/SOL; print(' n',len(i),'sols',int(s.min()),int(np.median(s)),int(s.max()),'yr2',int((s>700).sum()),'lmst',np.percentile(s%1*24,[10,50,90]).round(1),'fwd med %.2f rev med %.2f'%(np.median(S[np.ix_(i,i)][~np.eye(len(i),dtype=bool)]) if len(i)>1 else 0,np.median(V[np.ix_(i,i)])))
