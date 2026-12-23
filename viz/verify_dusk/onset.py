# Control: is the first-arrival axis specific to our source, or shared by unrelated thermal events?
import pickle
from ctl import *
def onset(t):
    for a,b,f in rng:
        if a<=t<b:
            x,ok=loadwin(f,t-60,t+60)
            if not ok[300:2100].all(): return None
            y=filt(x,2,6); fs=y.shape[1]/120; e=np.convolve((y**2).sum(0),np.ones(int(.3*fs))/int(.3*fs),'same')
            i=int(np.argmax(e[int(20*fs):int(100*fs)]))+int(20*fs); lo=max(int(12*fs),i-int(25*fs)); n=np.median(e[lo:max(lo+1,i-int(12*fs))])
            if e[i]/n<100: return None
            # walk back from the peak to the last time energy was still under 6x noise
            k=np.flatnonzero(e[lo:i]<6*n)
            if not len(k): return None
            j=lo+k[-1]; w=y[:,j:j+int(.6*fs)]; C=np.cov(w); l,v=np.linalg.eigh(C); a2,lin=ax(C)
            p=v[:,-1]; return a2,lin,np.degrees(np.arccos(abs(p[0]))),(i-j)/fs
if __name__=='__main__':
    with Pool(4) as p: A=[r for r in p.map(onset,O,chunksize=8) if r]; B=[r for r in p.map(onset,T0,chunksize=8) if r]
    r=np.random.default_rng(0)
    for nm,Q in (('other thermal events',A),('our source, single events',B)):
        a=np.array([q[0] for q in Q]); m,c=circ(a); bs=[circ(r.choice(a,len(a)))[0] for _ in range(300)]
        print(nm,'n',len(a),'onset axis %.0f concentration %.2f'%(m,c),'hist/30deg',np.histogram(a,range(0,181,30))[0],'within 20deg of 130: %.2f (chance .22)'%np.mean(np.abs((a-130+90)%180-90)<20))
