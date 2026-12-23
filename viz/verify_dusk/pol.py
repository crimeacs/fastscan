import os,pickle
from ext import *
e=pickle.load(open('scan/ext.pkl','rb')); T=e['T']
def raw(t):
    for a,b,f in rng:
        if a<=t<b:
            x,ok=loadwin(f,t-60,t+60); return x if ok[400:2000].all() else None
if __name__=='__main__':
    with Pool(4) as p: X=p.map(raw,T)
    # re-align each to stack in 3.2-7.8 using the known loud part, 4x upsampled, apply shift to raw
    from scipy.signal import resample
    q=e['q']; UP=4; O=[];keep=[]
    for i,x in enumerate(X):
        if x is None: continue
        y=resample(filt(x,3.2,7.8),x.shape[1]*UP,axis=1); a=int(35*R*UP); z=y[:,a:a+int(50*R*UP)]
        c=sum(np.correlate(z[k],q[k],'valid') for k in range(3)); en=np.r_[0,np.cumsum((z**2).sum(0))]; m=q.shape[1]; j=int((c/np.sqrt(en[m:]-en[:-m])).argmax())+a
        r=resample(x-x.mean(1,keepdims=True),x.shape[1]*UP,axis=1); O.append(r[:,j:j+int(36*R*UP)]); keep.append(i)
    pickle.dump(dict(X=np.array(O,'f4'),T=T[keep],cc=e['cc'][keep]),open('scan/raw.pkl','wb')); print(len(O))
