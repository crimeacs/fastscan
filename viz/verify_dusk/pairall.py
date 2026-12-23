import pickle,numpy as np
from pair_fn import mx
T,W=pickle.load(open('scan/tpl.pkl','rb')); out={}
for fam in sorted({t['fam'] for t in T}):
    k=[i for i,t in enumerate(T) if t['fam']==fam and W[i] is not None]
    if len(k)<2: out[fam]=None; continue
    x=[];y=[]
    for a in range(len(k)):
        for b in range(a+1,len(k)):
            x.append(mx(W[k[a]],W[k[b]])); y.append(mx(W[k[a]],W[k[b]][:,::-1]))
    x=np.array(x);y=np.array(y); out[fam]=(T[k[0]]['cls'],len(k),np.median(x),x.max(),np.median(y),y.max(),(x[:,None]>y).mean())
    print(fam,T[k[0]]['cls'],T[k[0]]['scale'][:9],len(k),*('%.2f'%v for v in out[fam][2:]))
pickle.dump(out,open('scan/pairall.pkl','wb'))
