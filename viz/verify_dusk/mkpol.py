# Stacked first arrival for the page: ZNE at 80 Hz, 2-6 Hz, one stack per Mars year, plus bootstrap directions
import json,numpy as np
exec(open('pol3.py').read().split("rng=np.random")[0])
rng=np.random.default_rng(5); y=bp(X,2,6); w=1/(y[:,:,240:800]**2).mean((1,2)); st=lambda i:(y[i]*w[i,None,None]).sum(0)/w[i].sum()
A=G['19 early']|G['19 late'];B=G['21 early']|G['21 late'];o={'sr':sr,'t0':1.0,'n':[int(A.sum()),int(B.sum())],'s':[],'axis':[],'boot':[]}
for k in (A,B):
    i=np.flatnonzero(k); s=st(i); sn=np.sqrt((s[:,240:800]**2).mean()); o['s'].append((s[:,13*sr:int(17.5*sr)]/sn).round(2).tolist()); o['axis'].append(pol(s,2.4,3.0))
    o['boot'].append([round(float(pol(st(rng.choice(i,len(i))),2.4,3.0)[0]),1) for _ in range(300)])
print([np.round(a,2) for a in o['axis']],[np.percentile(b,[2.5,50,97.5]).round() for b in o['boot']],[np.mean([(200<v<360) or v<20 for v in b]) for b in o['boot']])
dt=np.array([.5,1.07]); 
for vp,vs in ((200,111),(700,389),(1500,833)): print(vp,vs,(dt/(1/vs-1/vp)).round())
open('scan/pol.json','w').write(json.dumps(o,separators=(',',':')))
