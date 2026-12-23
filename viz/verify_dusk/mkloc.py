import pickle,json,numpy as np
from ext import ls,S0,SOL
DL,R=pickle.load(open('scan/loc3.pkl','rb')); L=pickle.load(open('scan/loc_.5.pkl','rb'))[0]
k=np.sort(L[1]['k']); r=np.random.default_rng(0); i=r.choice(len(R),700,replace=False)
o=dict(b=[[round(float(a),2),round(float(ls(S0+a*SOL)),1)] for a in k],d=(R[i]/1000).round(2).T.tolist(),q=[(np.percentile(R[:,j],[16,50,84])/1000).round(1).tolist() for j in (0,1)],s=[(l['s'][:,l['p']-80:l['p']+160]).round(1).tolist() for l in L],dl=[round(float(np.median(d)),2) for d in DL])
p='/Users/artemii/Documents/fastscan/viz/data/dusk_source.js'; t=open(p).read().strip(); C=json.loads(t[len('window.CRACK='):].rstrip(';')); C['loc']=o; open(p,'w').write('window.CRACK='+json.dumps(C,separators=(',',':'))+';\n'); print('Q',o['q'],o['dl'],len(k))
