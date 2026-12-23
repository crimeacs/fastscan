import pickle,json,base64,glob,numpy as np
from ext import ls,S0,SOL,P,D
e=pickle.load(open('scan/ext.pkl','rb')); hear,j,m,nm,ty=pickle.load(open('scan/hear.pkl','rb')); T=e['T']; sol=(T-S0)/SOL
G=e['G']
def unseen(G,a,b):
    q=G[:,:,int(a*80):int(b*80)]; q=q/np.sqrt((q**2).sum((1,2)))[:,None,None]; q=q.reshape(len(q),-1); return q@q.T
y1=sol<600
for a,b in((2,7.5),(8,11),(11,14)):
    U_=unseen(G,a,b); rv=unseen(G,a,b); X_=U_[np.ix_(y1,~y1)]
    qa=G[:,:,int(a*80):int(b*80)]; qa=qa/np.sqrt((qa**2).sum((1,2)))[:,None,None]; Rv=np.einsum('nct,mct->nm',qa,qa[:,:,::-1])[np.ix_(y1,~y1)]
    print('window +%g-%g s (template ends 7.5): cross-year cc median %.2f, 90pct %.2f, frac>0 %.3f | reversed median %.2f 90pct %.2f'%(a,b,np.median(X_),np.quantile(X_,.9),(X_>0).mean(),np.median(Rv),np.quantile(Rv,.9)))
W=np.einsum('nct,c->nt',G,e['v']); W=W[:,:W.shape[1]//2*2].reshape(len(W),-1,2).mean(2); env=np.abs(W).mean(0)
print('energy by second',[(i,round(float(env[i*40:(i+1)*40].mean()*1e3),2)) for i in range(18)])
Z=(W/np.abs(W).max(1,keepdims=True)*127).round().astype('i1')
M=e['M'].copy(); y1=sol<600; X=np.where(y1[:,None]&~y1[None],M,-1); a,b=np.unravel_index(X.argmax(),X.shape)
c=json.load(open('/Users/artemii/Documents/fastscan/viz/data/mars_census.json'))
def surv(fam):
    i=next(i for i,p in enumerate(P) if p[0]['fam']==fam and (fam!=4 or 200<(p[0]['t']-S0)/SOL<260)); g=np.arange(.3,.96,.01); r=[]
    for rev in(0,1):
        k=(D[:,0]==i)&(D[:,1]==rev)&(np.abs(D[:,2]-P[i][0]['t'])>60); r.append([int((D[k,3]>=x).sum()) for x in g])
    return dict(sol=round((P[i][0]['t']-S0)/SOL),fwd=r[0],rev=r[1])
o=dict(det=[[round(float(s),4),round(float(L),2),round(float(q),2),nm[a_] if d<60 else ''] for s,L,q,a_,d in zip(sol,ls(T),e['cc'],j,m)],
 mqs=[[round(round(x[0]-x[1]/24)+x[1]/24,4),x[2],1 if x[3]=='SHF' else 0] for x in c['mqs_events']],
 hear=[[k,round(v,2)] for k,v in sorted(hear.items())],n=Z.shape[1],waves=base64.b64encode(Z.tobytes()).decode(),crack=surv(4))
s='window.CRACK='+json.dumps(o,separators=(',',':'))+';'; open('/Users/artemii/Documents/fastscan/viz/data/dusk_source.js','w').write(s); print(len(s))
