import pickle,glob,numpy as np
from datetime import datetime,timezone
from ext import ls,S0,SOL
e=pickle.load(open('scan/ext.pkl','rb')); T,cc,E=e['T'],e['cc'],np.array(e['E']); sol=(T-S0)/SOL; so=np.floor(sol)
fs=sorted(glob.glob('scan/lean/chunk*.pkl')); N=np.concatenate([x[1] for x in (pickle.load(open(f,'rb')) for f in fs) if x[1] is not None])
Es=np.median(E*cc**2); c0=np.quantile(cc,.8); print('median signal energy',Es,'c0',c0)
ns=np.floor(N[:,0]); lm=N[:,0]%1*24
hear={}
for s in np.unique(ns):
    k=(ns==s)&(lm>16.6)&(lm<18.5)
    if k.sum()<60: continue   # need most of the dusk window recorded
    hear[int(s)]=float((c0*np.sqrt(Es/(Es+N[k,1]))>.55).mean())
S=np.array(list(hear)); H=np.array(list(hear.values())); det=set(so.astype(int))
for a,b in((76,185),(186,268),(269,331),(332,391),(392,600),(600,750),(750,850),(851,1053),(1054,1150),(1150,1440)):
    k=(S>=a)&(S<=b); print(a,b,'Ls %.0f-%.0f'%(ls(S0+a*SOL),ls(S0+b*SOL)),'evenings recorded',k.sum(),'expected-audible sum %.1f'%H[k].sum(),'evenings>50%% audible %d'%(H[k]>.5).sum(),'of which cracked',sum(s in det for s in S[k][H[k]>.5]),'heard total',sum(a<=s<=b for s in det))
ev=[l.split('|') for l in open('/Users/artemii/.cache/fastscan/mars_insight/mqs_v14.txt')][1:]
mt=np.array([datetime.fromisoformat(r[1][:19]).replace(tzinfo=timezone.utc).timestamp() for r in ev]); ty=[r[-1].strip() for r in ev]; nm=[r[8] for r in ev]
d=np.abs(T[:,None]-mt); j=d.argmin(1); m=d.min(1); print('in catalogue <60s',(m<60).sum(),'<30',(m<30).sum(),'<120',(m<120).sum()); from collections import Counter; print(Counter(ty[a] for a,b in zip(j,m) if b<60))
print('per sol counts',Counter(Counter(so.astype(int)).values()))
y1=sol<600; M=e['M']; print('n',y1.sum(),(~y1).sum(),'median cc within y1 %.2f y2 %.2f between %.2f'%(np.median(M[np.ix_(y1,y1)]),np.median(M[np.ix_(~y1,~y1)]),np.median(M[np.ix_(y1,~y1)])))
# nearest-season twin
L=ls(T); 
for a,b in((33,50),(50,70),(70,100),(100,130)):
    p=y1&(L>=a)&(L<b); q=(~y1)&(L>=a)&(L<b); print(a,b,p.sum(),q.sum(),'cross-year median %.2f'%np.median(M[np.ix_(p,q)]) if p.any() and q.any() else '','LMST',np.median(sol[p]%1*24).round(2) if p.any() else '',np.median(sol[q]%1*24).round(2) if q.any() else '', 'IQR',np.percentile(sol[p|q]%1*24,[25,75]).round(2))
pickle.dump((hear,j,m,nm,ty),open('scan/hear.pkl','wb'))
