import pickle,json,numpy as np
from scipy.signal import resample
from lean import S0,SOL
e=pickle.load(open('scan/ext.pkl','rb')); G=e['G'].astype('f8'); T=e['T']; sol=(T-S0)/SOL; y1=np.flatnonzero(sol<600); y2=np.flatnonzero(sol>600)
def fr(a,b,sr=80,s=(1.5,11),ms=.03):
    # remaining energy after fitting one gain and one sub-sample shift (fit on the window s, 3 components)
    n=a.shape[1]; f=np.fft.rfftfreq(n,1/sr); B=np.fft.rfft(b,axis=1); k=slice(int(s[0]*sr),int(s[1]*sr)); best=(9,)
    for d in np.arange(-ms,ms+.001,.0025):
        c=np.fft.irfft(B*np.exp(-2j*np.pi*f*d),n,axis=1); g=(a[:,k]*c[:,k]).sum()/(c[:,k]**2).sum(); r=((a[:,k]-g*c[:,k])**2).sum()/(a[:,k]**2).sum()
        if r<best[0]: best=(r,d,g,c)
    return best
v=e['v']; P=np.einsum('nct,c->nt',G,v)[:,None]
k=slice(120,880); 
for nm,X in (('3C',G),('main dir',P)):
    q=X[:,:,k]; q=q/np.sqrt((q**2).sum((1,2)))[:,None,None]; q=q.reshape(len(q),-1); M=q[y1]@q[y2].T; i,j=np.unravel_index(M.argmax(),M.shape); a,b=X[y1[i]],X[y2[j]]
    r=fr(a,b); d=a-r[2]*r[3]; w=lambda s0,s1:(d[:,int(s0*80):int(s1*80)]**2).sum()/(a[:,int(s0*80):int(s1*80)]**2).sum()
    noise=((a[:,:100]**2).mean()+r[2]**2*(b[:,:100]**2).mean())/(a[:,k]**2).mean()
    print(nm,'best pair',sol[y1[i]].round(1),sol[y2[j]].round(1),'cc %.3f'%M.max(),'left over %.1f%%'%(100*r[0]),'search part 2-7.5s %.1f%%'%(100*w(2,7.5)),'unseen 7.5-12s %.1f%%'%(100*w(7.5,12)),'reversed %.0f%%'%(100*fr(a,b[:,::-1],ms=.12)[0]),'pre-event noise floor %.1f%%'%(100*noise))
    bm=[fr(X[y2[j]],X[y1[M[:,j].argmax()]])[0] for j in range(len(y2))]; print('  every second-year event minus closest first-year: left over pct 10/50/90',np.percentile(bm,[10,50,90]).round(3)*100)
T_,W=pickle.load(open('scan/tpl.pkl','rb')); from pair_fn import mx
K=[i for i,t in enumerate(T_) if t['fam']==37 and W[i] is not None]; b=max(((mx(W[i],W[j]),i,j) for i in K for j in K if i<j and abs(T_[i]['t']-T_[j]['t'])>0)); print('cerb closest pair',b[0],[(T_[x]['t']-S0)/SOL for x in b[1:]])
A,B=(resample(W[x].astype('f8'),W[x].shape[1]*4,axis=1) for x in b[1:]); bb=(-1,)
for s in range(-320,321):
    a=A[:,max(0,s):A.shape[1]+min(0,s)]; c=B[:,max(0,-s):B.shape[1]+min(0,-s)]; r=(a*c).sum()/np.sqrt((a**2).sum()*(c**2).sum())
    if r>bb[0]: bb=(r,s,a,c)
a,c=bb[2],bb[3]; g=(a*c).sum()/(c**2).sum(); vv=np.linalg.eigh(a@a.T+g*g*c@c.T)[1][:,-1]; pa,pc=vv@a,vv@c; g1=(pa*pc).sum()/(pc**2).sum(); print('cerb 3C cc %.3f left over %.0f%%; main dir cc %.3f left over %.0f%%'%(bb[0],100*(1-bb[0]**2),(pa*pc).sum()/np.sqrt((pa**2).sum()*(pc**2).sum()),100*((pa-g1*pc)**2).sum()/(pa**2).sum()),a.shape[1]/80,'s')
f=lambda x:(x/np.abs(x).max()*999).round().astype(int)[::2].tolist(); json.dump(dict(sol=[int((T_[x]['t']-S0)//SOL) for x in b[1:]],a=f(pa),b=f(pc)),open('scan/cerbpair.json','w'))
