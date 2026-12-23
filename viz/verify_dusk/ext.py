import os,pickle,glob,json,base64
os.environ['OMP_NUM_THREADS']='1'
from lean import *
from collections import defaultdict
P=pickle.load(open('scan/pick.pkl','rb'))
fs=sorted(glob.glob('scan/lean/chunk*.pkl')); print(len(fs),'chunks')
X=[pickle.load(open(f,'rb')) for f in fs]
D=np.array([(d[0],d[1],d[2],d[3],d[4]) for x in X for d in x[0]]); N=np.concatenate([x[1] for x in X if x[1] is not None])
fam=np.array([P[int(i)][0]['fam'] for i in D[:,0]]); crack=np.isin(fam,[4,7,16])
print('ANY reversed >.55:',int((crack&(D[:,1]==1)&(D[:,3]>.55)).sum()),'rev max',D[crack&(D[:,1]==1),3].max())
ix=np.flatnonzero(crack&(D[:,1]==0)&(D[:,3]>.55)); ix=ix[np.argsort(-D[ix,3])]; T=[]
for i in ix:
    if all(abs(D[i,2]-t)>15 for t in T): T.append(D[i,2])
T=np.sort(T); print('unique',len(T))
rng=[]
for f in FILES:
    b=os.path.basename(f).split('_'); g=lambda s:U(s[:4]+'-'+s[4:6]+'-'+s[6:8]).timestamp; rng.append((g(b[2]),g(b[3]),f))
def one(t):
    for a,b,f in rng:
        if a<=t<b: 
            x,ok=loadwin(f,t-60,t+60); return filt(x,3.2,7.8)[:,int(35*R):int(85*R)] if ok[600:1800].all() else None
def ls(t):
    d=(t/86400+2440587.5+69.184/86400)-2451545.0;M=np.radians(19.3871+.52402073*d)
    return (270.3871+.524038496*d+(10.691+3e-7*d)*np.sin(M)+.623*np.sin(2*M)+.05*np.sin(3*M)+.005*np.sin(4*M))%360
if __name__=='__main__':
    ref=next(p for p in P if p[0]['fam']==4 and 200<(p[0]['t']-S0)/SOL<260)
    with Pool(4) as p: Y=p.map(one,T)
    ok=[i for i,y in enumerate(Y) if y is not None]; T=T[ok]; Y=[Y[i] for i in ok]
    UP=4; from scipy.signal import resample
    Y=[resample(y,y.shape[1]*UP,axis=1) for y in Y]; q=resample(ref[1],ref[1].shape[1]*UP,axis=1)
    def al(q,y):
        c=sum(np.correlate(y[k],q[k],'valid') for k in range(3)); e=np.r_[0,np.cumsum((y**2).sum(0))]; m=q.shape[1]
        c=c/np.sqrt((e[m:]-e[:-m])*(q**2).sum()); j=c.argmax(); return j,c[j]
    for it in range(3):
        A=[al(q,y) for y in Y]; m=q.shape[1]; cc=np.array([a[1] for a in A]); W=np.array([y[:,j:j+m]/np.sqrt((y[:,j:j+m]**2).sum()) for (j,_),y in zip(A,Y)])
        q=W[cc>np.quantile(cc,.4)].mean(0)
    # correlation matrix, zero lag after alignment
    pre=int(3*R*UP); G=np.array([np.pad(y,((0,0),(0,4000)))[:,j+int(12*R*UP):j+int(30*R*UP)] for (j,_),y in zip(A,Y)],dtype='f4')
    M=(W.reshape(len(W),-1)@W.reshape(len(W),-1).T); sol=(T-S0)/SOL; y2=sol>700
    print('stack cc',np.percentile(cc,[0,10,50,90]).round(2)); 
    if y2.any():
        XM=np.where(y2[None]&~y2[:,None],M,-1); i,j=np.unravel_index(XM.argmax(),XM.shape); print('best interyear',XM.max(),sol[i],sol[j],'median',np.median(XM[XM>-1]))
    cov=q@q.T; v=np.linalg.eigh(cov)[1][:,-1]; print('polarisation ZNE',v.round(2),np.linalg.eigvalsh(cov).round(4))
    pickle.dump(dict(T=T,cc=cc,M=M,W=W,q=q,v=v,E=[float((y[:,j:j+m]**2).sum()/UP) for (j,_),y in zip(A,Y)],G=G),open('scan/ext.pkl','wb'))
    print('sols',sol.round().astype(int).tolist()); print('ls',ls(T).round().astype(int).tolist()); print('lmst',np.percentile(sol%1*24,[0,5,50,95,100]).round(2))
