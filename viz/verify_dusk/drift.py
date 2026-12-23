import pickle,numpy as np
from scipy.stats import spearmanr
from ext import ls,S0,SOL
e=pickle.load(open('scan/ext.pkl','rb')); G=e['G'].astype('f8')[:,:,120:880]; T=e['T']; sol=(T-S0)/SOL; L=ls(T); y1=np.flatnonzero(sol<600);y2=np.flatnonzero(sol>600)
q=G/np.sqrt((G**2).sum((1,2)))[:,None,None]; q=q.reshape(len(q),-1); M=q[y1]@q[y2].T
nb=M.argmax(0); d=np.abs(L[y1[nb]]-L[y2]); rho=spearmanr(L[y1[nb]],L[y2])[0]
rng=np.random.default_rng(0); perm=[np.median(np.abs(L[y1[nb]]-L[rng.permutation(y2)])) for _ in range(5000)]
good=M.max(0)>.8
print('median |dLs| to closest twin %.1f deg; shuffled %.1f (min %.1f); spearman %.2f'%(np.median(d),np.median(perm),min(perm),rho),'| good only: n',good.sum(),'median %.1f rho %.2f'%(np.median(d[good]),spearmanr(L[y1[nb]][good],L[y2][good])[0]))
# control for noise: season-binned stacks, across years
b=[(33,42),(42,50),(50,58),(58,72),(101,112),(112,130)]
S=lambda idx,a,c:(lambda s:s/np.linalg.norm(s))(q[idx][(L[idx]>=a)&(L[idx]<c)].sum(0))
A=np.array([S(y1,*x) for x in b]);B=np.array([S(y2,*x) for x in b]); print('rows 2019 stack, cols 2021 stack, Ls bins',b); print((A@B.T).round(3)); print('counts',[(int(((L[y1]>=x[0])&(L[y1]<x[1])).sum()),int(((L[y2]>=x[0])&(L[y2]<x[1])).sum())) for x in b])
