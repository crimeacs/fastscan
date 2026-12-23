import numpy as np
exec(open('pol3.py').read().split("rng=np.random")[0])
# robustness: per-axis gain errors, instrument-glitch check, chance agreement, and Z-radial phase
allk=np.flatnonzero(np.logical_or.reduce(list(G.values()))); y=bp(X,2,6); w=1/(y[:,:,240:800]**2).mean((1,2)); st=lambda i:(y[i]*w[i,None,None]).sum(0)/w[i].sum()
az=np.radians([135.1,15,255]);dip=np.radians([-29.4,-29.2,-29.7]);A=np.c_[-np.sin(dip),np.cos(dip)*np.cos(az),np.cos(dip)*np.sin(az)];s=st(allk)
for win in ((2.45,2.75),(2.4,3.0),(2.75,3.05)):
    b=[pol(np.linalg.inv(A)@(np.diag(1+.05*np.random.default_rng(i).normal(size=3))@A@s),*win)[0] for i in range(300)]
    uvw=(A@s)[:,int((win[0]+12)*sr):int((win[1]+12)*sr)]; print(win,'baz %.0f'%pol(s,*win)[0],'gain error 5%% spread %.0f-%.0f'%(np.percentile(b,5),np.percentile(b,95)),'share by pendulum',((uvw**2).sum(1)/(uvw**2).sum()).round(2))
# chance: same windows placed in noise, 4 groups; how often do four axes agree as tightly?
def spread(t0,t1):
    a=np.radians([2*pol(S[n],t0,t1)[0] for n in G]); return abs(np.exp(1j*a).mean())
S={n:st(np.flatnonzero(k)) for n,k in G.items()}; obs=spread(2.4,3.0); nul=[spread(t,t+.6) for t in np.arange(-10,1.5,.1)]; print('axis agreement obs %.3f, noise windows median %.2f max %.2f, frac>=obs %.3f'%(obs,np.median(nul),max(nul),np.mean(np.array(nul)>=obs)))
# transverse/radial energy with time assuming 310
a=np.radians(310)
for n in ['19 early','21 early','19 late','21 late']:
    q=S[n]; r=q[1]*np.cos(a)+q[2]*np.sin(a); t=-q[1]*np.sin(a)+q[2]*np.cos(a); print(n,[(round(x,1),'Z%.0f R%.0f T%.0f'%tuple(np.sqrt((v[int((x+12)*sr):int((x+12.3)*sr)]**2).mean())/np.sqrt((q[:,240:800]**2).mean()) for v in (q[0],r,t))) for x in (2.4,2.7,3.0,3.3,3.6,3.9)])
