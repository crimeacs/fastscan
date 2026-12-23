import numpy as np
exec(open('pol3.py').read().split("rng=np.random")[0])
# combined estimate, first arrival 2.4-3.0 s; axis (mod 180) and sign separately, resampling events
rng=np.random.default_rng(2); allk=np.logical_or.reduce(list(G.values()))
for bd in ((2,4),(2.5,5),(3,6),(4,9)):
    y=bp(X,*bd); w=1/(y[:,:,240:800]**2).mean((1,2)); st=lambda i:(y[i]*w[i,None,None]).sum(0)/w[i].sum()
    I=np.flatnonzero(allk); s=st(I); b=pol(s,2.4,3.0); bs=np.array([pol(st(rng.choice(I,len(I))),2.4,3.0)[0] for _ in range(400)]); r=np.radians(2*bs); m=np.exp(1j*r).mean(); axm=np.degrees(np.angle(m))/2%180; sd=np.degrees(np.sqrt(-2*np.log(abs(m))))/2
    nw=((bs>axm+90)&(bs<axm+270)).mean(); print(bd,'n',len(I),'baz %.0f inc %.0f rect %.2f | axis %.0f/%.0f ± %.0f | NW side in %.0f%% of resamples'%(*b,axm,axm+180,sd,100*nw))
y=bp(X,2,9); w=1/(y[:,:,240:800]**2).mean((1,2))
for n,k in {**G,'all':allk}.items():
    i=np.flatnonzero(k); P=[]
    for _ in range(200):
        j=rng.choice(i,len(i)); s=(y[j]*w[j,None,None]).sum(0)/w[j].sum(); h=np.sqrt(np.convolve((s**2).sum(0),np.ones(8)/8,'same')); z=np.sqrt(np.convolve(s[0]**2,np.ones(8)/8,'same')); nh=np.sqrt((h[240:800]**2).mean()); nz=np.sqrt((z[240:800]**2).mean())
        a=np.flatnonzero(h[13*sr:]>4*nh)[0]/sr+1; c=np.flatnonzero(z[int(14.9*sr):]>.5*z[int(14.9*sr):int(16.5*sr)].max())[0]/sr+2.9; P.append((a,c))
    P=np.array(P); print(n,'first %.2f±%.2f second %.2f±%.2f delay %.2f±%.2f'%(P[:,0].mean(),P[:,0].std(),P[:,1].mean(),P[:,1].std(),(P[:,1]-P[:,0]).mean(),(P[:,1]-P[:,0]).std()))
