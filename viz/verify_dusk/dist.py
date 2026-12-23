# Distance from the P-S delay through random layered models (Hobiger et al. 2021, Table 2 prior ranges)
import numpy as np
r=np.random.default_rng(0); N=20000; X=np.geomspace(5,6000,500)
def first(h,v):  # surface source and receiver: direct wave plus head waves along each faster layer
    t=X/v[0]
    for k in range(1,len(v)):
        if v[k]<=max(v[:k]): continue
        s=np.sqrt(1/np.array(v[:k])**2-1/v[k]**2); xc=2*sum(h[i]*(1/v[k])/s[i] for i in range(k)); th=X/v[k]+2*sum(h[i]*s[i] for i in range(k)); t=np.where(X>=xc,np.minimum(t,th),t)
    return t
U=r.uniform
for name,lo,hi in (('second wave 3.60 s (vertical jump)',.98,1.10),('sideways motion rises 3.0-3.1 s',.45,.62),('either',.45,1.10)):
    out=[]
    for _ in range(N//4):
        h=[U(3,6),U(5,25),U(100,200)]; vp=[U(80,300),U(200,2000),U(500,4000)]; nu=U(.2,.4,3); k=np.sqrt((2-2*nu)/(1-2*nu)); vs=[p/q for p,q in zip(vp,k)]
        if not(vp[0]<vp[1]<vp[2]): continue
        d=first(h,vs)-first(h,vp); t=U(lo,hi); j=np.argmax(d>=t)
        if d[j]>=t: out.append(X[j])
    print(name,len(out),'distance m 5/16/50/84/95%:',np.percentile(out,[5,16,50,84,95]).round())
