# Joint probabilistic location of both sources. Direction errors calibrated by injecting waves into real noise.
import sys; code=open('loc2.py').read(); head,_=code.split("    def pick(s):"); FR=.35
exec(head+"\n    out.append((q,o,k,f,w,on,st))\n")
L=pickle.load(open('scan/loc_.5.pkl','rb'))[0]; DL=pickle.load(open('scan/loc3.pkl','rb'))[0]; r=np.random.default_rng(7)
BD=((2,4),(2.5,5),(3,6),(2,6),(4,9)); WN=(.3,.4,.5,.6)
def rot(a): c,s=np.cos(np.radians(a)),np.sin(np.radians(a)); return np.array([[c,s],[-s,c]])
# site response: horizontal energy 1.39x stronger along 36 deg -> undo as amplitude sqrt(1.39)
def unsite(x,g): 
    R=rot(36); y=x.copy(); h=R@x[1:]; h[0]/=g; y[1:]=R.T@h; return y
post=[]
for (q,o,k,f,w,on,st),l in zip(out,L):
    p=l['p']; nm='main' if q['main'] else 'B'; FF=[bp(o,*b) for b in BD]; WW=[1/(x[:,:,80:9*sr]**2).mean((1,2)) for x in FF]; S=[];raw_=[]
    for _ in range(1500):
        j=r.integers(5); i=r.choice(len(o),len(o)); s=(FF[j][i]*WW[j][i,None,None]).sum(0)/WW[j][i].sum(); a=p+r.integers(-4,5); n=int(r.choice(WN)*sr); g=r.uniform(1,1.39**.5*1.0+.0) if r.random()<.3 else 1.39**.5; seg=s[:,a:a+n]; raw_.append(pol(seg)[0]); S.append(pol(unsite(seg,g))[0])
    S=np.array(S); raw_=np.array(raw_)
    # injection: same stack noise, linear wave of random azimuth, same strength and incidence 75-88 deg
    E=[];sg=[]; s=st(np.arange(len(o))); amp=np.sqrt((s[:,p:p+40]**2).sum(0).mean()); T_=s[:,p:p+40]; pc=np.linalg.svd(T_,full_matrices=False)[2][0]; pc/=np.sqrt((pc**2).mean())
    for _ in range(1500):
        i=r.choice(len(o),len(o)); u=st(i); a=r.integers(100,p-120); az=r.uniform(0,360); inc=np.radians(r.uniform(72,86)); v=np.array([np.cos(inc),-np.sin(inc)*np.cos(np.radians(az)),-np.sin(inc)*np.sin(np.radians(az))]); y=u[:,a:a+40]+amp*np.outer(v,pc); e=(pol(y)[0]-az+180)%360-180; sg.append(abs(e)<90); E.append((e+90)%180-90)
    E=np.array(E); ax2=np.exp(2j*np.radians(S)).mean(); axis=np.degrees(np.angle(ax2))/2%180; sp=np.degrees(np.sqrt(-2*np.log(abs(ax2))))/2; ends=[np.mean(np.cos(np.radians(S-axis))>0),0]; ends[1]=1-ends[0]
    print(nm,'axis raw %.0f corrected %.0f spread %.1f | injected direction error: median %.1f, 68%% %.1f, 95%% %.1f, correct end %.2f | support for end %.0f: %.2f, end %.0f: %.2f'%(np.degrees(np.angle(np.exp(2j*np.radians(raw_)).mean()))/2%180,axis,sp,np.median(abs(E)),*np.percentile(abs(E),[68,95]),np.mean(sg),axis,ends[0],axis+180,ends[1]))
    post.append(dict(S=S,E=E,axis=axis,acc=np.mean(sg)))
# ground: (a) ray tracing with later-result bounds, (b) long-wavelength average, wavelengths here are 100s of m
X=np.geomspace(20,14000,600)
def first(h,v):  # surface source and receiver: direct wave plus head waves along each faster layer
    t=X/v[0]
    for k in range(1,len(v)):
        if v[k]<=max(v[:k]): continue
        s=np.sqrt(1/np.array(v[:k])**2-1/v[k]**2); xc=2*sum(h[i]*(1/v[k])/s[i] for i in range(k)); th=X/v[k]+2*sum(h[i]*s[i] for i in range(k)); t=np.where(X>=xc,np.minimum(t,th),t)
    return t

r=np.random.default_rng(8);U=r.uniform; M={0:[],1:[]}
for n in range(16000):
    k=U(1.6,2.0); m_=n%2
    if m_==0:
        vs=[U(84,152),U(400,1000),U(700,2200)]; 
        if vs[2]<=vs[1]: continue
        h=[U(.5,1.5),U(5,25),U(15,150)]; vp=[v*k for v in vs]; dd=first(h,vs)-first(h,vp)
    else: v=U(500,1900); dd=X*(1/v-1/(v*k))
    x=[]
    for d_ in DL: tt=r.choice(d_); j=int(np.argmax(dd>=tt)); x.append(X[j] if dd[j]>=tt else np.nan)
    M[m_].append(x)
for a in M: M[a]=np.array(M[a]); M[a]=M[a][~np.isnan(M[a]).any(1)]/1000; print(('ray','average')[a],len(M[a]),[np.percentile(M[a][:,i],[5,16,50,84,95]).round(2).tolist() for i in (0,1)],'ratio',np.percentile(M[a][:,1]/M[a][:,0],[16,50,84]).round(2))
pickle.dump((post,M),open('scan/prob.pkl','wb'))
