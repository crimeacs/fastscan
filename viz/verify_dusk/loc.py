# Two best sources: first-wave direction, first-to-second delay, and distance through shared random ground models
import json
src=open('two.py').read().split("r=np.random")[0]; exec(src)
r=np.random.default_rng(3); out=[]
bz2=lambda x:signal.sosfiltfilt(signal.butter(2,[3,7.8],'band',fs=sr,output='sos'),x)
for q in O[:2]:
    if q['main']: X=np.pad(m['X'],((0,0),(0,0),(4000,5600-m['X'].shape[2]))); t=m['T']
    else: t=q['t']; X=np.array([signal.resample(d['raw'][ti[a]]-d['raw'][ti[a]].mean(1,keepdims=True),9600,axis=1) for a in t])
    ref=bz2(q['s'])[:,1600:2400]; o=[];k=[];cc=[]
    for x,a in zip(X,t):
        u=ncc(bz2(x),ref); u[:1600]=0; j=int(u.argmax())
        if j>=1600 and j+1280<=9600: o.append(x[:,j-1600:j+1280]); k.append((a-S0)/SOL); cc.append(u[j])
    o=np.array(o);k=np.array(k);cc=np.array(cc); g=cc>.5; o=o[g];k=k[g]; on=q['on']; f=bp(o); w=1/(f[:,:,80:9*sr]**2).mean((1,2)); st=lambda i:(f[i]*w[i,None,None]).sum(0)/w[i].sum()
    def pick(s):
        e=np.sqrt(np.convolve((s**2).mean(0),np.ones(12)/12,'same')); n0=np.sqrt((e[80:9*sr]**2).mean()); z=np.sqrt(np.convolve(s[0]**2,np.ones(8)/8,'same')); a=on-int(1.2*sr); h=np.flatnonzero(np.convolve(e[a:]>3*n0,np.ones(16),'valid')>=15); p=a+h[0]
        c=p+24; zz=z[c:c+int(1.5*sr)]; sj=c+np.flatnonzero(zz>.5*z[p:p+int(1.6*sr)].max())[0]; return p,sj
    s=st(np.arange(len(o))); p,sj=pick(s); P=[];A=[]
    for _ in range(300):
        i=r.choice(len(o),len(o)); u=st(i); a,b=pick(u); P.append((b-a)/sr); A.append(pol(u[:,p:p+int(.5*sr)])[0])
    A=np.array(A); z=np.exp(2j*np.radians(A)).mean(); yr=[pol(st(np.flatnonzero(h))[:,p:p+int(.5*sr)])[0] for h in (k<668,k>=668)]
    n0=np.sqrt((s[:,80:9*sr]**2).mean()); print('main' if q['main'] else 'B','n',len(o),'years',(k<668).sum(),(k>=668).sum(),'LMST',np.percentile(k%1*24,[10,50,90]).round(1),'first wave snr %.1f'%(np.sqrt((s[:,p:p+40]**2).mean())/n0),'dir %.0f inc %.0f rect %.2f'%pol(s[:,p:p+40]),'axis %.0f±%.1f'%(np.degrees(np.angle(z))/2%180,np.degrees(np.sqrt(-2*np.log(abs(z))))/2),'sense %.2f'%np.mean(np.cos(np.radians(A-pol(s[:,p:p+40])[0]))>0),'years',np.round(yr),'delay',np.percentile(P,[5,50,95]).round(2))
    for b in ((2,4),(3,6),(4,9)):
        ff=bp(o,*b); ww=1/(ff[:,:,80:9*sr]**2).mean((1,2)); u=(ff*ww[:,None,None]).sum(0)/ww.sum(); print('   ',b,['%.0f/r%.2f'%(lambda v:(v[0],v[2]))(pol(u[:,p:p+int(x*sr)])) for x in (.3,.4,.5,.6)])
    out.append(dict(P=P,s=s/n0,p=p,sj=sj,k=k,ax=float(np.degrees(np.angle(z))/2%180)))
# shared ground
exec(open('dist.py').read().split("U=r.uniform")[0]); U=r.uniform; res=[]
for _ in range(8000):
    h=[U(3,6),U(5,25),U(100,200)]; vp=[U(80,300),U(200,2000),U(500,4000)]; kk=np.sqrt((2-2*(nu:=U(.2,.4,3)))/(1-2*nu)); vs=[a/b for a,b in zip(vp,kk)]
    if not(vp[0]<vp[1]<vp[2]): continue
    dd=first(h,vs)-first(h,vp); x=[]
    for q in out:
        tt=r.choice(q['P'])+r.normal(0,.05); j=int(np.argmax(dd>=tt)); x.append(X[j] if dd[j]>=tt else np.nan)
    res.append(x)
res=np.array(res); res=res[~np.isnan(res).any(1)]; print('models',len(res)); 
for i in (0,1): print('distance km 5/16/50/84/95',(np.percentile(res[:,i],[5,16,50,84,95])/1000).round(2))
print('ratio B/main',np.percentile(res[:,1]/res[:,0],[5,50,95]).round(2),'B nearer in',np.mean(res[:,1]<res[:,0]).round(2))
pickle.dump((out,res),open('scan/loc.pkl','wb'))
