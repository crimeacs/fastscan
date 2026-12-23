import sys; FRS=(.35,.5)
code=open('loc2.py').read(); head,rest=code.split("    def pick(s):")
FR=.35
body="""
    out.append((q,o,k,f,w,on,st))
"""
exec(head+body)
exec(open('dist.py').read().split("U=r.uniform")[0]); U=r.uniform
L=pickle.load(open('scan/loc_.5.pkl','rb'))[0]; DL=[];R2=[]
for (q,o,k,f,w,on,st),l in zip(out,L):
    p=l['p']; smz=lambda s:np.sqrt(np.convolve(s[0]**2,np.ones(8)/8,'same')); y=[np.flatnonzero(k<668),np.flatnonzero(k>=668)]
    for n,i in zip(('all','yr1','yr2'),[np.arange(len(o))]+y):
        s=st(i); n0=np.sqrt((s[:,80:9*sr]**2).mean()); null=[np.sqrt((s[:,a:a+32]**2).mean())/n0 for a in range(80,p-60,8)]; print('main' if q['main'] else 'B',n,'first wave 0-0.4 s: %.1fx noise (largest noise window %.1f)'%(np.sqrt((s[:,p:p+32]**2).mean())/n0,max(null)),'dir %.0f inc %.0f rect %.2f'%pol(s[:,p:p+40]))
    a,b=st(y[0])[:,p-8:p+48].ravel(),st(y[1])[:,p-8:p+48].ravel(); print('   year-to-year waveform match of first wave %.2f'%(a@b/np.sqrt(a@a*(b@b))))
    d=[]
    for _ in range(400):
        z=smz(st(r.choice(len(o),len(o))))[p+8:p+130]; d.append(np.flatnonzero(z>r.choice(FRS)*z.max())[0]/sr+.1)
    d=np.array(d)+r.uniform(-.1,.1,400); DL.append(d); print('   delay 5/50/95',np.percentile(d,[5,50,95]).round(2))
for _ in range(9000):
    h=[U(3,6),U(5,25),U(100,200)]; vp=[U(80,300),U(200,2000),U(500,4000)]; nu=U(.2,.4,3); kk=np.sqrt((2-2*nu)/(1-2*nu)); vs=[a/b for a,b in zip(vp,kk)]
    if not(vp[0]<vp[1]<vp[2]): continue
    dd=first(h,vs)-first(h,vp); x=[]
    for d_ in DL: tt=r.choice(d_); j=int(np.argmax(dd>=tt)); x.append(X[j] if dd[j]>=tt else np.nan)
    R2.append(x)
R2=np.array(R2); R2=R2[~np.isnan(R2).any(1)]
for i,n in enumerate(('main','B')): print(n,'distance km 5/16/50/84/95',(np.percentile(R2[:,i],[5,16,50,84,95])/1000).round(2))
print('B/main ratio',np.percentile(R2[:,1]/R2[:,0],[5,50,95]).round(2)); pickle.dump((DL,R2),open('scan/loc3.pkl','wb'))
from ext import ls
for q in out: k=q[2]; T_=S0+k*SOL; print([ (round(float(ls(T_[g].min()))),round(float(ls(T_[g].max())))) for g in (k<668,k>=668)])
