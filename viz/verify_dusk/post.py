import pickle,numpy as np
from scipy.ndimage import gaussian_filter,distance_transform_edt
post,M=pickle.load(open('scan/prob.pkl','rb')); r=np.random.default_rng(4); z=np.load('img/demrel.npy'); gy,gx=np.gradient(gaussian_filter(z,1.5),20); sl=np.degrees(np.arctan(np.hypot(gx,gy)))
n=140; o={}
def hdr(H,p): f=np.sort(H.ravel())[::-1]; c=np.cumsum(f)/f.sum(); return f[np.searchsorted(c,p)]
near=distance_transform_edt(sl<8)*.02 # km to ground steeper than 8 deg
def samp(k,N,az=None):
    m=r.integers(0,2,N); d=np.array([M[a][r.integers(len(M[a])),k] for a in m]); q=post[k]; a=(q['S'][r.integers(len(q['S']),size=N)] if az is None else az+0*d)+q['E'][r.integers(len(q['E']),size=N)]+r.normal(0,3,N); return d,a
for k,nm in enumerate(('main','B')):
    d,a=samp(k,200000); x,y=d*np.sin(np.radians(a)),d*np.cos(np.radians(a)); H,_,_=np.histogram2d(y,x,bins=n,range=[[-7,7]]*2); H=gaussian_filter(H,1); H/=H.sum(); ax=post[k]['axis']; e=np.cos(np.radians(a-ax))>0
    print(nm,'d 5/16/50/84/95',np.percentile(d,[5,16,50,84,95]).round(1),'end %.0f: %.2f'%(ax,e.mean()),'ax spread68',np.percentile((a-ax+90)%180-90,[16,84]).round(1),'area68 %.1f km2 area90 %.1f'%((H>=hdr(H,.68)).sum()*.01,(H>=hdr(H,.9)).sum()*.01),'outside map %.3f'%(np.maximum(abs(x),abs(y))>7).mean())
    def steep(d,a):
        x,y=d*np.sin(np.radians(a)),d*np.cos(np.radians(a)); i=np.clip(((7-y)/.02).astype(int),0,699);j=np.clip(((x+7)/.02).astype(int),0,699); return (near[i,j]<.15).mean()
    al=np.array([steep(*samp(k,8000,z_)) for z_ in range(0,360,5)]); s1,s2=steep(d[e],a[e]),steep(d[~e],a[~e]); print('   share within 150 m of steep ground: end',round(ax),'%.3f'%s1,'opposite %.3f'%s2,'| random directions median %.3f, fraction of directions as steep: %.2f / %.2f'%(np.median(al),(al>=s1).mean(),(al>=s2).mean()))
    o[nm]=dict(H=H,d=np.percentile(d,[16,50,84]).tolist(),ax=ax,p=float(e.mean()))
# cross-check: truth from one ground treatment, analysed with the other
for A,Bm in ((0,1),(1,0)):
    print('coverage of 68%/95% when ground is wrong type:',[tuple(round(float(np.mean((M[A][:,k]>np.percentile(np.r_[M[0][:,k],M[1][:,k]],l))&(M[A][:,k]<np.percentile(np.r_[M[0][:,k],M[1][:,k]],100-l)))),2) for l in (16,2.5)) for k in (0,1)])
pickle.dump(o,open('scan/post.pkl','wb'))
