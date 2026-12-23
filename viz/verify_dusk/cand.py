from orb import *
import sys; exec(open('wide2.py').read().split("for sl in")[0])
n,p=sys.argv[1:3]
a=grab(B+'ctx/controlled/usgs/'+p+'/'+p+'-DRG.tif',10000,1000,'cd'+n).filled(np.nan); v=np.isfinite(a)&(a!=0)&(a>-1000); G,_=gr(a,v)
for sl in (slice(100,400),slice(350,650)):
    T=H[sl,150:550]; mt=m[sl,150:550].astype(float); T=(T-T[mt>0].mean())*mt; T/=np.sqrt((T**2).sum()); q=fftconvolve(G,T[::-1,::-1],'valid')/np.sqrt(np.maximum(fftconvolve(G**2,mt[::-1,::-1],'valid'),mt.sum()*.05*G.var())); i,j=np.unravel_index(q.argmax(),q.shape); yy,xx=np.indices(q.shape); nx=q[np.hypot(yy-i,xx-j)>8].max(); c=v[150:850,150:850].mean(); print('RES',n,p,'valid14km %.2f'%c,'corr %.3f next %.3f'%(q.max(),nx),'S %.2f E %.2f'%((i-150-sl.start)*.02,(j-300)*.02))
