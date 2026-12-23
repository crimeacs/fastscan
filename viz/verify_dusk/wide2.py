import numpy as np
from scipy.ndimage import gaussian_gradient_magnitude,distance_transform_edt,binary_erosion
from scipy.signal import fftconvolve
h=np.load('img/hifull.npy'); ok=h>0;g=ok.reshape(700,4,700,4).all((1,3));b=h.reshape(700,4,700,4).mean((1,3))
def gr(a,v):
    a=np.where(v,a,np.median(a[v])); G=gaussian_gradient_magnitude(a,1.2); v=binary_erosion(v,iterations=6); k=np.median(G[v]); G=np.log1p(np.clip(G/k,0,30)); return np.where(v,G-G[v].mean(),0),v
H,m=gr(b,g)
for sl in (slice(150,550),slice(50,350),slice(350,650)):
    T=H[sl,150:550]; mt=m[sl,150:550].astype(float); T=(T-T[mt>0].mean())*mt; T/=np.sqrt((T**2).sum())
    for nm in 'AB':
        a=np.load(f'img/big{nm}.npy'); v=np.isfinite(a)&(a!=0)&(a>-1000); G,_=gr(a,v); q=fftconvolve(G,T[::-1,::-1],'valid')/np.sqrt(np.maximum(fftconvolve(G**2,mt[::-1,::-1],'valid'),mt.sum()*.05*G.var())); i,j=np.unravel_index(q.argmax(),q.shape); yy,xx=np.indices(q.shape); nx=q[np.hypot(yy-i,xx-j)>8].max(); print('rows',sl.start,sl.stop,nm,'corr %.3f next %.3f'%(q.max(),nx),'content is %.2f km south, %.2f km east of label'%((i-300-sl.start)*.02,(j-450)*.02))
