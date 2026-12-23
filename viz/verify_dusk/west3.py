import sys,orb
from orb import *
from scipy.ndimage import distance_transform_edt
exec(open('west.py').read().split("at(0,0);")[0].split("from orb import *")[1]); i_=sys.argv[1]; W=B+f'hirise/uncontrolled/{i_}_RED/{i_}_RED.tif'
at(0,0); a=orb.grab(W,7000,700,'w_'+i_).filled(0).astype(float); c=np.load('img/ctx2.npy'); H,m=gr(a,a>0); G,_=gr(np.nan_to_num(c),np.isfinite(c)); off=[]
for s in (slice(120,330),slice(280,480)):
    cols=np.flatnonzero(m[s].mean(0)>.5); k=slice(max(cols[0],40),min(cols[-1],660)); mt=m[s,k].astype(float); T=H[s,k]*mt; T=(T-T[mt>0].mean())*mt; T/=np.sqrt((T**2).sum()); q=fftconvolve(G,T[::-1,::-1],'valid')/np.sqrt(np.maximum(fftconvolve(G**2,mt[::-1,::-1],'valid'),mt.sum()*.05*G.var())); i,j=np.unravel_index(q.argmax(),q.shape); off.append((i-s.start,j-k.start,q.max()))
print('RES',i_,'offsets (20 m px)',[(int(a),int(b),round(float(c_),2)) for a,b,c_ in off],'cols',cols[0],cols[-1])
