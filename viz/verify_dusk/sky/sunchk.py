import json,numpy as np
from astropy.time import Time
from astropy.coordinates import get_body_barycentric,solar_system_ephemeris
solar_system_ephemeris.set('builtin')
o=np.array(json.load(open('sunjs.json')));S0,SOL=1543209050,88775.244
t=Time(S0+o[:,0]*SOL,format='unix');r=np.pi/180
v=(get_body_barycentric('sun',t)-get_body_barycentric('mars',t)).xyz.to('au').value.T
R=np.linalg.norm(v,axis=1);u=v/R[:,None]
T=(t.tdb.jd-2451545)/36525;d=t.tdb.jd-2451545
a0=(317.68143-.1061*T)*r;d0=(52.8865-.0609*T)*r;W=(176.63+350.89198226*d)*r
W=W-(R*499.0048/86400)*350.89198226*r*0
P=np.c_[np.cos(d0)*np.cos(a0),np.cos(d0)*np.sin(a0),np.sin(d0)]
Q=np.c_[-np.sin(a0),np.cos(a0),0*a0];Y=np.cross(P,Q)
X=Q*np.cos(W)[:,None]+Y*np.sin(W)[:,None];Yb=np.cross(P,X)
b=np.c_[(u*X).sum(1),(u*Yb).sum(1),(u*P).sum(1)];la,lo=4.5024*r,135.6234*r
E=-b[:,0]*np.sin(lo)+b[:,1]*np.cos(lo);U=np.cos(la)*(b[:,0]*np.cos(lo)+b[:,1]*np.sin(lo))+np.sin(la)*b[:,2];N=-np.sin(la)*(b[:,0]*np.cos(lo)+b[:,1]*np.sin(lo))+np.cos(la)*b[:,2]
al=np.degrees(np.arcsin(U));az=np.degrees(np.arctan2(E,N))%360
print('alt diff',(o[:,2]-al).min(),(o[:,2]-al).max(),'az diff',(o[:,3]-az).min(),(o[:,3]-az).max())
print('diam deg',(2*np.degrees(np.arcsin(696000/149597870.7/R))).min(),(2*np.degrees(np.arcsin(696000/149597870.7/R))).max())
