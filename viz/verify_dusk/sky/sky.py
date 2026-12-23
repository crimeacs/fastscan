"""Martian sky for InSight: Mie dust + backward Monte Carlo in a spherical atmosphere.
Dust: log-normal, r_eff 1.4 um, v_eff 0.35; n=1.52, k fitted so the single-scattering albedo matches
Schneegans et al. 2024 (feldspar + 3% hematite). Radiances are per unit solar irradiance at Mars.
Usage: sky.py OUT.npz [paths]"""
import sys,numpy as np,time
import miepython,numba as nb
from scipy.optimize import brentq
LAM=[.68,.55,.44];SSA=[.9614,.8286,.6917];EXT=np.array([31.93,30.64,30.26]);EXT=EXT/np.interp(.6,[.55,.68],[30.64,31.93])
R0,H,NU,TOP=3393.,11.1,.007,90.
ALB=np.array([.30,.15,.07])
ALT=np.array([-30,-26,-22,-19,-16,-14,-12,-10,-8,-6.5,-5,-4,-3,-2,-1,0,1,2,3,4.5,6,8,11,15,20,28,40],float)
EL=90*(np.arange(32)/31)**2;EL[0]=.05;AZ=180*(np.arange(16)/15)**1.6
rho=lambda h:np.exp(-h/H+NU*(1-np.exp(h/H)))
# --- Mie
th=np.radians(np.concatenate([np.arange(0,20,.1),np.arange(20,180.01,.5)]));mu=np.cos(th)
ve=.35;s2=np.log(1+ve);rg=1.4*np.exp(-2.5*s2);r=np.geomspace(.03,12,160);w=np.exp(-(np.log(r/rg))**2/2/s2)
def mie(l,k):
    x=2*np.pi*r/l;m=1.52-1j*k;qe,qs,_,_=miepython.efficiencies_mx(m,x)
    a=w*np.pi*r**2;return (qs*a).sum()/(qe*a).sum(),qs*a
P=[]
for l,s in zip(LAM,SSA):
    k=brentq(lambda k:mie(l,k)[0]-s,1e-5,.08);_,c=mie(l,k);m=1.52-1j*k;p=0
    for ri,ci in zip(r,c):
        p=p+ci*miepython.i_unpolarized(m,2*np.pi*ri/l,mu,norm='one')
    p/=np.trapezoid(p*np.sin(th),th)*2*np.pi;P.append(p)
    print(f'{l} um k={k:.4f} ssa={s} P(0)={p[0]:.1f}/sr g={2*np.pi*np.trapezoid(p*mu*np.sin(th),th):.3f}')
P=np.array(P);thd=np.degrees(th)
# back lobe of spheres is not seen for real dust grains: hold flat past 150 deg
i=np.searchsorted(thd,150);P[:,i:]=P[:,i:i+1]
for p in P:p/=np.trapezoid(p*np.sin(th),th)*2*np.pi
CDF=np.array([np.concatenate([[0],np.cumsum((p[1:]*np.sin(th[1:])+p[:-1]*np.sin(th[:-1]))/2*np.diff(th))]) for p in P]);CDF/=CDF[:,-1:]
NG=2048;gu=(np.arange(NG)+.5)/NG;INV=np.array([np.interp(gu,c,th) for c in CDF]);PT=np.array([np.interp(np.linspace(0,np.pi,1801),th,p) for p in P])
hh=np.linspace(0,TOP,9001);cz=np.trapezoid(rho(hh),hh)  # column, km
# --- optical depth to space, per unit vertical tau; nan->blocked
NHh,NM=91,721;HG=np.linspace(0,TOP,NHh);MG=np.linspace(-1,1,NM)
@nb.njit(parallel=True)
def ttab():
    T=np.empty((NHh,NM))
    for a in nb.prange(NHh):
        for b in range(NM):
            r=R0+HG[a]+1e-6;m=MG[b];q=r*r*(1-m*m)
            if m<0 and q<R0*R0:T[a,b]=1e3;continue
            L=-r*m+np.sqrt(max(0.,r*r*m*m-r*r+(R0+TOP)**2));n=800;s=0.
            for i in range(n):
                t=(i+.5)/n*L;h=np.sqrt(r*r+t*t+2*r*t*m)-R0;s+=np.exp(-h/H+NU*(1-np.exp(h/H)))
            T[a,b]=s*L/n/cz
    return T
@nb.njit
def look(T,h,m):
    a=min(max(h/TOP*(NHh-1),0),NHh-1.001);b=min(max((m+1)/2*(NM-1),0),NM-1.001);i=int(a);j=int(b);u=a-i;v=b-j
    return (T[i,j]*(1-v)+T[i,j+1]*v)*(1-u)+(T[i+1,j]*(1-v)+T[i+1,j+1]*v)*u
@nb.njit(parallel=True,fastmath=True)
def run(T,PT,INV,ssa,tau,alb,el,S,N,seed):
    nE=len(el);nA,nS=S.shape[0],S.shape[1];one=np.zeros((nE,nA,nS));mul=np.zeros((nE,nA,nS));k0=tau/cz
    for e in nb.prange(nE):
        np.random.seed(seed+e);ce,se=np.cos(el[e]),np.sin(el[e])
        # single scattering without the phase function
        L=-R0*se+np.sqrt(R0*R0*se*se-R0*R0+(R0+TOP)**2);n=600;od=0.
        for i in range(n):
            a=(i/n)**2*L;b=((i+1)/n)**2*L;t=(a+b)/2;x=t*ce;z=R0+t*se;rr=np.sqrt(x*x+z*z);h=rr-R0
            d=np.exp(-h/H+NU*(1-np.exp(h/H)))*k0*(b-a);tv=np.exp(-od-d/2);od+=d
            for ia in range(nA):
                for k in range(nS):
                    s=S[ia,k];one[e,ia,k]+=tv*ssa*d*np.exp(-tau*look(T,h,(s[0]*x+s[2]*z)/rr))
        for q in range(N):
            x=0.;y=0.;z=R0+.002;dx=ce;dy=0.;dz=se;W=1.
            for o in range(14):
                hit=False;esc=False
                while True:
                    r2=x*x+y*y+z*z;rr=np.sqrt(r2);h=rr-R0
                    # local majorant: density at lowest point ahead within a step
                    m=(x*dx+y*dy+z*dz)/rr;st=max(2.,h*.5)
                    hm=max(0.,h-(st*max(0.,-m)+.0) - .01);kk=k0*np.exp(-hm/H)
                    f=-np.log(1-np.random.random())/kk
                    step=min(f,st);disc=(rr*m)**2-r2+R0*R0
                    if m<0 and disc>0:
                        g=-rr*m-np.sqrt(disc)
                        if g<=step:x+=dx*g;y+=dy*g;z+=dz*g;hit=True;break
                    x+=dx*step;y+=dy*step;z+=dz*step
                    h=np.sqrt(x*x+y*y+z*z)-R0
                    if h>TOP:esc=True;break
                    if f<st and np.random.random()*kk<k0*np.exp(-h/H+NU*(1-np.exp(h/H))):break
                if esc:break
                rr=np.sqrt(x*x+y*y+z*z);ux,uy,uz=x/rr,y/rr,z/rr;h=max(0.,rr-R0)
                W*=alb if hit else ssa
                if o>0 or hit:
                    for ia in range(nA):
                        for k in range(nS):
                            s=S[ia,k];ms=s[0]*ux+s[1]*uy+s[2]*uz
                            if hit and ms<=0:continue
                            t=look(T,h,ms)
                            if t*tau>40:continue
                            if hit:ph=ms/np.pi
                            else:
                                c=dx*s[0]+dy*s[1]+dz*s[2];ph=PT[int(np.arccos(min(1.,max(-1.,c)))/np.pi*1800+.5)]
                            mul[e,ia,k]+=W*ph*np.exp(-tau*t)/N
                if hit:
                    c=np.sqrt(np.random.random());vx,vy,vz=ux,uy,uz;x*=1+1e-7;y*=1+1e-7;z*=1+1e-7
                else:
                    c=np.cos(INV[int(np.random.random()*NG)]);vx,vy,vz=dx,dy,dz
                sn=np.sqrt(max(0.,1-c*c));f=2*np.pi*np.random.random();a=sn*np.cos(f);b=sn*np.sin(f)
                if abs(vz)<.99:
                    g=np.sqrt(1-vz*vz);nx=c*vx+a*(-vy)/g+b*(vx*vz)/g;ny=c*vy+a*vx/g+b*(vy*vz)/g;nz=c*vz-b*g
                else:nx=a;ny=b;nz=c*np.sign(vz)
                dx,dy,dz=nx,ny,nz
                if W<.05:
                    if np.random.random()<.5:break
                    W*=2
    return one,mul
if __name__=='__main__':
    N=int(sys.argv[2]) if len(sys.argv)>2 else 2000;nb.set_num_threads(4);T=ttab();t0=time.time()
    a,b=np.radians(AZ),np.radians(ALT);S=np.stack([np.cos(a)[:,None]*np.cos(b),np.sin(a)[:,None]*np.cos(b),np.ones(16)[:,None]*np.sin(b)],-1)
    TAU=[.55,.85];O=np.zeros((2,3,32,16,27));M=O.copy()
    for i,t in enumerate(TAU):
        for c in range(3):O[i,c],M[i,c]=run(T,PT[c],INV[c],SSA[c],t*EXT[c],ALB[c],np.radians(EL),S,N,11+97*c+i)
        print('tau',t,round(time.time()-t0,1),'s',flush=True)
    # Monte Carlo noise: smooth along elevation and azimuth, more so in deep twilight where few paths arrive
    from scipy.ndimage import gaussian_filter as gf
    for k,al in enumerate(ALT):
        q=.6 if al>0 else .8+min(3.,-al*.16)
        for i in range(2):
            for c in range(3):
                X=M[i,c,:,:,k];X=np.concatenate([X[:,:0:-1],X],1);M[i,c,:,:,k]=np.exp(gf(np.log(gf(X,q)+1e-14),q*.7))[:,15:]
    am=np.array([look(T,.002,np.sin(x)) for x in np.radians(np.arange(-1,41,.5))])
    np.savez(sys.argv[1],one=O,mul=M,EL=EL,AZ=AZ,ALT=ALT,TAU=TAU,EXT=EXT,th=thd,P=P,am=am,amx=np.arange(-1,41,.5))
