import sys,numpy as np
from PIL import Image,ImageDraw
z=np.load(sys.argv[1]);O,M,EL,AZ,ALT,TAU,th,P=[z[k] for k in('one','mul','EL','AZ','ALT','TAU','th','P')]
def tab(X,alt,tau):
    u=np.clip((tau-TAU[0])/(TAU[1]-TAU[0]),0,1);L=np.log(np.maximum(X,1e-12));L=L[0]*(1-u)+L[1]*u
    k=np.clip(np.searchsorted(ALT,alt)-1,0,25);f=np.clip((alt-ALT[k])/(ALT[k+1]-ALT[k]),0,1);return np.exp(L[...,k]*(1-f)+L[...,k+1]*f)
def sky(el,az,alt,tau):
    i=np.sqrt(np.clip(el,0,90)/90)*31;j=(np.abs(az)/180)**(1/1.6)*15;a=np.minimum(i.astype(int),30);b=np.minimum(j.astype(int),14);u=i-a;v=j-b
    def bi(T):return T[:,a,b]*(1-u)*(1-v)+T[:,a+1,b]*u*(1-v)+T[:,a,b+1]*(1-u)*v+T[:,a+1,b+1]*u*v
    c=np.sin(np.radians(el))*np.sin(np.radians(alt))+np.cos(np.radians(el))*np.cos(np.radians(alt))*np.cos(np.radians(az));g=np.degrees(np.arccos(np.clip(c,-1,1)))
    ph=np.array([np.interp(g,th,p) for p in P]);return bi(tab(O,alt,tau))*ph+bi(tab(M,alt,tau)),g
def img(alt,tau,w=520,h=300,fov=44):
    f=h/2/np.tan(np.radians(fov/2));X,Y=np.meshgrid((np.arange(w)-w/2)/f,(h*.72-np.arange(h))/f);el=np.degrees(np.arctan2(Y,np.sqrt(1+X*X)));az=np.degrees(np.arctan(X))
    L,g=sky(np.maximum(el,0),az,alt,tau);am=np.interp(alt,z['amx'],z['am']) if alt>-.5 else 99
    T=np.exp(-tau*z['EXT']*am);Ls=T/6.0e-5*2
    L=np.where(g<.175,L+Ls[:,None,None],L);sk=L[:,el>0];ref=np.median(sk[1])
    x=L*(.42/ref);x[:,el<0]*=.02;x=x*(1+x/9)/(1+x);s=np.where(x<.0031,12.9*x,1.055*np.maximum(x,1e-9)**(1/2.4)-.055)
    return (np.clip(s,0,1)*255).astype('u1').transpose(1,2,0),ref,T
if __name__=='__main__':
    R=[]
    for alt,tau in[(.6,.72),(3,.68),(6,.68),(12,.62),(30,.62),(-4,.62),(-10,.62),(-16,.7)]:
        a,ref,T=img(alt,tau);im=Image.fromarray(a);ImageDraw.Draw(im).text((8,8),f'Sun {alt} tau {tau} med L {ref:.2e} T {T.round(5)}',fill='white');R.append(np.array(im))
    Image.fromarray(np.vstack([np.hstack(R[i:i+2]) for i in(0,2,4,6)])).save(sys.argv[2])
