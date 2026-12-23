import os,pickle
from ext import *
from datetime import datetime,timezone
d=pickle.load(open('scan/raw.pkl','rb')); T0=d['T']; sr=80
ev=[l.split('|') for l in open('/Users/artemii/.cache/fastscan/mars_insight/mqs_v14.txt')][1:]
O=np.array([datetime.fromisoformat(r[1][:19]).replace(tzinfo=timezone.utc).timestamp() for r in ev if 'SUPER' in r[-1]]); O=np.array([t for t in O if np.abs(T0-t).min()>120]); O=O[::max(1,len(O)//320)]
def ax(C): l,v=np.linalg.eigh(C[1:,1:]); p=v[:,-1]; return np.degrees(np.arctan2(p[1],p[0]))%180, 1-l[0]/l[1]
def one(t):
    for a,b,f in rng:
        if a<=t<b:
            x,ok=loadwin(f,t-60,t+60)
            if not ok[300:2100].all(): return None
            r=[]
            for lo,hi in ((2,4),(3,6),(4,9)):
                y=filt(x,lo,hi); e=np.convolve((y**2).sum(0),np.ones(100),'same'); e[:300]=0;e[-300:]=0; i=e.argmax(); r.append((ax(np.cov(y[:,i-50:i+50])),ax(np.cov(y[:,300:700])) if i>800 else (np.nan,np.nan)))
            return r
def circ(a,w=None):
    a=np.radians(2*np.array(a)); z=np.exp(1j*a).mean(); return np.degrees(np.angle(z))/2%180,abs(z)
if __name__=='__main__':
    with Pool(4) as p: A=[r for r in p.map(one,O,chunksize=8) if r]; B=[r for r in p.map(one,T0[::4],chunksize=4) if r]
    for nm,Q in (('other thermal events',A),('our source',B)):
        for b,bn in enumerate(('2-4','3-6','4-9')):
            s=[q[b][0][0] for q in Q]; n=[q[b][1][0] for q in Q if q[b][1][0]==q[b][1][0]]
            print(nm,bn,'n',len(s),'loud axis %.0f (concentration %.2f)'%circ(s),'hist by 30deg',np.histogram(s,range(0,181,30))[0],'| ambient noise axis %.0f (conc %.2f)'%circ(n))
