# Does the site itself prefer an axis? Horizontal motion of distant marsquake codas, noise-subtracted
from ext import *
import re
t=open('/Users/artemii/.cache/fastscan/mars_insight/mqs_v14_full.xml').read(); Q=[]
for e in re.findall(r'<event .*?</event>',t,re.S):
    ty=re.search(r'(SUPER_HIGH|VERY_HIGH|HIGH|2\.4|LOW|WIDE|BROAD)[A-Z_]*',e.split('<origin')[0]+e[-1500:]); pk={}
    for p in re.findall(r'<pick .*?</pick>',e,re.S):
        h=re.search(r'<phaseHint>([^<]*)',p); v=re.search(r'<value>([^<]*)',p)
        if h and v: pk[h[1]]=U(v[1]).timestamp
    if ty and ty[1]!='SUPER_HIGH' and {'Pg','Sg'}<=set(pk): Q.append((ty[0],pk['Pg'],pk['Sg']))
B=((2,6),(3,7.8),(4,9))
def one(q):
    ty,p,s=q
    for a,b,f in rng:
        if a<=p-150 and s+200<b:
            x,ok=loadwin(f,p-150,s+200)
            if ok.mean()<.98: return None
            o=[]
            for lo,hi in B:
                y=filt(x,lo,hi); n=y[:,int(20*R):int(130*R)]; c=y[:,int((s-p+150)*R):int((s-p+210)*R)]; N=np.cov(n)[1:,1:]; Z=np.cov(c)[1:,1:]; o.append((np.trace(Z)/np.trace(N),Z-N,Z-N if 0 else N))
            return ty,o
def ax(C): l,v=np.linalg.eigh(C); p=v[:,-1]; return np.degrees(np.arctan2(p[1],p[0]))%180,l[1]/max(l[0],1e-30)
if __name__=='__main__':
    print('events',len(Q))
    with Pool(4) as p: X=[r for r in p.map(one,Q,chunksize=6) if r]
    r=np.random.default_rng(0)
    for k,b in enumerate(B):
        g=[o[k][1]/np.trace(o[k][1]) for _,o in X if o[k][0]>3]; 
        if len(g)<5: print(b,'too few',len(g)); continue
        g=np.array(g); a=np.array([ax(c)[0] for c in g]); m=ax(g.mean(0)); bs=[ax(g[r.integers(0,len(g),len(g))].mean(0))[0] for _ in range(300)]
        z=abs(np.exp(2j*np.radians(a)).mean()); print(b,'marsquakes',len(g),'mean coda axis %.0f (boot %.0f-%.0f) energy ratio %.2f, single-event concentration %.2f'%(m[0],*np.percentile(bs,[5,95]),m[1],z),'hist30',np.histogram(a,range(0,181,30))[0])
