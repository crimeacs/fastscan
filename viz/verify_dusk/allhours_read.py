import numpy as np
S0=1543209050.;SOL=88775.244;d=np.load('scan/allhours.npz');H,E=d['H'],d['E'];s=(H[:,1]-S0)/SOL;h=s%1*24
es=(E[:,0]-S0)/SOL;eh=es%1*24;SEAS={0:[(180,392),(850,1062)],1:[(355,497),(1023,1165)]}
for q,n in((0,'MAIN'),(1,'GREEN')):
    f=H[:,0]==q;r=H[:,0]==q+2;print(n,'reversed max',H[r,2].max(initial=.42).round(3));thr=max(.55 if q==0 else .5,H[r,2].max(initial=.42)+.02)
    g=f&(H[:,2]>thr);inS=np.zeros(len(s),bool);iE=np.zeros(len(es),bool)
    for a,b in SEAS[q]:inS|=(s>a)&(s<b);iE|=(es>a)&(es<b)
    print(' threshold',round(thr,2),'hits',g.sum(),'in season',(g&inS).sum(),'sols',len(set(s[g].astype(int))))
    top=np.sort(H[g,2])[::-1][:20].round(2);print(' top',top)
    # audibility: signal energy A (median of detections, noise removed), needs cc>=thr
    c0=np.quantile(H[g,2],.9);en=H[g&inS,3];A=np.median(en*H[g&inS,2])/c0
    nmax=A*np.sqrt(max(1e-9,(c0/thr)**2-1));ok=E[:,1][iE];hh=eh[iE];hist=np.histogram(h[g&inS],np.arange(25))[0]
    print(' hour: detections | % of time a typical event would be heard')
    for k in range(24):
        z=ok[(hh>=k)&(hh<k+1)];z=z[np.isfinite(z)];print(f'  {k:02d} {hist[k]:4d} {100*np.mean(z<nmax) if len(z) else -1:5.0f}%  hours recorded {len(z)/120:6.0f}')
# where was the Sun at each strict green hit?
import subprocess,json
f=(H[:,0]==1)
for t in(.45,.5,.55,.6):
    g=f&(H[:,2]>t);print('green >',t,g.sum(),'hours',np.histogram(h[g],np.arange(25))[0].tolist())
np.savetxt('scan/green_sols.txt',s[f&(H[:,2]>.5)])
