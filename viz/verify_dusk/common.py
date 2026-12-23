import numpy as np, obspy, glob, json, csv
from scipy import signal
from scipy.ndimage import binary_dilation
R=20.0
FILES=sorted(glob.glob('/Users/artemii/.cache/fastscan/mars_insight/mseed/*.mseed'))
BANDS={'deep_mantle':(.25,1.45,30.),'crust_resonance':(1.45,3.45,12.5),'upper_crust':(3.2,7.8,9.75),'impulsive_short':(1.6,8.2,6.)}
az=np.radians([135.1,15,255]);dip=np.radians([-29.4,-29.2,-29.7])
A=np.c_[-np.sin(dip),np.cos(dip)*np.cos(az),np.cos(dip)*np.sin(az)]
INV=np.linalg.inv(A).astype('f4')
def load(f):
    s=obspy.read(f); t0=min(t.stats.starttime.timestamp for t in s); t1=max(t.stats.endtime.timestamp for t in s)
    n=int(round((t1-t0)*R))+1; x=np.zeros((3,n),'f4'); ok=np.zeros((3,n),bool)
    for t in s:
        k='UVW'.index(t.stats.channel[-1]); i=int(round((t.stats.starttime.timestamp-t0)*R)); d=t.data[:n-i]
        x[k,i:i+len(d)]=d; ok[k,i:i+len(d)]=True
    good=ok.all(0)
    # bridge gaps linearly so the filter sees no steps
    e=np.flatnonzero(np.diff(np.r_[0,(~good).astype('i1'),0]))
    for a,b in e.reshape(-1,2):
        l=x[:,a-1] if a>0 else x[:,b] if b<n else 0*x[:,0]
        r=x[:,b] if b<n else l
        x[:,a:b]=l[:,None]+(r-l)[:,None]*np.linspace(0,1,b-a,dtype='f4')
    # quarantine edges of gaps
    bad=np.zeros(n,bool)
    for a,b in e.reshape(-1,2): bad[max(0,a-100):b+100]=True
    return t0,INV@x,~bad
def filt(x,lo,hi):
    out=np.empty_like(x)
    sos=signal.butter(2,[lo,hi],'band',fs=R,output='sos')
    secs=[sos]
    for f in range(1,9):
        if lo-.2<=f<=hi+.2:
            b,a=signal.iirnotch(f,f/0.1,fs=R); secs.append(signal.tf2sos(b,a))
    sos=np.vstack(secs)
    for c in range(3):
        out[c]=signal.sosfiltfilt(sos,x[c].astype('f8')-x[c].mean(dtype='f8')).astype('f4')
    return out
