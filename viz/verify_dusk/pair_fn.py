import numpy as np
from scipy import fft as F
def mx(a,b):
    # max 3C correlation within +-4 s, normalised on overlap
    m=a.shape[1];L=2*m; c=F.irfft((np.conj(F.rfft(a,L,axis=1))*F.rfft(b,L,axis=1)).sum(0),L)
    ea=np.r_[0,np.cumsum((a**2).sum(0))];eb=np.r_[0,np.cumsum((b**2).sum(0))]
    best=-1
    for g in range(-80,81):
        n=m-abs(g); e=(ea[m]-ea[m-n] if g<0 else ea[n])*(eb[n] if g<0 else eb[m]-eb[g]); best=max(best,c[g%L]/np.sqrt(e))
    return best
