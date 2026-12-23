# page data: terrain, probability levels, second-source recordings
import json,base64,pickle,numpy as np,os
from PIL import Image
code=open('loc2.py').read().split("    def pick(s):")[0]; exec(code+"\n    out.append((q,o,k,f,w,on,st))\n")
o=out[1][1]; k=out[1][2]; f=bz2(o); L=pickle.load(open('scan/loc_.5.pkl','rb'))[0]; p=L[1]['p']; w=1/(f[:,:,80:9*sr]**2).mean((1,2)); s=(f*w[:,None,None]).sum(0)/w.sum(); v=np.linalg.eigh(np.cov(s[1:,p:p+8*sr]))[1][:,-1]
a=p-int(2.5*sr); Z=np.pad(np.einsum('nct,c->nt',f[:,1:],v),((0,0),(0,1440)))[:,a:a+1440].reshape(len(f),720,2).mean(2); Z=(Z/np.abs(Z).max(1,keepdims=True)*127).round().astype('i1'); i=np.argsort(k); Z=Z[i];k=k[i]; print('B waves',Z.shape,'window start idx',a)
P=pickle.load(open('scan/post.pkl','rb'))
def lev(H): f=np.sort(H.ravel())[::-1]; c=np.cumsum(f)/f.sum(); g=np.interp(-H.ravel(),-f,c).reshape(H.shape); return (255*(1-g)).round().astype('u1')[::-1]
z=np.load('img/demrel.npy'); d=np.array(Image.fromarray(z.astype('f4')).resize((211,211),Image.BOX)); b=lambda x:base64.b64encode(x.tobytes()).decode()
D=dict(n=140,main=b(lev(P['main']['H'])),B=b(lev(P['B']['H'])),dem=b(np.clip(d*100,-32000,32000).astype('<i2')),dn=211,d=[P['main']['d'],P['B']['d']],az=[(P['main']['ax']+180)%360,(P['B']['ax']+180)%360],p=[1-P['main']['p'],1-P['B']['p']],wb=b(Z),kb=[round(float(x),4) for x in k])
f_='/Users/artemii/Documents/fastscan/viz/data/dusk_source.js'; t=open(f_).read().strip(); C=json.loads(t[len('window.CRACK='):].rstrip(';')); C['site']=D; open(f_,'w').write('window.CRACK='+json.dumps(C,separators=(',',':'))+';\n'); print({x:D[x] for x in('d','az','p')},len(json.dumps(C)),'B list same order',np.allclose([x[0] for x in C['loc']['b']],k,atol=.02))
