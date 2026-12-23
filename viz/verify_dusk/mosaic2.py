import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter,zoom,distance_transform_edt
fill=lambda a:(lambda bad:a[tuple(distance_transform_edt(bad,return_distances=False,return_indices=True))])(~np.isfinite(a)|(a<-9000))
raw=np.load('img/ctx2.npy');print('empty px',(~np.isfinite(raw)).sum());c=fill(raw);H=np.load('img/hi2.npy');O=H>0
C=zoom(np.clip(c,*np.percentile(c,[.5,99.5])),4,order=1); Cn=C-gaussian_filter(C,60); D=Cn
for nm in ('hiw','hi2'):
    H=np.load(f'img/{nm}.npy');O=H>0; d=np.clip(distance_transform_edt(O)/60,0,1); f=O.astype(float); lo=gaussian_filter(np.where(O,H,0),60)/np.maximum(gaussian_filter(f,60),1e-3); Hn=np.where(O,H-lo,0); Hn*=Cn[O].std()/Hn[O].std(); a,b=gaussian_filter(Hn,5)[O],gaussian_filter(Cn,5)[O]; print(nm,'agreement with CTX %.2f'%np.corrcoef(a,b)[0,1]); D=D*(1-d)+Hn*d
s=gaussian_filter(C,60); s=s.mean()+(s-s.mean())*.8; o=s+D; l,u=np.percentile(o,[.6,99.7]); im=Image.fromarray((np.clip((o-l)/(u-l),0,1)*255).astype('u1')); im.resize((2400,2400),Image.LANCZOS).save('img/insight_site.jpg',quality=80); im.resize((1000,1000)).save('img/mosaic_s.png')
z=np.load('img/dem2.npy');print('empty dem',(~np.isfinite(z)).sum());z=fill(z); z=z-z[345:355,345:355].mean(); np.save('img/demrel.npy',z); print('elev',np.percentile(z,[0,1,50,99,100]).round())
q=Image.new('L',(1500,500));[q.paste(Image.open(f'img/spot_{k}.jpg').resize((500,500)),(i*500,0)) for i,k in enumerate(('main','sw','ne'))];q.save('img/spots.png')
