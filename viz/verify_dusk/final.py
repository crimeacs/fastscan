import orb,sys
from orb import *
Q='N15_068239_1823_XN_02N224W__F18_042827_1842_XN_04N224W'; U=B+'ctx/controlled/usgs/'+Q+'/'+Q; HI=B+'hirise/uncontrolled/ESP_058005_1845_RED/ESP_058005_1845_RED.tif'
LA0,LO0=4.5024,135.6234
def at(e,n): orb.LA=LA0+n/M; orb.LO=LO0+e/(M*np.cos(np.radians(LA0)))
j=sys.argv[1]
if j=='dem': at(-278,-124); grab(U+'-DEM.tif',7000,700,'dem2')
if j=='ctx': at(-278,-124); grab(U+'-DRG.tif',7000,700,'ctx2')
if j=='hi': at(-258,-204); grab(HI,7000,2800,'hi2')
if j in('main','sw','ne'):
    az,d={'main':(311,3.5),'sw':(245,2.4),'ne':(65,2.4)}[j]; at(-258+d*1000*np.sin(np.radians(az)),-204+d*1000*np.cos(np.radians(az))); a=grab(HI,600,1000,'c_'+j); v=a.filled(0); l,u=np.percentile(v[v>0],[.3,99.7]); Image.fromarray((np.clip((v-l)/(u-l),0,1)*255).astype('u1')).save(f'img/spot_{j}.jpg',quality=82)
