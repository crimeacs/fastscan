import orb,sys
from orb import *
W=B+'hirise/uncontrolled/ESP_039135_1845_RED/ESP_039135_1845_RED.tif'; LA0,LO0=4.5024,135.6234; e0,n0=np.load('img/west_off.npy'); j=sys.argv[1]
def at(e,n): orb.LA=LA0+n/M; orb.LO=LO0+e/(M*np.cos(np.radians(LA0)))
if j=='all': at(e0,n0); orb.grab(W,7000,2800,'hiw')
else:
    az,d={'main':(311,3.5),'sw':(245,2.4)}[j]; at(e0+d*1000*np.sin(np.radians(az)),n0+d*1000*np.cos(np.radians(az))); a=orb.grab(W,600,1000,'c_'+j); v=a.filled(0); l,u=np.percentile(v[v>0],[.3,99.7]); Image.fromarray((np.clip((v-l)/(u-l),0,1)*255).astype('u1')).save(f'img/spot_{j}.jpg',quality=82)
