import rasterio,numpy as np,sys
from rasterio.windows import from_bounds,Window
from rasterio.warp import transform
from rasterio.enums import Resampling
from rasterio.env import Env
from PIL import Image
LA,LO=4.5024,135.6234; Rm=3396190.; M=Rm*np.pi/180
B='https://astrogeo-ard.s3-us-west-2.amazonaws.com/mars/mro/'
P='ctx/controlled/usgs/N13_067632_1860_XI_06N224W__N15_068239_1823_XN_02N224W/N13_067632_1860_XI_06N224W__N15_068239_1823_XN_02N224W'
def grab(url,half,px,out):
    with Env(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR',GDAL_HTTP_TIMEOUT='40'):
        with rasterio.open(url) as d:
            c=rasterio.crs.CRS.from_proj4(f'+proj=longlat +R={Rm} +no_defs')
            print(out,d.width,d.height,d.res,d.dtypes,d.crs.to_string()[:160],d.nodata,d.overviews(1))
            dx=half/(M*np.cos(np.radians(LA)));dy=half/M; xs,ys=transform(c,d.crs,[LO-dx,LO+dx],[LA-dy,LA+dy]); w=from_bounds(xs[0],ys[0],xs[1],ys[1],d.transform)
            a=d.read(1,window=w,out_shape=(px,px),boundless=False if (w.col_off>=0 and w.row_off>=0) else True,resampling=Resampling.average,masked=True); print('  window',w,'valid %.3f'%(1-np.ma.getmaskarray(a).mean()),'range',a.min(),a.max())
            np.save('img/'+out+'.npy',a.filled(np.nan).astype('f4') if a.dtype.kind=='f' else a.filled(0).astype('f4')); return a
def png(a,out):
    v=np.ma.masked_invalid(a); lo,hi=np.percentile(v.compressed(),[.5,99.5]); Image.fromarray((np.clip((v.filled(lo)-lo)/(hi-lo),0,1)*255).astype('u1')).save('img/'+out)
if __name__=='__main__':
    j=sys.argv[1]
    if j=='ctx': png(grab(B+P+'-DRG.tif',7000,2300,'ctx'),'ctx.png')
    if j=='dem': png(grab(B+P+'-DEM.tif',7000,700,'dem'),'dem.png')
    if j=='hi':  png(grab(B+'hirise/uncontrolled/ESP_083945_1845_RED/ESP_083945_1845_RED.tif',2500,2500,'hi'),'hi.png')
