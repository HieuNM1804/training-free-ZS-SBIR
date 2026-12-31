from without_fp31 import *
from strokegrid_geom import Geometry,views

class Grid(Readouts):
    def __init__(self,m):
        super().__init__(m);self.geom=Geometry('cuda')
    def one(self,rgb):
        if rgb.shape!=(224,224,3) or rgb.dtype!=t.uint8:raise ValueError('single RGB sketch')
        a,v=self.read(self.stem(views(rgb)))
        f=self.message(self.pool(a,v));p=self.message(v)
        ids,info=self.geom.measure(rgb,f,p)
        return t.cat([f[:1],unit(f.mean(0,True)),p[0,ids]]),info

@t.inference_mode()
def run_grid():
    model=Grid(load());log('begin',t.cuda.get_device_name())
    for j in '12':
        _,g,gl,q,y=paths('sketchy_'+j);file=Path('photo'+j+'.npy')
        assert hashlib.sha256(file.read_bytes()).hexdigest() in Path('gallery_fp.log').read_text()
        G=t.from_numpy(np.load(file)).cuda();assert G.shape==(512,len(g))
        cut=len(g) if j=='1' else 200; k=100 if j=='1' else 200
        rank=t.arange(1,cut+1,device='cuda');L=gl.cuda();Y=y.cuda();h=hashlib.sha256()
        n=0;rows=[];extras=[];errors=[]
        for vec,info in query_stream(model,q,h):
            stop=n+len(vec);s=vec@G
            scores=((s+1)*.5).clamp(t.finfo(t.float32).eps,1.)
            ix=scores.argsort(dim=-1,descending=True,stable=True)[:,:,:cut]
            hit=L[ix].eq(Y[n:stop,None,None]).float();cnt=hit.cumsum(2)
            ap=(hit*cnt/rank).sum(2)*100/cnt[:,:,-1].clamp_min(1)
            rows.append(t.stack([ap,cnt[:,:,k-1]*(100/k)],2).cpu());extras.append(info.cpu())
            if n%2048==0:
                check=t.cat(list(metrics.metric_batches(zip(s[0].cpu(),y[n].repeat(14)),gl,0 if j=='1' else cut,k,1)))*100
                errors.append((check-rows[-1][0]).abs().max().item());log('progress',j,stop,errors[-1])
            n=stop
        v=t.cat(rows).numpy();x=t.cat(extras).numpy();means=v[:,:2,0].mean(0,dtype=float)
        assert n==len(y) and np.isfinite(v).all() and np.isfinite(x).all()
        log('check',j,h.hexdigest(),means,max(errors))
        assert np.max(abs(means-[(69.159,70.506),(64.692,66.202)][int(j)-1]))<.01
        dest=Path('strokegrid_'+j+'.npz')
        np.savez_compressed(dest,ap=v[:,:,0],precision=v[:,:,1],y=y.numpy(),x=x,rgb=h.hexdigest(),kd=errors)
        log('saved',j,hashlib.sha256(dest.read_bytes()).hexdigest())
    log('DONE strokegrid')
if __name__=='__main__':run_grid()
