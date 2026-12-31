"""Cache single-query candidates on temporary Colab disk. No label or gallery in selection."""
from without_fp31 import *
import hashlib

class Candidates(Readouts):
    def one(self,rgb):
        if rgb.shape!=(224,224,3) or rgb.dtype!=t.uint8:raise ValueError('one sketch')
        x=self.stem(rgb[None]);z=self.L[11].ln_1(x[1:,0]);v=F.linear(z,self.wv)
        a=(self.bank@z.T).softmax(-1)[None];p=self.message(v);f=self.message(self.pool(a,v[None]))
        c=(p*f).sum(1);ix=c.argsort(descending=True,stable=True)[:12]
        return t.cat([f,p[ix]]),t.stack([ix.float(),c[ix],a[0].mean(0)[ix]])

@t.inference_mode()
def main():
 m=Candidates(load());log('device',t.cuda.get_device_name())
 for j in '12':
    _,g,gl,q,y=paths('sketchy_'+j);z=np.load('pair47_'+j+'.npz');h=hashlib.sha256()
    vec=[];fields=[]
    for v,b in query_stream(m,q,h):
        vec.append(v.cpu());fields.append(b.cpu())
        if len(vec)%120==0:log(j,len(vec)*32)
    v=t.cat(vec).numpy();ix,c,att=t.cat(fields).numpy().transpose(1,0,2);ix=ix.astype(int)
    assert h.hexdigest()==str(z['rgb']) and np.array_equal(y.numpy(),z['y'])
    assert abs(np.linalg.norm(v,axis=-1)-1).max()<1e-4 and np.max(abs(c-np.take_along_axis(z['cos'],ix,axis=1)))<1e-5
    orig=np.argsort(-z['cos'],axis=1,kind='stable')[:,:12]; log('mismatches',int((orig!=ix).sum()))
    assert np.max(abs(c-np.take_along_axis(z['cos'],orig,axis=1)))<1e-5
    fname=Path('selcache'+j+'.npz');np.savez(fname,v=v,idx=ix,c=c,att=att,gl=gl.numpy(),rgb=h.hexdigest())
    log('cached',j,v.shape,hashlib.sha256(fname.read_bytes()).hexdigest())
 log('DONE')
if __name__=='__main__':main()
