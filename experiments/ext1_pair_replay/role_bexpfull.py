from .role_b1inverse import source,pv,io,t,np,nt,normalize,metric
from pathlib import Path
import os
@t.inference_mode()
def run():
    io.setup();t.set_num_threads(2);r,c=nt.cached();tag=Path(__file__).stem;B=tag=='role_bexpfull'
    q,g=c['q'].cuda(),c['g'].cuda();X,T=c['W' if B else 'N'].cuda()
    if B:m=pv.rebuild(*c['W']);base=pv.query(m,q,601,30.)
    def unit(x):return normalize(x,dim=1)
    def center(x):return unit(x-x.mean(1,True))
    L=100*(g@T.T);P=L.softmax(1);L=center(L);E=unit(P)
    y=t.from_numpy(r['g']);ys=y[r['s']];rows=[]
    for l in range(0,len(q),64):
        h=slice(l,l+64);v=q[h];a=source(m,v) if B else 100*(v@X.T)
        b=a.softmax(1).float();a=center(a.float());e=unit(b);o=[]
        scores=[a@L.T,e@L.T,a@E.T,e@E.T,b@P.T]
        if B:scores.append(base[h]@g.T)
        for u in scores:
            z=u.cpu();o.append(t.cat([metric.evaluate.batched_metrics(z,ys[h],y,i,j) for i,j in [(0,100),(200,200)]],1))
        rows.append(t.stack(o,1))
        if l%4096==0:print(l,flush=True)
    x=t.cat(rows).double();print(x.mean(0));s=t.zeros(25,x.size(1),4,dtype=t.double).index_add_(0,ys.long(),x)
    diff=abs(x[:,-1,:2].numpy()-r['BN'[int(not B)]][:,:2]);print(diff.max(0),diff.mean(0))
    np.savez_compressed(io.OUT/(tag+'.npz'),sums=s.numpy(),err=diff.max(0),mae=diff.mean(0),ev=io.sha(metric.evaluate.__file__),code=io.sha(__file__),base=io.sha(io.OUT/'native_support.npz'),dev=os.environ['CUDA_VISIBLE_DEVICES'],gpu=t.cuda.get_device_name())
if __name__=='__main__':run()
