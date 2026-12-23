"""Label-based decomposition after frozen R retrieval. Never an inference method."""
from .radial import io,torch,np
from . import role_secant as se,role_preference as pref,radial

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3)
    a=torch.cat([x.cpu() for x in pref.radial_scores()]);assert a.shape==(14179,17100)
    _,g,s=io.labels();y=g[s].long();ids,j,n=s.unique(return_inverse=True,return_counts=True)
    assert len(ids)==2500 and (torch.bincount(g[ids])==100).all()
    ref=torch.zeros(25,len(g),dtype=torch.double);src=torch.zeros(2500,len(g),dtype=torch.double)
    for i in range(0,len(y),128):
        sl=slice(i,i+128);v=a[sl].double()/n[j[sl],None]
        ref.index_add_(0,y[sl],v/100);src.index_add_(0,j[sl],v)
    m=ref.mean(0);idx=g.long();counts=torch.bincount(idx)
    b=(m.new_zeros(25).index_add_(0,idx,m)/counts)[idx];w=m-b
    err=(m.new_zeros(25).index_add_(0,idx,w)/counts).abs().max().item();assert err<1e-10
    rows=[]
    for tag,x in [('R',torch.zeros_like(m)),('class',b),('item',w),('global',m)]:
        v=a-x.float();assert v.abs().max()<=1;rows.append(se.assess(v,tag));del v
    np.savez_compressed(io.OUT/'role_partition.npz',a=np.stack(rows),err=err,frac=(w.square().sum()/(m-m.mean()).square().sum()).item(),code=io.sha(__file__),pref=io.sha(pref.__file__),sec=io.sha(se.__file__),rad=io.sha(radial.__file__),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
