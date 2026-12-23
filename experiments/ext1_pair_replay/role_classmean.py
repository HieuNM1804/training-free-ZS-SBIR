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
    m=ref.mean(0);other=(ref.sum(0)-ref)/24;leak=(ref-m)/24
    e=(other-m+leak).abs().max().item();assert e<1e-10
    rows=[]
    for label,offset in [('R',None),('global',m),('label',-leak),('other',other),('exclude',None)]:
        if label=='R':v=a
        elif label=='exclude':
            v=torch.empty_like(a)
            for k in range(0,len(y),128):
                sl=slice(k,k+128);v[sl]=a[sl]-(m+(ref[y[sl]]-src[j[sl]])/(25*99)).float()
        elif offset.ndim==1:v=a-offset.float()
        else:v=a-offset.float()[y]
        print(label,float(v.min()),float(v.max()),flush=True);assert v.abs().max()<=1
        rows.append(se.assess(v,label));del v
    np.savez_compressed(io.OUT/'role_classmean.npz',a=np.stack(rows),err=e,sec=io.sha(se.__file__),code=io.sha(__file__),pref=io.sha(pref.__file__),rad=io.sha(radial.__file__),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
