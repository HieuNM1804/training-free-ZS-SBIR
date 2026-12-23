"""Photograph MLP effect attributed to common and specific query directions after scoring."""
from pathlib import Path
from .radial import io,torch,np,normalize
from . import native_ties as nt,role_normwrite as nw,role_secant as se,role_origin as origin

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3);r,c=nt.cached()
    ck=next(Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt'))
    assert io.sha(ck)==r['ck'];X,n,err=nw.extract(ck,io.paths()[1],c['g'])
    q=c['q'].cuda();isolated=origin.isolated()
    def scores(B):return torch.cat([(b@B.T).cpu() for b in q.split(64)])
    a,b=map(scores,X);rows=[se.assess(a/8,'before'),se.assess(b/8,'after')]
    s=torch.as_tensor(r['s'],device='cuda',dtype=torch.long);y=torch.as_tensor(r['g'],device='cuda',dtype=torch.long)[s]
    ids,j,cnt=s.unique(return_inverse=True,return_counts=True);assert len(ids)==2500
    m=q.new_zeros(25,q.size(1),dtype=torch.double).index_add_(0,y,q.double()/cnt[j,None])/100
    mean=(m.sum(0)-m)/24
    d=X[1].double()-X[0].double();base=mean@d.T;null=isolated@d.T
    def center(v):return normalize(v-v.mean(-1,keepdim=True),dim=-1)
    corr=(center(base)*center(null)).sum(1)
    for tag,u in [('other',base[y].float().cpu()),('isolated',null.float().cpu())]:
        assert u.abs().max()<3
        rows.extend([se.assess((a+u)/8,tag+' B'),se.assess((b-u)/8,tag+' C')]);del u
    np.savez_compressed(io.OUT/'role_sharedwrite.npz',a=np.stack(rows),corr=corr.cpu().numpy(),err=err,norm=mean.norm(dim=1).cpu().numpy(),code=io.sha(__file__),nw=io.sha(nw.__file__),sec=io.sha(se.__file__),origin=io.sha(origin.__file__),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
