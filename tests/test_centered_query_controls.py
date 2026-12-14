import torch
from torch.nn import functional as F

from tf_sbir.centered_query_controls import KEYS, route


def test_all_factors_and_angular_controls_match_per_image_constraints():
    torch.manual_seed(42)
    mean = torch.randn(2,41,dtype=torch.float64)
    q = torch.randn(2,13,41,dtype=torch.float64)
    values,stats = route(q,mean,.4)
    assert stats[:,3:].max()<1e-12
    d = dict(zip(KEYS,values))
    x,y = q-mean[:,None]
    for k in KEYS[:8]:
        center = mean[int("center" in k or k=="query")]
        radius = y if "radius" in k or k=="query" else x
        direction = y if "direction" in k or k=="query" else x
        torch.testing.assert_close(d[k]-center,radius.norm(dim=1,keepdim=True)*F.normalize(direction))
    torch.testing.assert_close(d["fixed_ratio"],mean[1]+.4*x)
    u = F.normalize(x)
    v,t,r = [F.normalize(d[k]-mean[1]) for k in ("query","permuted","opposite")]
    torch.testing.assert_close((v+r)/2,(v*u).sum(1,keepdim=True)*u)
    for k in ("permuted","opposite"):
        z = d[k]-mean[1]
        torch.testing.assert_close(z.norm(dim=1),y.norm(dim=1))
        torch.testing.assert_close(F.cosine_similarity(z,x),F.cosine_similarity(y,x))
    torch.testing.assert_close((t*(v-r)).sum(1),torch.zeros_like(t[:,0]),atol=1e-12,rtol=0)


def test_identical_and_degenerate_are_explicit_and_independent():
    torch.manual_seed(42)
    mean = torch.randn(2,64)
    q = torch.randn(2,5,64)
    q[0,0],q[1,1]=mean[0],mean[1]
    q[1,2]=q[0,2]-mean[0]+mean[1]
    all_q,z = route(q,mean,.5)
    assert torch.isfinite(all_q).all()
    assert z[:,-1].tolist()==[1,1,0,0,0]
    for i in range(q.shape[1]):
        v,s = route(q[:,i:i+1],mean,.5)
        torch.testing.assert_close(all_q[:,i],v[:,0])
        torch.testing.assert_close(z[i],s[0])
