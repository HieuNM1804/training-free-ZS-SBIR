"""Check orientation algebra in a small ambient space before relying on the 512D audit."""

import torch
from torch.nn import functional as F

from tf_sbir import endpoint_joint_rotation as group
from tf_sbir import endpoint_rotation_average as method
from tf_sbir.spatial_axis_null import gaussian_second


def test_a_single_proper_rotation_for_all_patches():
    rng = torch.Generator().manual_seed(42)
    def noise(*size):
        return torch.randn(*size,generator=rng,dtype=torch.float64)
    axes = torch.linalg.qr(noise(11,2)).Q.T
    before,target = group.frames(axes,noise(2,3,11))
    identity = torch.eye(11,dtype=axes.dtype)
    rotation,moved = group.rotate(identity,axes,before,target,noise(11))
    torch.testing.assert_close(rotation@rotation.T,identity)
    torch.testing.assert_close(torch.linalg.det(rotation),identity[0,0])
    torch.testing.assert_close(moved,target)
    torch.testing.assert_close(before@rotation,target)
    torch.testing.assert_close(axes@rotation,axes)
    parts = noise(49,11)
    parts -= parts.mean(0)
    parts += (axes[1]-axes[0])/49
    after = parts@rotation
    torch.testing.assert_close(after.sum(0),parts.sum(0))
    torch.testing.assert_close(after@after.T,parts@parts.T)


def test_full_orbit_is_independent_of_conditioned_noun_weights():
    rng = torch.Generator().manual_seed(17)
    def noise(*size):
        return torch.randn(*size,generator=rng,dtype=torch.float64)
    axes = torch.linalg.qr(noise(9,2)).Q.T
    f = noise(3,9)
    f -= (f@axes.T)@axes
    root,rows = group.root_and_basis(f)
    torch.testing.assert_close(root@rows,f)
    target = group.frames(axes,noise(12000,3,9))
    words = noise(9,5)
    x = F.normalize(noise(1,3))
    empirical = (x@F.normalize((root@target)@words,dim=1)).square().mean(0)
    analytic = x@gaussian_second((f@f.T)[None],noise(1,3)*0)[0]@x.T
    torch.testing.assert_close(empirical,analytic.expand_as(empirical),atol=.01,rtol=0.)


def test_matched_residual_decomposes_and_is_pointwise():
    rng = torch.Generator().manual_seed(8)
    def noise(*size):
        return torch.randn(*size,generator=rng,dtype=torch.float64)
    q,y = noise(2,7).softmax(1),noise(3,7).softmax(1)
    b = torch.linalg.qr(noise(3,9,3)).Q
    profile = F.normalize(noise(3,3,7),dim=1)
    x = F.normalize(noise(2,9))
    sphere = torch.eye(3,dtype=b.dtype)[None].expand(3,-1,-1)/3
    out,_,err,t = method.scores(q,y,x,b,profile,sphere,torch.arange(7))
    assert err.max()<1e-10 and t>0
    torch.testing.assert_close(out["word"],1.5*out["residual"])
    torch.testing.assert_close(out["name_only"]+out["photo_residual"],out["residual"])
    torch.testing.assert_close(out["invariant"],torch.zeros_like(out["invariant"]))
    for i in range(2):
        for j in range(3):
            weights = q[i]*y[j]
            z = x[i]@b[j]
            expected = ((z@profile[j]).square()@weights)/weights.sum()
            torch.testing.assert_close(expected,out["raw_word"][i,j])


def test_two_three_way_matches_and_equal_source_weighting():
    from tf_sbir import endpoint_rotation_pairs as audit
    rng = torch.Generator().manual_seed(67)
    def noise(*size):
        return torch.randn(*size,generator=rng,dtype=torch.float64)
    idx = torch.tensor([0,0,1,1,1,2])
    w = audit.weights(idx)
    torch.testing.assert_close(w[0].sum(1),torch.ones(6,dtype=torch.float64))
    assert w[1][-1].sum()==0
    q,y = noise(6,7).softmax(1),noise(3,7).softmax(1)
    g = torch.linalg.qr(noise(3,11,3)).Q
    b = F.normalize(noise(3,3,7),dim=1)
    s = F.normalize(noise(6,11))
    results = audit.crossed(s,q,g,b,y,idx,w)
    def val(i,j,k):
        u = q[j]*y[idx[k]]
        t = s[i]@g[idx[k]]@b[idx[k]]
        return (t.square()@u)/u.sum()
    for panel,weight in zip(results,w,strict=True):
        for i in range(6):
            ref = torch.zeros(11,dtype=s.dtype)
            for j in range(6):
                if weight[i,j]==0:
                    continue
                a,c,d,e = [val(u,v,i) for u,v in ((i,i),(i,j),(j,i),(j,j))]
                f = (a-c-d+e)*.5
                u = (a-val(i,i,j))+(val(j,j,j)-e)
                v = (c-val(i,j,j))+(val(j,i,j)-d)
                row = torch.stack([a,c,d,e,a-c,a-d,f,audit.win(f),audit.win(u),audit.win(v),audit.win(a-c)])
                ref += weight[i,j]*row
            torch.testing.assert_close(ref,panel[i])
    table = noise(6,3)
    original = audit.paired(table,idx,w[0])
    shifted = audit.paired(table+noise(1,3)*100,idx,w[0])
    torch.testing.assert_close(original[:,2],shifted[:,2])
    torch.testing.assert_close(original[:,7],shifted[:,7])


def test_one_channel_at_a_time_preserves_the_original_diagonal():
    from tf_sbir import endpoint_sketch_exchange as diagnostic
    rng = torch.Generator().manual_seed(42)
    def noise(*size):
        return torch.randn(*size,generator=rng,dtype=torch.float64)
    labels = torch.tensor([0,0,0,1,1,1])
    origin = torch.tensor([1,1,2,3,4,5])
    rows = torch.tensor([0,3])
    w = diagnostic.panels(labels,origin,rows)
    s,p = F.normalize(noise(6,9)),noise(6,7).softmax(1)
    b = torch.linalg.qr(noise(2,9,3)).Q
    v,y = F.normalize(noise(2,3,7),dim=1),noise(2,7).softmax(1)
    eye = torch.eye(3,dtype=s.dtype)[None]/3
    z = diagnostic.exchanges(s,p,y,b,v,eye,torch.arange(7),rows,True)
    for i,k in enumerate(rows):
        for j in range(len(s)):
            for name,r,t in (("conditional",k,j),("detail",j,k)):
                mass = y[i]*p[t]
                power = (s[r]@b[i]@v[i]).square()
                torch.testing.assert_close(z[name][i,j],(power@mass)/mass.sum())
    torch.testing.assert_close(z["conditional"],z["shuffled"])
    torch.testing.assert_close(z["detail"],z["shuffled_detail"])
    torch.testing.assert_close(z["invariant"],z["energy"]/3)
    stat = diagnostic.summarize(z["conditional"],rows,w)
    torch.testing.assert_close(stat[0,1],z["conditional"][0,1])
    assert stat[1,1]==0 and stat[1,4]==0
    torch.testing.assert_close(stat[1,3],(z["conditional"][1,:2].mean()+z["conditional"][1,2])/2)
