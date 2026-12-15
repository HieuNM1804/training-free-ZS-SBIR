"""Synthetic checks for conditional collision and the overlap-balanced panel."""

import torch

from tf_sbir.conditional_noun_concentration import MATCH, measures, paired_neighbours


def test_conditional_collision_and_complement():
    rng = torch.Generator().manual_seed(42)
    def rand(*shape):
        return torch.randn(*shape,dtype=torch.float64,generator=rng)
    p = rand(4,8).softmax(1)
    y = rand(3,8).softmax(1)
    z = measures(p,y,rand(4,3))
    w = p[:,None]*y[None]
    prob = w/w.sum(-1,keepdim=True)
    explicit = (prob[:,:,None,:]*prob[:,:,:,None]).diagonal(dim1=2,dim2=3).sum(2)
    torch.testing.assert_close(z["concentration"],explicit)
    torch.testing.assert_close(z["replicate"]+z["diffuse"],z["own"])
    torch.testing.assert_close(z["relative"]*z["photo"],explicit)


def test_log_brackets_and_support():
    scores = torch.tensor([[0.,1.,2.,3.,4.],[5.,1.,2.,3.,4.]],dtype=torch.float64)
    z = {k:(scores*.3).exp() for k in MATCH}
    z["w"] = scores.exp()
    q = torch.tensor([0,1])
    g = torch.tensor([0,1,0,1,0])
    t = paired_neighbours(z,q,g)
    torch.testing.assert_close(t[0,:,0],torch.ones(4,dtype=t.dtype))
    torch.testing.assert_close(t[0,:,1],torch.full((4,),1/3,dtype=t.dtype))
    torch.testing.assert_close(t[0,:,2],torch.full((4,),2.,dtype=t.dtype))
    assert t[0,:,3].max()<0 and t[0,:3,4].abs().max()<1e-10
    assert (t[:,:,6]==1).all() and (t[:,:,7]==0).all()
    excluded = (torch.arange(5)==2)[None]
    t = paired_neighbours(z,q,g,excluded)
    assert not t[0].any()


def test_stable_equal_bracket():
    w = torch.tensor([[1.,3.,3.,4.]],dtype=torch.float64)
    z = {k:w for k in (*MATCH,"w")}
    v = paired_neighbours(z,torch.tensor([1]),torch.tensor([0,1,0,0]))
    assert (v[:,:,5]==.5).all()
    assert (v[:,:,6]==1).all()
    assert (v[:,:,7]==.5).all()


def test_preserved_mass_clipping_and_permutation():
    from tf_sbir.retained_name_mass import table
    rng = torch.Generator().manual_seed(13)
    p = torch.randn(3,7,dtype=torch.float64,generator=rng).softmax(1)
    y = torch.randn(4,7,dtype=torch.float64,generator=rng).softmax(1)
    g = torch.ones(3,4,dtype=p.dtype)
    z,err,d = table(p,y,g,torch.arange(7))
    assert err.max()<1e-12
    w = p@y.T
    expected = (y[None]*torch.minimum(p[:,None],w[:,:,None])).sum(2)
    torch.testing.assert_close(expected,z["retained"])
    torch.testing.assert_close(z["retained"],z["scrambled"])
    torch.testing.assert_close(z["retained"]+z["moved"],w)
    torch.testing.assert_close(d[:,:,1]+d[:,:,5],torch.ones_like(w))
    assert (z["retained"]<=z["spectrum"]+1e-12).all()


def test_preserved_mass_at_constant_likelihood_or_certain_prior():
    from tf_sbir.retained_name_mass import table
    p = torch.tensor([[.25,.25,.25,.25],[.1,.1,.5,.3]],dtype=torch.float64)
    y = torch.tensor([[.1,.1,.2,.6],[.0,.0,.0,1.]],dtype=torch.float64)
    g = torch.tensor([[1.,-.2],[1.,-.4]],dtype=torch.float64)
    z,_,_ = table(p,y,g,torch.arange(4))
    torch.testing.assert_close(z["own"][0],z["retained"][0])
    torch.testing.assert_close(z["own"][:,1],z["retained"][:,1])


def test_reciprocal_mean_and_additive_bias():
    from tf_sbir import reciprocal_word_decomposition as paired
    idx = torch.tensor([0,0,1,1,1,2,3])
    labels = torch.tensor([0,0,0,0,0,1,1])
    count = torch.bincount(idx)[idx]
    pos = torch.arange(len(idx))
    rng = torch.Generator().manual_seed(42)
    table = torch.randn(len(idx),4,dtype=torch.float64,generator=rng)
    masks = paired.opponent(pos,labels,idx,count)
    x = paired.measure(table,pos,idx,*masks)
    y = paired.measure(table+torch.tensor([[.3,.7,1.,8.]],dtype=table.dtype),pos,idx,*masks)
    def avg(v):
        return (v/count[:,None]).sum(0)/4
    torch.testing.assert_close(avg(x[:,:,3]),avg(x[:,:,4]))
    torch.testing.assert_close(x[:,:,2],y[:,:,2])
    torch.testing.assert_close(x[:,:,1],y[:,:,1])
    torch.testing.assert_close(x[:,:,7],y[:,:,7])
    torch.testing.assert_close(x[:,:,9]-x[:,:,10],x[:,:,1]-x[:,:,0])
    assert (x[:,:,0]!=y[:,:,0]).any()


def test_top_window_interpolation_and_sign_identities():
    from tf_sbir import prior_collision_change as signed
    base = torch.tensor([[1.,2.,4.,8.,16.]],dtype=torch.float64)
    cy = torch.tensor([[.2,.8,.5,.8,.5]],dtype=base.dtype)
    c = torch.full_like(cy,.5)
    z = dict(own=base,photo=cy,concentration=c,relative=c/cy,geometry=base)
    scores = signed.interventions(z)
    torch.testing.assert_close(scores["release"]+scores["concentrate"],2*base)
    torch.testing.assert_close(scores["release"],scores["no_shift"]+scores["photo_average"])
    panel = signed.matched(scores,z,torch.tensor([0]),torch.tensor([1,0,1,0,1]),2)
    assert panel[0,0,0]==2 and panel[0,1,0]==panel[0,2,0]==1
    torch.testing.assert_close(panel[0,1,3],torch.tensor(.3,dtype=base.dtype))
    torch.testing.assert_close(panel[0,2,3],torch.tensor(.45,dtype=base.dtype))
    assert panel[0,0,8]==1


def test_ap_prefix_exact_all_and_cutoff_with_zero_hits_and_ties():
    from tf_sbir import prior_collision_change as signed, collision_prefix as audit
    q = torch.tensor([0,1,0])
    g = torch.tensor([0,1,0,1,0,1])
    def scores(rows):
        return torch.tensor(rows,dtype=torch.float64)/10
    u = scores([[3,1,1,4,5,7],[7,1,7,2,7,2],[1,2,3,4,5,6]])
    v = scores([[4,7,1,7,1,7],[1,9,2,9,1,8],[6,5,4,3,2,1]])
    def direct(x,k):
        idx = (((x.float()+1)*.5).clamp(min=torch.finfo(torch.float32).eps,max=1)).topk(k,1).indices
        hit = (g[idx]==q[:,None]).double()
        ap = (hit*hit.cumsum(1)/torch.arange(1,k+1)).sum(1)/hit.sum(1).clamp_min(1)
        return ap,hit.mean(1)
    for before,after in ((u,v),(v,u),(u,u)):
        z = dict(own=before,photo=before,concentration=before,relative=before,geometry=before)
        bracket = signed.matched(signed.interventions(z),z,q,g,3)
        for cut in (None,3):
            x,groups = audit.audit(before,after,q,g,3,cut,bracket)
            k = cut or len(g)
            torch.testing.assert_close(x[:,0],direct(before,k)[0])
            torch.testing.assert_close(x[:,1],direct(after,k)[0])
            torch.testing.assert_close(x[:,10],direct(after,3)[1]-direct(before,3)[1])
            torch.testing.assert_close(x[:,11],x[:,2:6].sum(1))
            torch.testing.assert_close(x[:,:6],groups[:,:,:6].sum(1))
            torch.testing.assert_close(groups[:,:,6].sum(1),torch.full_like(x[:,0],3))
            if cut:
                assert not x[:,3].any()
            else:
                assert not x[:,4:6].any()
