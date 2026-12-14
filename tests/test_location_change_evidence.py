import torch

from tf_sbir.location_change_evidence import assignment, penalty, controls


def test_channel_marginals_and_chain_rule_on_nonuniform_support():
    torch.manual_seed(42)
    x=torch.randn(3,13,dtype=torch.double)
    raw=torch.randn(3,5,13,dtype=torch.double)
    delta=torch.randn_like(raw)*.01
    words=torch.randn(11,13,dtype=torch.double)*.01
    channel,probs,mass=assignment(x,delta,raw,words)
    joint=mass*probs.sqrt()*torch.rand(3,1,11,dtype=torch.double)
    joint=joint/joint.sum((1,2),keepdim=True)
    p=joint.sum(1)
    torch.testing.assert_close(channel*p[:,None],joint)
    y=torch.randn(7,11,dtype=torch.double).softmax(1)
    for _,c in controls(channel):
        base=c*p[:,None]
        updated=base[:,None]*y[None,:,None]
        updated=updated/updated.sum((2,3),keepdim=True)
        first=base.sum(2)[:,None]
        after=updated.sum(3)
        divergence=(first*(first.log()-after.log())).sum(2)
        actual=penalty(p,y,c)
        torch.testing.assert_close(actual,divergence)
        budget=(p@y.T).log()-p@y.log().T
        assert (actual>=-1e-12).all() and (actual<=budget+1e-12).all()
        assert torch.allclose(actual[:1],penalty(p[:1],y,c[:1]))


def test_endpoints_are_identity_and_noisy_channel():
    torch.manual_seed(43)
    p=torch.randn(4,9,dtype=torch.double).softmax(1)
    y=torch.randn(6,9,dtype=torch.double).softmax(1)
    eye=torch.eye(9,dtype=torch.double)[None].expand(4,-1,-1)
    constant=torch.full_like(eye,1/9)
    torch.testing.assert_close(penalty(p,y,eye),(p@y.T).log()-p@y.log().T)
    torch.testing.assert_close(penalty(p,y,constant),torch.zeros(4,6,dtype=torch.double))
