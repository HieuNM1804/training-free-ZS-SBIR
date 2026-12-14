import torch

from tf_sbir.head_map_sharing import maps,describe


def test_map_recombination_is_exact_and_preserves_own_keys():
    torch.manual_seed(42)
    logits = torch.randn(2,5,4,10,dtype=torch.float64)
    a,c,r = maps(logits)
    x = a.reshape(2,8,5,4,9)
    torch.testing.assert_close(x[:,0],logits.softmax(-1)[...,1:])
    torch.testing.assert_close(x[:,1],logits[...,1:].softmax(-1))
    torch.testing.assert_close(x[:,2],logits[...,1:].mean(-2,keepdim=True).softmax(-1).expand_as(x[:,2]))
    torch.testing.assert_close(r.mean(-2),torch.zeros_like(c))
    torch.testing.assert_close(x[:,5],(c.unsqueeze(-2)+r.flip(0)).softmax(-1))
    torch.testing.assert_close(x[:,7].sum(-1),x[:,0].sum(-1))
    t = logits[...,1:]-logits[...,1:].mean(-1,keepdim=True)
    torch.testing.assert_close(t.square().sum(-1).mean(-1),
                               c.square().sum(-1)+r.square().sum(-1).mean(-1))
    torch.testing.assert_close(maps(logits[:,:1])[0],a[:,:1])


def test_shifted_logits_preserve_all_maps_and_analytic_pairwise_cosine():
    torch.manual_seed(42)
    logits = torch.randn(2,5,4,10,dtype=torch.float64)
    a,c,r = maps(logits)
    torch.testing.assert_close(maps(logits+torch.randn_like(logits[...,:1]))[0],a)
    stats = describe(c,r,torch.randn(10,5,32),torch.randn(5,4,10,8),torch.randn(5,4,9,8))
    z = torch.nn.functional.normalize(r+c.unsqueeze(-2),dim=-1)
    gram = z @ z.transpose(-1,-2)
    torch.testing.assert_close(stats[:,:,5].T,gram[:,:,~torch.eye(4,dtype=torch.bool)].mean(-1))
