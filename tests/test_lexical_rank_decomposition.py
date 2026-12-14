import torch

from tf_sbir import lexical_rank_decomposition as model


def test_log_overlap_is_linear_response_minus_competition_plus_kl():
    torch.manual_seed(37)
    q=torch.randn(7,11,dtype=torch.double).softmax(1)
    y=torch.randn(5,11,dtype=torch.double).softmax(1)
    a,b,c,w=model.split(q,y)
    assert model.verify(q,y,a,b,c,w).max()<1e-12
    product=q[:,None]*y[None]
    joint=product/product.sum(2,keepdim=True)
    kl=(q[:,None]*(q[:,None].log()-joint.log())).sum(2)
    torch.testing.assert_close(c,kl)
    torch.testing.assert_close((a+b).exp(),11*(q@y.log().T).exp())
    geom=torch.randn(7,5,dtype=torch.double)
    cases=dict(model.coalitions(geom,[a,b,c]))
    torch.testing.assert_close(cases[0],geom)
    torch.testing.assert_close(cases[7],11*geom*w)
    for score in cases.values():
        torch.testing.assert_close(geom.sign(),score.sign())


def test_point_or_uniform_queries():
    y=torch.tensor([[.1,.6,.3],[.8,.1,.1]],dtype=torch.double)
    q=torch.tensor([[0.,1.,0.],[1/3,1/3,1/3]],dtype=torch.double)
    a,b,c,_=model.split(q,y)
    torch.testing.assert_close(c[0],torch.zeros_like(c[0]))
    torch.testing.assert_close(a[1],torch.zeros_like(a[1]))
    torch.testing.assert_close(b[0],-c[1])
