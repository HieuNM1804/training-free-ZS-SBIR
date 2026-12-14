from itertools import permutations

import torch

from tf_sbir.word_layout_evidence import alignment, conditional, read
from tf_sbir.lexical_score_attribution import decompose, mix
from tf_sbir.patch_relation_geometry import PatchRelations
from tf_sbir.relation_origin import scalar_code


def test_word_alignment_reproduces_explicit_edge_map():
    torch.manual_seed(42)
    grid=PatchRelations(side=4)
    parts=torch.randn(4,16,8,dtype=torch.double)
    words=torch.randn(13,8,dtype=torch.double)
    x=read(parts,words)
    target=scalar_code(torch.randn(4,16),grid).double()
    direct=torch.stack([(scalar_code(f,grid)*target).sum(1) for f in x.unbind(1)],1)
    score=alignment(x,target[:,None],grid).squeeze(2)
    torch.testing.assert_close(score,direct,atol=1e-7,rtol=0)
    torch.testing.assert_close(alignment(-3*x+5,target[:,None],grid).squeeze(2),score)
    torch.testing.assert_close(x,read(parts,words+torch.randn(1,8,dtype=torch.double)))
    torch.testing.assert_close(alignment(x[:1],target[:1,None],grid).squeeze(2),score[:1])
    assert (alignment(torch.ones_like(x),target[:,None],grid)==0).all()


def test_probability_mass_and_query_scale_leave_the_order_unchanged():
    torch.manual_seed(1)
    a=torch.randn(5,19,dtype=torch.double).softmax(1)
    b=torch.randn(11,19,dtype=torch.double).softmax(1)
    c=conditional(a,torch.randn_like(a))
    torch.testing.assert_close(c.sum(1),torch.ones(5,dtype=c.dtype))
    torch.testing.assert_close(conditional(a,torch.ones_like(a)),a)
    q=mix(a,c)
    torch.testing.assert_close(q[1].norm(dim=1),q[3].norm(dim=1))
    torch.testing.assert_close(q[2].norm(dim=1),q[0].norm(dim=1))
    torch.testing.assert_close((q[1]@b.T).argsort(1),(q[0]@b.T).argsort(1))


def test_formula_is_mean_of_24_orderings():
    torch.manual_seed(7)
    x=torch.randn(21,16,2,dtype=torch.double)
    effects=decompose(x)
    target=torch.zeros_like(effects)
    for perm in permutations(range(4)):
        mask=0
        for i in perm:
            following=mask+(1<<i)
            target[:,i]+=(x[:,following]-x[:,mask])/24.
            mask=following
    torch.testing.assert_close(effects,target,atol=1e-12,rtol=0)
    torch.testing.assert_close(effects.sum(1),x[:,15]-x[:,0])
