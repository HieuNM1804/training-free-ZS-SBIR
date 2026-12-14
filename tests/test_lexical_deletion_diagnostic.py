import torch
from torch.nn import functional as F

from tf_sbir.lexical_deletion_diagnostic import all_words,outrank


def test_every_deletion_matches_a_fresh_word_sum_even_with_duplicate_photos():
    torch.manual_seed(42)
    p=torch.randn(6,11,dtype=torch.double).softmax(1)
    y=torch.randn(13,11,dtype=torch.double).softmax(1)
    geometry=torch.rand(6,13,dtype=torch.double)+.02
    geometry[:,-3:]*=-1
    y[1]=y[0]
    geometry[:,1]=geometry[:,0]
    p[0]=1e-15
    p[0,4]=1.
    labels=torch.tensor([0,1,2,0,2,1])
    gl=torch.tensor([0,0,1,0,1,2,2,1,0,1,1,1,2])
    correct=labels[:,None]==gl[None]
    summary,word,effect,mass,expected,outcome,repaired=all_words(p,y,geometry,correct,3,chunk=4)
    assert repaired>0
    fresh=[]
    for j in range(11):
        z=p.clone()
        z[:,j]=0.
        score=geometry*(F.normalize(z,p=1,dim=1,eps=1e-30)@y.T)
        fresh.append(outrank(score,correct))
    counts=torch.stack(fresh,1)
    torch.testing.assert_close(summary[:,1],counts.amin(1))
    torch.testing.assert_close(summary[:,2],counts.amax(1))
    torch.testing.assert_close(effect,counts.gather(1,word))
    torch.testing.assert_close(outcome,counts<3)
    torch.testing.assert_close(mass,p.gather(1,word))
    torch.testing.assert_close(expected,(F.normalize(p,p=1,dim=1)*(counts<3)).sum(1))


def test_tied_boundaries_have_no_strictly_higher_wrong_item():
    p=torch.full((3,7),1/7,dtype=torch.double)
    y=p.clone()
    geometry=torch.ones(3,3,dtype=torch.double)
    results=all_words(p,y,geometry,torch.eye(3,dtype=torch.bool),1)
    assert results[5].all() and results[0][:,:3].max()==0
