import numpy as np
import torch

from tf_sbir.lexical_visual_crossings import pairs, direct


def test_three_way_transitions_include_ties_duplicates_and_negative_scores():
    torch.manual_seed(42)
    x = torch.randint(-5,6,(4,21)).float()
    y = torch.randint(-5,6,(4,21)).float()
    w = torch.randint(1,9,(4,21)).float()
    positive = torch.arange(21)%3==1
    for z in (x,y,w):
        z[:,3] = z[:,0]
        z[:,4] = z[:,1]
    out,top = pairs(x,y,w,positive,4,tile=3)
    counts = direct(x,y,w,positive)
    for i in range(len(x)):
        z = torch.stack((x[i],y[i],x[i]*w[i],y[i]*w[i],w[i]),dim=1)
        right = z[~positive]
        tail = right[right[:,2].topk(4).indices]
        for wrong,actual in ((right,out[i]),(tail,top[i])):
            expected = np.zeros((3,)*5,dtype=np.int64)
            for left in z[positive]:
                for b in wrong:
                    code = (1+torch.sign(left-b)).int().tolist()
                    expected[tuple(code)]+=1
            np.testing.assert_array_equal(actual.numpy(),expected.ravel())
        for j in range(5):
            val = np.moveaxis(out[i].numpy().reshape((3,)*5),j,0).reshape(3,-1).sum(1)
            np.testing.assert_array_equal(val[[2,1]],counts[i,j].numpy())


def test_a_constant_word_factor_preserves_all_changes():
    torch.manual_seed(43)
    x,y = torch.randn(2,5,27)
    positive = torch.arange(27)%2==0
    hist = pairs(x,y,torch.full_like(x,2.),positive,3)[0].reshape(5,3,3,3,3,3)
    for _,a,b,c,d,w in hist.nonzero().tolist():
        assert (a,b)==(c,d) and w==1
