from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.nn import functional as F

from tf_sbir.local_without_anchors import LocalWithoutAnchors


def stub():
    model = LocalWithoutAnchors.__new__(LocalWithoutAnchors)
    model.draw = F.normalize(torch.randn(13,12))
    model.photo = F.normalize(torch.randn(13,12))
    model.query = lambda b,u,k,beta:u
    model.b1 = SimpleNamespace()
    def features(x):
        u = F.normalize(x[:,:1,:1,:12].reshape(len(x),12))
        v = F.normalize(u+.01*x[:,:1,1:2,:12].reshape(len(x),12))
        delta = x[:,0,2:9,:12]*.04
        return u,v,delta,delta,u
    model._features = features
    return model


def test_control_semantics_and_batch_independence_without_photo_bank():
    torch.manual_seed(42)
    model = stub()
    pics = torch.randn(4,3,224,224)
    def prior(m,u,k,beta):
        return (u @ m.draw.T).softmax(1)
    with patch.object(torch.Tensor,"cuda",lambda t,*_args,**_kwargs:t),patch(
        "tf_sbir.local_without_anchors.NounMatch.prior",prior):
        q = model.encode(pics,"sketch",True)
        g = model.encode(pics,"photo",True)
        torch.testing.assert_close(q["111"],q["lexical"])
        torch.testing.assert_close(q["000"],q["native"])
        for i in range(8):
            torch.testing.assert_close(q[f"{i:03b}"].sum(1),torch.ones(4))
        for k in ("0","1"):
            p = prior(model,model._features(pics)[int(k)],601,10)
            expected = F.normalize((q[k+"10"]*p).sqrt(),p=1)
            torch.testing.assert_close(q[k+"11"],expected)
        direct = model.scores(q,g)
        single = model.scores(model.encode(pics[:1],"sketch"),model.encode(pics[2:3],"photo"))
        torch.testing.assert_close(single,direct[:1,2:3])
        torch.testing.assert_close(direct,(q["lexical"] @ g["lexical"].T)*(q["point"] @ g["point"].T))
