import unittest
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from tf_sbir import visual_patch_nullspace as model


class PatchNullspaceTests(unittest.TestCase):
    def setUp(self):
        generator=torch.Generator().manual_seed(42)
        self.proj=torch.randn(12,8,generator=generator,dtype=torch.float64)
        self.a=torch.randn(5,12,generator=generator,dtype=torch.float64)
        self.b=torch.randn(5,12,generator=generator,dtype=torch.float64)
        self.visible,self.null=model.subspaces(self.proj)

    def test_changing_only_null_keeps_every_patch_similarity(self):
        shift=model.change(self.a,self.b,self.null,"null")
        torch.testing.assert_close((self.a+shift)@self.proj,self.a@self.proj)
        torch.testing.assert_close(model.coordinates(self.a+shift,self.null),model.coordinates(self.b,self.null))
        self.assertEqual(self.null.shape[1],4)

    def test_visible_and_null_interventions_partition_the_real_difference(self):
        hidden=model.change(self.a,self.b,self.null,"null")
        visible=model.change(self.a,self.b,self.null,"visible")
        torch.testing.assert_close(hidden+visible,self.b-self.a)
        torch.testing.assert_close(visible,model.coordinates(self.b-self.a,self.visible))
        other=model.change(self.a,self.b,self.null,"wrong")
        torch.testing.assert_close(other.norm(dim=1),hidden.norm(dim=1))

    def test_route_selection_changes_the_specified_argument_of_the_actual_readout(self):
        layer=SimpleNamespace(ln_2=lambda x:F.layer_norm(x,(x.shape[1],)),mlp=lambda x:x.sigmoid()*x)
        reader=SimpleNamespace(blocks=[layer],visual=SimpleNamespace(ln_post=lambda x:x,proj=self.proj))
        c=self.a.roll(1,0);m=self.a;delta=self.b-self.a
        expected=lambda skip,gate:F.normalize((skip+layer.mlp(layer.ln_2(gate)))@self.proj)
        for name,skip,gate in (("joint",c+self.b,c+self.b),("skip",c+self.b,c+m),("mlp",c+m,c+self.b)):
            with self.subTest(name=name):
                torch.testing.assert_close(model.output(reader,c,m,delta,name),expected(skip,gate))
