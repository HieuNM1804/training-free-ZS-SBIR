from types import SimpleNamespace

import torch
from torch import nn

from tf_sbir import depth_asymmetry_controls as controls
from tf_sbir import patch_denominator as model
from tf_sbir.patch_relation_geometry import PatchRelations
from tf_sbir.relation_origin import scalar_code


@torch.inference_mode()
def test_denominator_ledger_including_bias_gain_and_position():
    torch.manual_seed(3)
    grid=PatchRelations(side=4)
    x=torch.randn(3,16,33,dtype=torch.double)
    ln=nn.LayerNorm(33,dtype=torch.double)
    nn.init.uniform_(ln.weight,.5,1.5)
    nn.init.uniform_(ln.bias,-1.,1.)
    codes,terms,errors=model.split(x,ln,grid)
    assert errors.max()<1e-10
    want=grid.descriptors(ln(x))["joint"]
    torch.testing.assert_close(terms.sum(1),want,rtol=0,atol=1e-7)
    torch.testing.assert_close(codes["derived"],want)
    r=(x.var(2,unbiased=False)+ln.eps).rsqrt()
    torch.testing.assert_close(codes["multiplier"],scalar_code(r,grid))
    torch.testing.assert_close(codes["multiplier"],torch.nn.functional.normalize(terms[:,0]))
    centered=(x-x.mean(2,keepdim=True))*ln.weight
    torch.testing.assert_close(codes["pooled"],grid.descriptors(centered)["joint"])
    ln.bias.fill_(80.)
    other,_,_=model.split(x[:1],ln,grid)
    for k in codes:
        torch.testing.assert_close(codes[k][:1],other[k])


def test_contrast_maps_and_geometry_are_recomputed_per_row():
    torch.manual_seed(42)
    grid=PatchRelations(side=4)
    rgb=torch.rand(5,3,16,16)
    visual=SimpleNamespace(conv1=nn.Conv2d(3,24,4,4,bias=False),ln_pre=nn.LayerNorm(24),
                           positional_embedding=torch.randn(17,24))
    x=visual.conv1(rgb).flatten(2).transpose(1,2)
    v=controls.input_maps(rgb,x,visual,grid)
    within=rgb.reshape(5,3,4,4,4,4).double().var((3,5),unbiased=False).mean(1).flatten(1)
    torch.testing.assert_close(v["rgb_std"],scalar_code(within.sqrt(),grid))
    torch.testing.assert_close(v["rgb_variance"],scalar_code(within,grid))
    std=controls.codes(x,grid)
    for k in ("joint","cka","site","distance","null"):
        torch.testing.assert_close(std[k],grid.descriptors(x)[k])
    torch.testing.assert_close(std["unpaired"],grid.descriptors(x[:,grid.order])["joint"])
