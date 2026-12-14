import numpy as np
import torch

from experiments.sketch_centering.verify import slope
from tf_sbir.sketch_centering import measure


def test_moments_separate_location_from_extent_and_keep_flat_images():
    x = torch.zeros(3,3,6,6)
    x[0,:,0,0]=1
    x[1,:,0,0]=1
    x[1,:,-1,-1]=1
    z = measure(x,2)
    torch.testing.assert_close(z[0,:4],torch.tensor([-1.,-1.,2**.5,0.],dtype=torch.double))
    torch.testing.assert_close(z[1,:4],torch.tensor([0.,0.,0.,2**.5],dtype=torch.double))
    assert z[2,-1]==1 and torch.isfinite(z).all()
    torch.testing.assert_close(measure(x[:1],2),z[:1])


def test_group_slope_controls_spread_and_removes_arbitrary_group_offsets():
    rng = np.random.default_rng(42)
    groups = np.repeat(np.arange(20),6)
    classes = groups//4
    x,w = rng.normal(size=(2,len(groups)))
    w += x
    y = 1.2*x-.9*w+rng.normal(size=20)[groups]
    np.testing.assert_allclose(slope(x,y,classes,groups,w),[1.2]*3)
    np.testing.assert_allclose(slope(w,y,classes,groups,x),[-.9]*3)
