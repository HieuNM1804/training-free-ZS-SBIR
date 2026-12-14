import itertools

import torch

from tf_sbir.patch_relation_geometry import PatchRelations
from tf_sbir import radial_structure_bias as radial


def test_radial_expectation_equals_uniform_reassignment_within_each_radius():
    torch.manual_seed(42)
    grid=PatchRelations(side=3)
    ids=radial.rings(grid,3)
    groups=[torch.where(ids==i)[0].tolist() for i in ids.unique()]
    axes=radial.basis(grid,3)
    left,right=torch.randn(2,len(grid.left),dtype=torch.double)
    matrix=torch.zeros(9,9,dtype=torch.double)
    matrix[grid.left,grid.right]=left
    matrix+=matrix.T.clone()
    vals=[]
    for perm in itertools.product(*(itertools.permutations(g) for g in groups)):
        order=torch.arange(9)
        for g,p in zip(groups,perm):
            order[g]=torch.tensor(p)
        vals.append(matrix[order[grid.left],order[grid.right]]@right)
    a,b=radial.split(torch.stack([left,right]),axes)
    torch.testing.assert_close(torch.stack(vals).mean().float(),a[0]@a[1])
    torch.testing.assert_close((left@right).float(),a[0]@a[1]+b[0]@b[1])
    torch.testing.assert_close(b.double()@axes,torch.zeros_like(a.double()),atol=1e-6,rtol=0)


def test_actual_and_arbitrary_radii_have_equal_dimension():
    grid=PatchRelations()
    for control in [True,False]:
        basis=radial.basis(grid,control=control)
        assert basis.shape==(1176,54)
        torch.testing.assert_close(basis.T@basis,torch.eye(54,dtype=torch.double))
