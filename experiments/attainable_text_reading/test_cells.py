import numpy as np
from scipy.optimize import minimize

from cells import cell_costs


def test_multiclass_distance_against_primal_constraints():
    rng=np.random.default_rng(652)
    normal=lambda x:x/np.linalg.norm(x,axis=1,keepdims=True)
    anchors=normal(rng.normal(size=(13,9)))
    source=normal(rng.normal(size=(6,9)))
    ids=np.argsort(-(source@anchors.T),axis=1)[:,:8]
    costs,checks=cell_costs(source,anchors,ids)
    assert checks["multicondition_slots"]>0
    for i,u in enumerate(source):
        for k,c in enumerate(ids[i]):
            d=anchors-anchors[c]
            d=np.delete(d,c,axis=0)
            objective=lambda x:.5*np.dot(x-u,x-u)
            res=minimize(objective,u,jac=lambda x:x-u,constraints=[dict(
                type="ineq",fun=lambda x:-(d@x),jac=lambda x:-d)],method="SLSQP",
                options={"ftol":1e-12,"maxiter":100})
            assert res.success
            theta=np.arcsin(np.clip(np.linalg.norm(u-res.x),0,1))
            np.testing.assert_allclose(theta,costs["exact"][i,k],atol=2e-8)
