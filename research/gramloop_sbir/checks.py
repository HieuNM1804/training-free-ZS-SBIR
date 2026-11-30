import numpy as np
import torch
from reference_core import global_cosine_gram_mse_drift,median_exponential_gate,expand_patch_coefficients,gated_endpoint_update

@torch.inference_mode()
def fixture():
    rng=torch.Generator().manual_seed(42)
    a=torch.randn(3,9,12,generator=rng);b=a+.2*torch.randn(3,9,12,generator=rng)
    drift,valid=global_cosine_gram_mse_drift(b,a)
    gate=median_exponential_gate(drift,valid)
    aa=a.double().numpy();bb=b.double().numpy()
    aa/=np.linalg.norm(aa,axis=-1,keepdims=True);bb/=np.linalg.norm(bb,axis=-1,keepdims=True)
    da=[]
    for i in range(3):
        ga=np.array([[np.dot(aa[i,p],aa[i,q]) for q in range(9)] for p in range(9)])
        gb=np.array([[np.dot(bb[i,p],bb[i,q]) for q in range(9)] for p in range(9)])
        da.append(((ga-gb)**2).mean(-1))
    da=np.array(da);expected=np.exp(-da/np.maximum(np.median(da,axis=1,keepdims=True),1e-6))
    errors=dict(drift_numpy=float(np.abs(da-drift.numpy()).max()),gate_numpy=float(np.abs(expected-gate.numpy()).max()))
    assert errors['drift_numpy']<1e-6 and errors['gate_numpy']<2e-6,errors
    coeff=.56*gate;full=expand_patch_coefficients(coeff,valid,n_storage_tokens=0)
    assert torch.equal(full[:,0,0],coeff.mean(1)) and torch.equal(full[:,1:,0],coeff)
    x=torch.randn(3,10,12,generator=rng);y=torch.randn(3,10,12,generator=rng)
    assert torch.equal(gated_endpoint_update(x,y,torch.zeros_like(full)),x)
    errors['update_formula']=float((gated_endpoint_update(x,y,full)-(x+full*(y-x))).abs().max())
    zero,mask=global_cosine_gram_mse_drift(a,a)
    assert torch.count_nonzero(zero)==0 and torch.equal(median_exponential_gate(zero,mask),torch.ones_like(zero))
    errors.update(zero_update_identity=True,identical_gram_gate_one=True)
    return errors
