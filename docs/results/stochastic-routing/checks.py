"""Forward-only numerical controls, executed on Kaggle."""
import torch
from torch.nn.functional import normalize

@torch.inference_mode()
def check_routes(model,op,x,ids):
    op.set();native=normalize(model.encode_image(x),dim=1)
    op.p=0;op.set(0,ids);zero=normalize(model.encode_image(x),dim=1)
    error=(native-zero).abs().max().item();assert error==0,error
    op.p=.2;op.set(0,ids);active=normalize(model.encode_image(x),dim=1)
    order=[2,0,1];op.set(0,[ids[i] for i in order])
    reordered=normalize(model.encode_image(x[order]),dim=1)
    permutation_error=(active[order]-reordered).abs().max().item()
    op.set(0,[ids[1]]);single=normalize(model.encode_image(x[1:2]),dim=1)
    singleton_error=(active[1:2]-single).abs().max().item()
    assert max(permutation_error,singleton_error)<1e-5
    op.set(0,ids);a=op.mask(3,(12,50,50),x.device)
    op.set(0,[ids[i] for i in order]);b=op.mask(3,(12,50,50),x.device)
    assert torch.equal(a[order],b)
    op.set(0,[ids[1]]);c=op.mask(3,(12,50,50),x.device)
    assert torch.equal(a[1:2],c)
    op.set()
    return dict(zero_dropout_error=error,permutation_error=permutation_error,singleton_error=singleton_error,mask_identity=True)
