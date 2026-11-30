import numpy as np
import torch
from torch.nn.functional import normalize

def bootstrap(ap,base,labels):
    y=labels.cpu().numpy();d=(ap-base).double().cpu().numpy()
    classes=np.unique(y);sums=np.array([d[y==c].sum() for c in classes])
    counts=np.array([(y==c).sum() for c in classes])
    ix=np.random.default_rng(42).integers(len(classes),size=(2000,len(classes)))
    draws=100*sums[ix].sum(1)/counts[ix].sum(1)
    return dict(class_bootstrap_delta_ci95=np.quantile(draws,[.025,.975]).tolist(),represented_classes=len(classes),replicates=2000)

@torch.inference_mode()
def centroids(features,bank):
    result=[];indices=[]
    for batch in features.split(128):
        ix=(batch@bank.T).topk(10,dim=-1).indices
        result.append(normalize(bank[ix].mean(1),dim=-1))
        indices.append(ix.cpu())
    return torch.cat(result),torch.cat(indices)

def verify(features,bank,output,indices):
    f=features[:4].cpu().double().numpy();b=bank.cpu().double().numpy()
    ix=indices[:4].numpy();score=f@b.T
    manual=np.stack([np.mean(b[row],axis=0) for row in ix])
    manual/=np.linalg.norm(manual,axis=1,keepdims=True)
    error=float(np.max(np.abs(manual-output[:4].cpu().double().numpy())))
    cutoff=np.partition(score,-10,axis=1)[:,-10]
    deficit=float(np.maximum(cutoff-score[np.arange(4)[:,None],ix].min(1),0).max())
    assert error<2e-6 and deficit<2e-6,(error,deficit)
    assert all(len(set(row))==10 for row in ix)
    norm_error=float((output.norm(dim=-1)-1).abs().max())
    assert norm_error<2e-6
    return dict(numpy_centroid_error=error,selected_score_deficit=deficit,norm_error=norm_error)
