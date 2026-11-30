import numpy as np
import torch
from cache import Cache

@torch.inference_mode()
def process(features,bank,selected,reverse=False):
    if features.ndim==2:features=features[:,None,:]
    logits=100*features@bank.T
    probabilities=logits.softmax(-1).mean(1)
    keys=features.mean(1)
    loss=-(probabilities*probabilities.clamp_min(1e-30).log()).sum(1)
    loss=loss.cpu().numpy();predictions=logits.mean(1).argmax(1).cpu().numpy()
    order=torch.randperm(len(features),generator=torch.Generator().manual_seed(42)).tolist()
    if reverse:order=order[::-1]
    locations=np.full(len(features),-1,dtype=np.int64)
    locations[selected.numpy()]=np.arange(len(selected))
    names=('full',) if reverse else ('positive','negative','full')
    outputs={n:torch.empty(len(selected),len(bank),device=features.device) for n in names}
    cache=Cache(len(bank),features.shape[-1],features.device)
    for step,i in enumerate(order):
        cache.insert(int(predictions[i]),keys[i],float(loss[i]),probabilities[i])
        slot=int(locations[i])
        if slot>=0:
            positive,negative=cache.corrections(keys[i])
            corrections=dict(positive=positive,negative=-negative,full=positive-negative)
            for name in names:
                outputs[name][slot]=(logits[i]+corrections[name]).softmax(-1).mean(0)
        if step%5000==0:print('STREAM',reverse,step,len(features),cache.summary(),flush=True)
    outputs['baseline']=probabilities[selected]
    assert all(torch.isfinite(x).all() for x in outputs.values())
    return outputs,dict(**cache.summary(),stream_size=len(features),evaluated=len(selected),reverse=reverse)
