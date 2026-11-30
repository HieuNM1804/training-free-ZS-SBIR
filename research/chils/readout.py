import torch
from hierarchy import aggregate

@torch.inference_mode()
def readouts(x,parent_bank,child_bank,groups):
    results={n:[] for n in ['chils','child_only','permuted']}
    permutation=torch.randperm(len(groups),generator=torch.Generator().manual_seed(137)).to(groups.device)
    wrong=groups[permutation]
    for batch in x.split(256):
        views=batch.shape[1] if batch.ndim==3 else 1
        flat=batch.reshape(-1,batch.shape[-1])
        parent=100*flat@parent_bank.T;child=100*flat@child_bank.T
        for name,g,kind in [('chils',groups,'chils'),('child_only',groups,'child_only'),('permuted',wrong,'chils')]:
            value=aggregate(child,g,parent,kind).reshape(len(batch),views,-1).mean(1)
            results[name].append(value)
    return {name:torch.cat(parts) for name,parts in results.items()}