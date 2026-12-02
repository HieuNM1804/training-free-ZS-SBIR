"""Select one public context per concept, then score its noun contribution."""
import torch
from torch.nn.functional import normalize


@torch.inference_mode()
def select(q,bank):
    q=normalize(q.double(),dim=-1)
    original=normalize(bank['original'].double(),dim=-1)
    direction=normalize(bank['direction'].double(),dim=-1)
    owners=bank['owners'];raw_scores=[];delta_scores=[];selected=[]
    for batch in q.split(128):
        table=batch@original.T
        raw=[];delta=[];chosen=[]
        for word in range(601):
            indices=torch.where(owners==word)[0]
            assert len(indices)>0
            values,index=table[:,indices].max(-1)
            context=indices[index]
            raw.append(values);delta.append((batch*direction[context]).sum(-1));chosen.append(context)
        raw_scores.append(torch.stack(raw,-1));delta_scores.append(torch.stack(delta,-1));selected.append(torch.stack(chosen,-1))
    return dict(native=q@normalize(bank['source'].double(),dim=-1).T,
        canonical_erasure=q@normalize(bank['canonical_direction'].double(),dim=-1).T,
        selected_raw_caption=torch.cat(raw_scores),selected_erasure=torch.cat(delta_scores)),torch.cat(selected)
