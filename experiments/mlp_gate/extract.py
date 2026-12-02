"""Unchanged observations of the fixed historical image sample."""
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from image_data import Images


def observe(reader,root,split,role,classes):
    old=torch.load(root/'layer-evidence-v1'/(split+'-'+role+'.pt'),weights_only=True)
    paths=old['paths'];values={};maximum=0.
    for i,pixels in enumerate(DataLoader(Images(paths),batch_size=32,num_workers=2,shuffle=False)):
        state,error=reader(pixels.cuda());maximum=max(maximum,error)
        assert torch.equal(state['native'].cpu(),old['native'][32*i:32*i+len(pixels)])
        for k,v in state.items():values.setdefault(k,[]).append(v.cpu())
    result={k:torch.cat(v) for k,v in values.items()}
    result.update(paths=paths,labels=torch.tensor([classes.index(Path(p).parent.name) for p in paths]),reconstruction_error=maximum)
    return result
