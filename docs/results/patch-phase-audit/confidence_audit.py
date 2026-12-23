"""Condition translation sensitivity on original prediction margins and class."""
import json
import sys
from pathlib import Path
import numpy as np
import torch
BASE=Path('/kaggle/working/clip-rank')
OUT=BASE/'patch-phase-audit'
sys.path.insert(0,str(BASE/'latent-subject-inversion'))
from run import load
from score import views

@torch.inference_mode()
def main(split):
    torch.set_num_threads(1)
    torch.manual_seed(42)
    classes=json.loads((BASE/'classes.json').read_text())[split]
    _,_,qy,qi=load('sketch',classes)
    _,_,gy,gi=load('photo',classes)
    banks=[torch.load(BASE/f'{n}.pt',weights_only=True).cuda() for n in ('drawing','photo')]
    features=[views('sketch',qi),views('photo',gi)]
    records=[]
    for bank_name,bank in zip(('drawing','photo'),banks,strict=True):
        logits=[100*(feature@bank.T) for feature in features]
        margins=[]
        for value in logits:
            top=value[:,0].topk(2,dim=-1).values
            margins.append((top[:,0]-top[:,1]).cpu())
        matched=torch.empty(len(qy),dtype=torch.long)
        for label in range(len(classes)):
            queries=torch.where(qy==label)[0]
            photos=torch.where(gy==label)[0]
            gap=(margins[0][queries,None]-margins[1][photos][None,:]).abs()
            matched[queries]=photos[gap.argmin(1)]
        error=(margins[0]-margins[1][matched]).abs()
        eligible=error<=.1
        for position,shift in enumerate((-16,16,32),1):
            changed=[value[:,position].argmax(-1).ne(value[:,0].argmax(-1)).cpu() for value in logits]
            class_delta=[]
            for label in range(len(classes)):
                selected=eligible & qy.eq(label)
                if selected.any():
                    delta=changed[0][selected].double()-changed[1][matched[selected]].double()
                    class_delta.append(float(delta.mean()*100))
            records.append(dict(bank=bank_name,shift=shift,caliper=.1,
                queries=len(qy),photos=len(gy),eligible=int(eligible.sum()),
                raw_change_percent=[float(x.double().mean()*100) for x in changed],
                matched_change_percent=[float(changed[0][eligible].double().mean()*100),float(changed[1][matched[eligible]].double().mean()*100)],
                distinct_matched_photos=int(matched[eligible].unique().numel()),
                class_mean_delta_percent=float(np.mean(class_delta)),
                median_margin=[float(x.median()) for x in margins],
                max_matched_margin_error=float(error[eligible].max())))
        np.savez_compressed(OUT/f'confidence-pairs-{split}-{bank_name}.npz',query_ids=qi,photo_ids=gi[matched.numpy()],eligible=eligible.numpy(),margin_error=error.numpy())
    (OUT/f'confidence-{split}.json').write_text(json.dumps(dict(split=split,diagnostic_only=True,seed=42,rows=records),indent=2))
    print(json.dumps(records),flush=True)

if __name__=='__main__':main(sys.argv[1])
