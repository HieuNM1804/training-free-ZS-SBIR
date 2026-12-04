"""Check whether a noun pair's preferred direction transfers when the query class is withheld."""
from pathlib import Path
import hashlib
import json

import numpy as np
import torch

ROOT = Path('/kaggle/working/clip-rank')
HERE = Path(__file__).resolve().parent


def mean_score(decision, sign, weight, use):
    if weight[use].sum() == 0:
        return None
    wins = (decision[use] * sign[use] + 1) / 2
    return float(weight[use] @ wins / weight[use].sum())


def evaluate(split, previous):
    primary = ROOT/'sketch-shape-binding-v1'/f'{split}-evidence.pt'
    table_path = ROOT/'shape-lexical-diagnosis-v1'/f'{split}-table.pt'
    assert hashlib.sha256(primary.read_bytes()).hexdigest()==previous['source_SHA']
    assert hashlib.sha256(table_path.read_bytes()).hexdigest()==previous['utility_SHA']
    full = torch.load(primary, weights_only=True, map_location='cpu')
    table = torch.load(table_path, weights_only=True, map_location='cpu')['word_class_ap'].numpy().astype(float)
    ids = full['ids'].numpy()
    classes = full['labels'].numpy()
    values = table[classes[:,None],ids]
    i,j=np.triu_indices(8,k=1)
    a,b=ids[:,i],ids[:,j]
    earlier_is_first = np.where(a<b,1.,-1.)
    gap = (values[:,i]-values[:,j])*earlier_is_first
    weight=np.abs(gap)
    sums=weight.sum(1,keepdims=True)
    weight=weight/np.where(sums>0,sums,1)
    use=weight>0
    pair=(np.minimum(a,b)*601+np.maximum(a,b))[use]
    cls=np.broadcast_to(classes[:,None],use.shape)[use]
    truth=np.sign(gap[use])
    weight=weight[use]
    ranking=earlier_is_first[use]
    _,group=np.unique(pair,return_inverse=True)
    unique_cg,by_class=np.unique(np.stack([group,cls],axis=1),axis=0,return_inverse=True)
    count=np.bincount(group)[group]
    total_vote=np.bincount(group,weights=weight*truth)[group]
    class_vote=np.bincount(by_class,weights=weight*truth)[by_class]
    donors=np.bincount(unique_cg[:,0])[group]-1
    all_rows=np.ones(len(pair),dtype=bool)
    constant=mean_score(np.sign(total_vote),truth,weight,all_rows)
    baseline=mean_score(ranking,truth,weight,all_rows)
    raw=previous['outcomes']['calibrated']
    assert abs(constant-raw['best_static_choice_agreement'])<1e-10
    assert abs(baseline-raw['observed_sign_agreement'])<1e-10
    results={}
    options={'other_sketch': (count>1,total_vote-weight*truth),
             'one_or_more_other_classes': (donors>=1,total_vote-class_vote),
             'two_or_more_other_classes': (donors>=2,total_vote-class_vote),
             'three_or_more_other_classes': (donors>=3,total_vote-class_vote)}
    for name,(valid,vote) in options.items():
        decision=np.where(abs(vote)<1e-12,0,np.sign(vote))
        results[name]={'fraction_of_weight':float(weight[valid].sum()/weight.sum()),
                       'held_out_agreement':mean_score(decision,truth,weight,valid),
                       'calibrated_agreement_same_rows':mean_score(ranking,truth,weight,valid),
                       'in_sample_static_same_rows':mean_score(np.sign(total_vote),truth,weight,valid)}
    return {'all_pairs_static_replayed':constant,'calibrated_replayed':baseline,'conditions':results}


if __name__=='__main__':
    data=json.loads((HERE/'measurements.json').read_text())
    checked={s:evaluate(s,v) for s,v in data.items()}
    (HERE/'cross-class.json').write_text(json.dumps(checked,indent=2,allow_nan=False))
    print(json.dumps({s:v['conditions']['one_or_more_other_classes'] for s,v in checked.items()}))
