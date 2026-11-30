from pathlib import Path
import json
import numpy as np
import torch
from scipy.special import logsumexp
P=Path('/kaggle/working/clip-rank');O=P/'shared-concept-agglomeration'
assert Path('/kaggle/working').is_dir();torch.set_num_threads(1)
reports={}
for split in ['sketchy_1','sketchy_2','tuberlin']:
    trees=torch.load(P/'coupled-tree-inference-control'/(split+'-trees.pt'),weights_only=False)
    blocks=[];domains={}
    for domain in ['query','photo']:
        tree=trees[domain];n=int(tree['atoms'].max())+1
        v=np.stack([x['vector'] for x in tree['nodes'][:n]])
        lp=v-logsumexp(v,axis=1,keepdims=True);p=np.exp(lp)
        entropy=-(p*lp).sum(1)
        domains[domain]=dict(atoms=n,median_entropy=float(np.median(entropy)),max_entropy=float(entropy.max()),fraction_max_probability_above_999=float((p.max(1)>.999).mean()),distinct_argmax=int(len(np.unique(v.argmax(1)))))
        blocks.append(v)
    a,b=blocks;errors=[];gains=[];same=[]
    for va in a:
        for vb in b:
            direct=logsumexp(va+vb)-logsumexp(va)-logsumexp(vb)+np.log(len(va))
            la=va-logsumexp(va);lb=vb-logsumexp(vb)
            identity=np.log(len(va))+logsumexp(la+lb)
            errors.append(abs(direct-identity));gains.append(direct);same.append(va.argmax()==vb.argmax())
    errors=np.array(errors);gains=np.array(gains);same=np.array(same)
    assert errors.max()<1e-6
    reports[split]=dict(domains=domains,pairs=len(gains),identity_max_error=float(errors.max()),positive_merge_equals_same_argmax_fraction=float(((gains>1e-8)==same).mean()),positive_cross_domain_pairs=int((gains>1e-8).sum()),same_argmax_pairs=int(same.sum()))
    print(split,json.dumps(reports[split]),flush=True)
(O/'posterior-audit.json').write_text(json.dumps(reports,indent=2))
