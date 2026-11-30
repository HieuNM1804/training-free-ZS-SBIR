from pathlib import Path
import sys,json,hashlib
import numpy as np
import torch
from sklearn.metrics import mutual_info_score,roc_auc_score
from evidence import information,entropy
O=Path('/kaggle/working/clip-rank/cross-domain-merge-diagnosis')

def main():
    assert Path('/kaggle/working').is_dir();torch.set_num_threads(1)
    gen=torch.Generator().manual_seed(137);errors=[]
    for n in (20,70,200):
        c=torch.randint(0,5,(n,),generator=gen);w=torch.randint(0,8,(n,),generator=gen)
        expected=mutual_info_score(c.numpy(),w.numpy())/entropy(torch.bincount(c))
        errors.append(abs(information(c,w)-expected))
    assert max(errors)<1e-10
    manifest=json.loads((O/'source-manifest.json').read_text())
    assert all(hashlib.sha256((O/n).read_bytes()).hexdigest()==h for n,h in manifest.items())
    result={};rng=np.random.default_rng(137)
    for split in ('sketchy_1','sketchy_2','tuberlin'):
        obj=json.loads((O/(split+'.json')).read_text());result[split]={}
        for role,r in obj['roles'].items():
            rows=[x for x in r['rows'] if x['level']==1]
            y=np.array([x['label_loss']>.05 for x in rows]);a=np.array([x['cross'] for x in rows]);b=np.array([x['noun'] for x in rows])
            positive=np.flatnonzero(y);negative=np.flatnonzero(~y);deltas=[]
            for _ in range(2000):
                ids=np.concatenate((rng.choice(positive,len(positive)),rng.choice(negative,len(negative))))
                deltas.append(roc_auc_score(y[ids],a[ids])-roc_auc_score(y[ids],b[ids]))
            result[split][role]=dict(auc_difference=float(roc_auc_score(y,a)-roc_auc_score(y,b)),
                interval=np.quantile(deltas,[.025,.975]).tolist(),merges=len(rows),bad=int(y.sum()),
                caveat='conditional stratified merge bootstrap; dependencies across merges are not modeled')
    out=dict(independent_information_max_error=max(errors),source_hashes_verified=True,first_transition=result)
    (O/'verification.json').write_text(json.dumps(out,indent=2));print(json.dumps(out),flush=True)

if __name__=='__main__':main()
