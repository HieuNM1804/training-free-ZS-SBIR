"""SpLiCE objective transferred to the approved SBIR data and vocabulary."""
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import normalize
BASE=Path('/kaggle/working/clip-rank')
OUT=BASE/'splice-sbir-transfer'
sys.path.insert(0,str(BASE/'latent-subject-inversion'))
from run import load,official_rows
from splice_solver import decompose
from admm import ADMM

@torch.inference_mode()
def main(split):
    torch.set_num_threads(1)
    torch.manual_seed(42)
    started=time.monotonic()
    classes=json.loads((BASE/'classes.json').read_text())[split]
    g,_,gy,gi=load('photo',classes)
    q,flip,qy,qi=load('sketch',classes)
    draw,photo=[torch.load(BASE/f'{n}.pt',weights_only=True).cuda() for n in ('drawing','photo')]
    dictionary=normalize(photo-photo.mean(0),dim=1)
    image_mean=g.mean(0)
    centered={k:normalize(v-image_mean,dim=1) for k,v in [('query',q),('flip',flip),('gallery',g)]}
    probe=centered['query'][:16]
    ref=ADMM(rho=5.,l1_penalty=.1,tol=1e-6,max_iter=2000,device='cuda').fit(dictionary,probe)
    checked,_=decompose(probe,dictionary,.1)
    equivalence=float((ref-checked).abs().max())
    assert equivalence<1e-4,equivalence
    cutoff=200 if split=='sketchy_2' else len(g)
    level=torch.linspace(.75,-.75,cutoff)
    ordered=torch.stack((level,(1-level.square()).sqrt()),1)
    unit=torch.tensor([[1.,0.]])
    rows={}
    diagnostics={}
    def record(name,query,gallery):
        chunks=[]
        for start in range(0,len(query),128):
            stop=min(start+128,len(query))
            chunks.append(official_rows(query[start:stop]@gallery.T,gy,qy[start:stop],split,unit,ordered))
        rows[name]=np.concatenate(chunks)
        assert rows[name].shape==(len(q),2) and np.isfinite(rows[name]).all()
        report=dict(split=split,queries=len(q),gallery=len(g),seed=42,
                    scores_percent={k:(v.mean(0,dtype=np.float64)*100).tolist() for k,v in rows.items()},
                    solver_checks=diagnostics,upstream_max_difference=equivalence,
                    seconds=time.monotonic()-started,complete=False)
        (OUT/f'{split}.json').write_text(json.dumps(report,indent=2))
        np.savez_compressed(OUT/f'rows-{split}.npz',query_ids=qi,**rows)
        print(name,report['scores_percent'][name],flush=True)
    native_q=((100*(q@draw.T)).softmax(1)+(100*(flip@draw.T)).softmax(1))/2
    record('semantic',native_q,(100*(g@photo.T)).softmax(1))
    record('centered_visual',(centered['query']+centered['flip'])/2,centered['gallery'])
    for penalty in (.1,.25):
        weights={}
        for role,features in centered.items():
            cache=OUT/f'{split}-{penalty}-{role}.pt'
            if cache.exists():
                saved=torch.load(cache,weights_only=True)
                weights[role]=saved['weights'].cuda()
                trace=saved['trace']
            else:
                weights[role],trace=decompose(features,dictionary,penalty)
                temporary=cache.with_suffix('.partial')
                torch.save(dict(weights=weights[role].cpu(),trace=trace),temporary)
                temporary.replace(cache)
            diagnostics[f'{penalty}-{role}']=trace
            print('decomposed',penalty,role,max(t['kkt'] for t in trace),flush=True)
        reconstructed={role:normalize(normalize(w@dictionary,dim=1)+image_mean,dim=1)
                       for role,w in weights.items()}
        record(f'reconstruction_{penalty}',(reconstructed['query']+reconstructed['flip'])/2,
               reconstructed['gallery'])
        coefficients={role:normalize(w,dim=1) for role,w in weights.items()}
        record(f'coefficients_{penalty}',(coefficients['query']+coefficients['flip'])/2,
               coefficients['gallery'])
    report=json.loads((OUT/f'{split}.json').read_text())
    report['complete']=True
    report['seconds']=time.monotonic()-started
    (OUT/f'{split}.json').write_text(json.dumps(report,indent=2))

if __name__=='__main__':main(sys.argv[1])
