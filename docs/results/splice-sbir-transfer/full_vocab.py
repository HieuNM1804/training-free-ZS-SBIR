"""Locked-penalty SpLiCE transfer with the previously approved 20,931 public words."""
import json
import sys
from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import normalize
BASE=Path('/kaggle/working/clip-rank')
OUT=BASE/'splice-sbir-transfer'
sys.path.insert(0,str(BASE/'latent-subject-inversion'))
from run import load,official_rows
from splice_woodbury import decompose
from admm import ADMM

@torch.inference_mode()
def main(split):
    torch.manual_seed(42)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    classes=json.loads((BASE/'classes.json').read_text())[split]
    g,_,gy,_=load('photo',classes)
    q,f,qy,qi=load('sketch',classes)
    draw,photo=[torch.load(OUT/f'full-{n}.pt',weights_only=True).cuda() for n in ('drawing','photo')]
    assert len(draw)==len(photo)==20931
    dictionaries={k:normalize(v-v.mean(0),dim=1) for k,v in [('drawing',draw),('photo',photo)]}
    small=torch.load(BASE/'photo.pt',weights_only=True).cuda()
    small=normalize(small-small.mean(0),dim=1)
    mean=g.mean(0)
    check=normalize(q[:16]-mean,dim=1)
    ref=ADMM(rho=5.,l1_penalty=.1,tol=1e-6,max_iter=2000,device='cuda').fit(small,check)
    actual,_=decompose(check,small,.1)
    error=float((actual.cuda()-ref).abs().max())
    assert error<1e-4,error
    def reconstruct(features,bank,role):
        cache=OUT/f'full-{split}-{role}.pt'
        if cache.exists():return torch.load(cache,weights_only=True)['features'].cuda()
        weights,trace=decompose(normalize(features-mean,dim=1),dictionaries[bank],.1)
        result=torch.cat([normalize(normalize(w.cuda()@dictionaries['photo'],dim=1)+mean,dim=1).cpu() for w in weights.split(512)])
        temp=cache.with_suffix('.partial')
        torch.save(dict(features=result,trace=trace),temp)
        temp.replace(cache)
        return result.cuda()
    target=reconstruct(g,'photo','gallery')
    cutoff=200 if split=='sketchy_2' else len(g)
    level=torch.linspace(.75,-.75,cutoff)
    ordered=torch.stack((level,(1-level.square()).sqrt()),1)
    unit=torch.tensor([[1.,0.]])
    results={}
    for mode,bank in [('common','photo'),('paired','drawing')]:
        query=(reconstruct(q,bank,mode+'-query')+reconstruct(f,bank,mode+'-flip'))/2
        chunks=[]
        for start in range(0,len(q),128):
            stop=min(start+128,len(q))
            chunks.append(official_rows(query[start:stop]@target.T,gy,qy[start:stop],split,unit,ordered))
        results[mode]=np.concatenate(chunks)
        np.savez_compressed(OUT/f'full-vocab-rows-{split}.npz',query_ids=qi,**results)
        report=dict(split=split,queries=len(q),gallery=len(g),seed=42,words=20931,penalty=.1,
                    equivalence_error=error,complete=len(results)==2,
                    scores_percent={k:(v.mean(0,dtype=np.float64)*100).tolist() for k,v in results.items()})
        (OUT/f'full-vocab-{split}.json').write_text(json.dumps(report,indent=2))
        print(report,flush=True)

if __name__=='__main__':main(sys.argv[1])
