"""AP cutoff upper bound constrained by the unavoidable positive count."""
import sys,json,hashlib
from pathlib import Path
import torch
P=Path('/kaggle/working/clip-rank');O=P/'gallery-mirror-identification'
sys.path.insert(0,str(P/'contour-occupancy'));sys.path.insert(0,str(O))
from metrics import evaluate_scores,extreme_scores,optimistic_bound

def constrained_bound(lo,hi,labels,ql,cutoff):
    bounds=[];counts=[]
    for i in range(len(lo)):
        relevant=labels==ql[i]
        worst=torch.where(relevant,lo[i],hi[i])
        tie=(~relevant).int().argsort(descending=True,stable=True)
        rank=tie[worst[tie].argsort(descending=True,stable=True)]
        minimum=int(relevant[rank[:cutoff]].sum())
        best=torch.where(relevant,hi[i],lo[i])
        tie=relevant.int().argsort(descending=True,stable=True)
        rank=tie[best[tie].argsort(descending=True,stable=True)]
        hits=relevant[rank[:cutoff]];k=hits.cumsum(0)
        precision=k.double()/torch.arange(1,cutoff+1,device=lo.device)
        prefix=(precision*hits).cumsum(0)/k.clamp_min(1)
        eligible=hits&(k>=max(1,minimum))
        bounds.append(float(prefix[eligible].max()) if eligible.any() else 0.)
        counts.append([minimum,int(hits.sum())])
    return torch.tensor(bounds),torch.tensor(counts)

@torch.inference_mode()
def main():
    assert P.is_dir();torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    split='sketchy_2';d=torch.load(O/(split+'-posteriors.pt'),weights_only=True)
    rows=torch.load(O/(split+'.pt'),weights_only=True)
    q=d['query_posterior'].cuda();g=d['gallery_posterior'].cuda()
    a=q@g[:,0].T;b=q@g[:,1].T
    bound,counts=constrained_bound(a.minimum(b),a.maximum(b),d['gl'].cuda(),d['ql'].cuda(),200)
    assert (bound<=rows['interval_upper_bound_ap']+2e-6).all()
    for name in ('native','flipped','mean_posterior','label_extreme'):
        assert (bound+2e-6>=rows[name+'_ap']).all(),name
    torch.save(dict(upper_ap=bound,count_range=counts),O/'constrained-bound.pt')
    r=dict(mAP=100*float(bound.mean()),delta_native=100*float((bound-rows['native_ap']).mean()),minimum_positive_count_mean=float(counts[:,0].float().mean()),queries_zero_minimum=int((counts[:,0]==0).sum()),queries=len(bound),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (O/'constrained-bound.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))

if __name__=='__main__':main()
