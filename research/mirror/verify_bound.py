"""Exhaustive interval tests for the constrained AP@200 bound, Kaggle only."""
import sys,json,hashlib,itertools
from pathlib import Path
import torch
P=Path('/kaggle/working/clip-rank');O=P/'gallery-mirror-identification'
sys.path.insert(0,str(P/'contour-occupancy'));sys.path.insert(0,str(O))
from metrics import evaluate_scores,extreme_scores,optimistic_bound
from tighter_bound import constrained_bound

@torch.inference_mode()
def main():
    assert P.is_dir();torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    cases=[]
    for seed in range(8):
        gen=torch.Generator().manual_seed(seed+900);lo=torch.rand(205,generator=gen)
        if seed>=4:lo=(lo*20).round()/20
        hi=lo.clone();variable=torch.randperm(205,generator=gen)[:6]
        hi[variable]+=torch.rand(6,generator=gen)
        gl=torch.randint(2,(205,),generator=gen);ql=torch.tensor([0])
        bound,counts=constrained_bound(lo[None],hi[None],gl,ql,200)
        loose=optimistic_bound(extreme_scores(lo[None],hi[None],ql,gl),ql,gl,'sketchy_2')
        choices=[]
        for bits in itertools.product((0,1),repeat=6):
            selected=variable[torch.tensor(bits,dtype=torch.bool)]
            s=lo.clone();s[selected]=hi[selected];choices.append(s)
        matrix=torch.stack(choices);ap,_,_=evaluate_scores(matrix,ql.repeat(64),gl,'sketchy_2')
        observed=(gl[matrix.argsort(1,descending=True)[:,:200]]==0).sum(1)
        assert observed.min()>=counts[0,0] and observed.max()<=counts[0,1]
        assert ap.max()<=bound[0]+2e-6 and bound[0]<=loose[0]+2e-6
        cases.append(dict(seed=seed,ties=seed>=4,assignments=64,best=float(ap.max()),bound=float(bound[0]),loose=float(loose[0]),positive_count_range=counts[0].tolist()))
    report=dict(cases=cases,assignments_tested=512,no_violations=True,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),bound_source_sha256=hashlib.sha256((O/'tighter_bound.py').read_bytes()).hexdigest(),evidence_sha256=hashlib.sha256((O/'constrained-bound.pt').read_bytes()).hexdigest())
    (O/'constrained-verification.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))

if __name__=='__main__':main()
