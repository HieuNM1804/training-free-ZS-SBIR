"""Kaggle replay and exhaustive finite interval checks."""
import sys,json,hashlib,itertools
from pathlib import Path
import torch
P=Path('/kaggle/working/clip-rank');O=P/'gallery-mirror-identification'
sys.path.insert(0,str(P/'contour-occupancy'));sys.path.insert(0,str(O))
from metrics import evaluate_scores,extreme_scores,optimistic_bound,verify_synthetic

@torch.inference_mode()
def main():
    assert P.is_dir();torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    manifest=json.loads((O/'source-manifest.json').read_text())
    assert all(hashlib.sha256((O/n).read_bytes()).hexdigest()==h for n,h in manifest.items())
    report={}
    for split in ('sketchy_1','sketchy_2'):
        r=json.loads((O/(split+'.json')).read_text());f=O/(split+'.pt')
        assert hashlib.sha256(f.read_bytes()).hexdigest()==r['evidence_sha256']
        rows=torch.load(f,weights_only=True);data=torch.load(O/(split+'-posteriors.pt'),weights_only=True)
        q=data['query_posterior'].cuda();g=data['gallery_posterior'].cuda();ql=data['ql'];gl=data['gl']
        s0=q@g[:,0].T;s1=q@g[:,1].T
        scores=dict(native=s0,flipped=s1,mean_posterior=(s0+s1)/2,label_extreme=extreme_scores(s0,s1,ql,gl))
        errors={}
        for name,score in scores.items():
            ap,pr,_=evaluate_scores(score,ql,gl,split)
            ae=float((ap-rows[name+'_ap']).abs().max());pe=float((pr-rows[name+'_p']).abs().max())
            assert ae==0 and pe==0;errors[name]=[ae,pe]
        bound=optimistic_bound(scores['label_extreme'],ql,gl,split)
        assert torch.equal(bound,rows['interval_upper_bound_ap'])
        report[split]=dict(replay_errors=errors,upper_bound_replayed=True)
    exhaustive=[]
    for seed in range(4):
        gen=torch.Generator().manual_seed(seed);lo=torch.rand(205,generator=gen)
        hi=lo.clone();variable=torch.randperm(205,generator=gen)[:6];hi[variable]+=torch.rand(6,generator=gen)
        gl=torch.randint(2,(205,),generator=gen);ql=torch.tensor([0]);a=lo[None];b=hi[None]
        for split in ('sketchy_1','sketchy_2'):
            bound=optimistic_bound(extreme_scores(a,b,ql,gl),ql,gl,split)[0]
            choices=[]
            for bits in itertools.product((0,1),repeat=6):
                s=lo.clone();selected=variable[torch.tensor(bits,dtype=torch.bool)];s[selected]=hi[selected];choices.append(s)
            ap,_,_=evaluate_scores(torch.stack(choices),ql.repeat(64),gl,split)
            assert ap.max()<=bound+2e-6
            exhaustive.append(dict(seed=seed,split=split,assignments=64,best=float(ap.max()),bound=float(bound)))
    report.update(exhaustive=exhaustive,cutoff_synthetic=verify_synthetic(),source_hashes_verified=True,verify_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (O/'verification.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))

if __name__=='__main__':main()
