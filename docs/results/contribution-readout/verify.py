"""Kaggle replay of primary retrieval evidence without image inference."""
import sys,json,hashlib
from pathlib import Path
import torch
P=Path('/kaggle/working/clip-rank');O=P/'contribution-readout-control'
sys.path.insert(0,str(P/'contour-occupancy'))
from data import load,evaluate

@torch.inference_mode()
def main():
    assert Path('/kaggle/working').is_dir();torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    manifest=json.loads((O/'source-manifest.json').read_text())
    assert all(hashlib.sha256((O/n).read_bytes()).hexdigest()==h for n,h in manifest.items())
    result={}
    for split in ('sketchy_1','sketchy_2'):
        r=json.loads((O/(split+'.json')).read_text());f=O/(split+'.pt')
        assert hashlib.sha256(f.read_bytes()).hexdigest()==r['evidence_sha256']
        rows=torch.load(f,weights_only=True,map_location='cpu')
        saved=torch.load(O/(split+'-posteriors.pt'),weights_only=True,map_location='cpu')
        classes=json.loads((P/'sketchy/classes.json').read_text())[split]
        _,ql,q=load('sketch',classes);_,gl,g=load('photo',classes)
        ix=torch.randperm(len(q),generator=torch.Generator().manual_seed(42))[:768]
        assert torch.equal(ix,rows['indices']) and torch.equal(ix,saved['indices'])
        assert torch.equal(ql[ix],rows['labels'])
        out=saved['outputs'];ap,pr=evaluate(out['sketch'].cuda(),out['photo'].cuda(),ql[ix],gl,split)
        ae=(ap.cpu()-rows['patch_both_ap']).abs().max().item()
        pe=(pr.cpu()-rows['patch_both_p']).abs().max().item()
        assert ae==0 and pe==0,(ae,pe)
        delta=rows['patch_both_ap']-rows['baseline_ap'];labs=rows['labels']
        counts=torch.bincount(labs,minlength=len(classes)).float()
        sums=torch.zeros_like(counts).scatter_add_(0,labs,delta)
        sample=torch.randint(len(classes),(10000,len(classes)),generator=torch.Generator().manual_seed(42))
        boots=100*sums[sample].sum(1)/counts[sample].sum(1)
        result[split]=dict(replay_max_ap_error=ae,replay_max_precision_error=pe,class_bootstrap_95ci=boots.quantile(torch.tensor([.025,.975])).tolist())
    result['source_hashes_verified']=True
    result['verify_source_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (O/'verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))

if __name__=='__main__':main()
