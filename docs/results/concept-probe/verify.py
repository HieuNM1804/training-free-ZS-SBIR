"""Kaggle replay of preserved concept-probe posteriors and fixed indices."""
import sys,json,hashlib
from pathlib import Path
import torch
P=Path('/kaggle/working/clip-rank');O=P/'counterfactual-concept-probing'
sys.path.insert(0,str(P/'contour-occupancy'))
from data import load,evaluate

@torch.inference_mode()
def main():
    assert P.is_dir();torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    manifest=json.loads((O/'source-manifest.json').read_text())
    assert all(hashlib.sha256((O/n).read_bytes()).hexdigest()==h for n,h in manifest.items())
    result={}
    for split in ('sketchy_1','sketchy_2'):
        r=json.loads((O/(split+'.json')).read_text());path=O/(split+'.pt')
        assert hashlib.sha256(path.read_bytes()).hexdigest()==r['evidence_sha256']
        rows=torch.load(path,weights_only=True,map_location='cpu')
        posts=torch.load(O/(split+'-posteriors.pt'),weights_only=True,map_location='cpu')
        classes=json.loads((P/'sketchy/classes.json').read_text())[split]
        _,ql,q=load('sketch',classes);_,gl,g=load('photo',classes)
        ix=torch.randperm(len(q),generator=torch.Generator().manual_seed(42))[:256]
        assert torch.equal(ix,rows['indices']) and torch.equal(ql[ix],rows['labels'])
        u=torch.load(P/'photo.pt',weights_only=True).float().cuda();gp=(100*g.cuda()@u.T).softmax(-1)
        errors={}
        for name,post in posts.items():
            assert torch.isfinite(post).all() and (post>=0).all()
            assert (post.sum(-1)-1).abs().max()<1e-5
            ap,pr=evaluate(post.cuda(),gp,ql[ix],gl,split)
            ae=float((ap.cpu()-rows[name+'_ap']).abs().max());pe=float((pr.cpu()-rows[name+'_p']).abs().max())
            assert ae==0 and pe==0;errors[name]=[ae,pe]
        result[split]=dict(replay_errors=errors,query_indices_verified=True,posterior_sums_verified=True)
    result.update(source_hashes_verified=True,verify_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (O/'verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))

if __name__=='__main__':main()
