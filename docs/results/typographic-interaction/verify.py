"""Replay every reported posterior through KD on Kaggle."""
import sys,json,hashlib
from pathlib import Path
import torch
P=Path('/kaggle/working/clip-rank');O=P/'typographic-interaction-control'
sys.path.insert(0,str(P/'contour-occupancy'));sys.path.insert(0,str(O))
from data import load,evaluate
from verify_render import verify_render

@torch.inference_mode()
def main():
    assert P.is_dir();torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    manifest=json.loads((O/'source-manifest.json').read_text())
    assert all(hashlib.sha256((O/n).read_bytes()).hexdigest()==h for n,h in manifest.items())
    result={}
    for split in ('sketchy_1','sketchy_2'):
        r=json.loads((O/(split+'.json')).read_text());path=O/(split+'.pt')
        assert hashlib.sha256(path.read_bytes()).hexdigest()==r['evidence_sha256']
        rows=torch.load(path,weights_only=True);posts=torch.load(O/(split+'-posteriors.pt'),weights_only=True)
        classes=json.loads((P/'sketchy/classes.json').read_text())[split]
        _,ql,q=load('sketch',classes);_,gl,g=load('photo',classes)
        ix=torch.randperm(len(q),generator=torch.Generator().manual_seed(42))[:256]
        assert torch.equal(ix,rows['indices']) and torch.equal(ql[ix],rows['labels'])
        t=torch.load(P/'drawing.pt',weights_only=True).float().cuda()
        u=torch.load(P/'photo.pt',weights_only=True).float().cuda()
        nominees=(100*q[ix].cuda()@t.T).softmax(-1).mean(1).topk(16,dim=1).indices.cpu()
        assert torch.equal(nominees,rows['nominees'])
        gp=(100*g.cuda()@u.T).softmax(-1);errors={}
        for name,post in posts.items():
            ap,pr=evaluate(post.cuda(),gp,ql[ix],gl,split)
            ae=float((ap-rows[name+'_ap']).abs().max());pe=float((pr-rows[name+'_p']).abs().max())
            assert ae==0 and pe==0;errors[name]=[ae,pe]
            mask=torch.zeros_like(post,dtype=torch.bool).scatter_(1,nominees,True)
            assert post[~mask].abs().max()==0
        result[split]=dict(replay_errors=errors,nominees_verified=True,support_verified=True)
    result['render_checks']=verify_render()
    result.update(source_hashes_verified=True,verify_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (O/'verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))

if __name__=='__main__':main()
