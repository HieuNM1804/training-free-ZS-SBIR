"""Kaggle-only replay and cross-process dictionary consistency."""
import sys,json,hashlib
from pathlib import Path
import torch
P=Path('/kaggle/working/clip-rank');O=P/'visual-word-dictionary-diagnosis'
sys.path.insert(0,str(P/'contour-occupancy'))
from data import load,evaluate

@torch.inference_mode()
def main():
    assert Path('/kaggle/working').is_dir();torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    manifest=json.loads((O/'source-manifest.json').read_text())
    assert all(hashlib.sha256((O/n).read_bytes()).hexdigest()==h for n,h in manifest.items())
    result={};reference=None;rendering=None
    for split in ('sketchy_1','sketchy_2'):
        r=json.loads((O/(split+'.json')).read_text());path=O/(split+'.pt')
        assert hashlib.sha256(path.read_bytes()).hexdigest()==r['evidence_sha256']
        rows=torch.load(path,weights_only=True,map_location='cpu')
        banks=torch.load(O/(split+'-banks.pt'),weights_only=True,map_location='cpu')
        meta=json.loads((O/(split+'-rendering.json')).read_text())
        if reference is not None:
            assert all(torch.equal(reference[k],banks[k]) for k in banks)
            assert meta==rendering
        reference=banks;rendering=meta
        classes=json.loads((P/'sketchy/classes.json').read_text())[split]
        _,ql,q=load('sketch',classes);_,gl,g=load('photo',classes)
        ix=torch.randperm(len(q),generator=torch.Generator().manual_seed(42))[:768]
        assert torch.equal(ix,rows['indices']) and torch.equal(ql[ix],rows['labels'])
        errors={}
        for name,bank in banks.items():
            b=bank.cuda();qp=(100*q[ix].cuda()@b.T).softmax(-1).mean(1)
            gp=(100*g.cuda()@b.T).softmax(-1)
            ap,pr=evaluate(qp,gp,ql[ix],gl,split)
            ae=(ap.cpu()-rows[name+'_ap']).abs().max().item()
            pe=(pr.cpu()-rows[name+'_p']).abs().max().item()
            assert ae==0 and pe==0,(ae,pe);errors[name]=[ae,pe]
        result[split]=dict(replay_max_errors=errors)
    result.update(source_hashes_verified=True,cross_process_banks_identical=True,rendered_images_identical=True)
    result['verify_source_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (O/'verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))

if __name__=='__main__':main()
