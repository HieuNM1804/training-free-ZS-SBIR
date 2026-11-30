"""Resume scoring from completed frozen features; never re-encode images."""
import sys,json
from pathlib import Path
import torch
P=Path('/kaggle/working/clip-rank');O=P/'gallery-mirror-identification'
sys.path.insert(0,str(P/'contour-occupancy'));sys.path.insert(0,str(O))
from data import load
from scoring import finish

@torch.inference_mode()
def main(split):
    assert P.is_dir();torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    _,ql,q=load('sketch',classes);_,gl,g=load('photo',classes)
    ix=torch.randperm(len(q),generator=torch.Generator().manual_seed(42))[:768]
    saved=torch.load(O/(split+'-features.pt'),weights_only=True)
    assert torch.equal(saved['labels'],gl)
    old=O/'scoring-v1'/(split+'.json')
    checks=json.loads(old.read_text())['checks'] if old.is_file() else dict(original_frozen_assertions_completed_before_saved_features=True,original_encoding_duration_not_preserved=True,native_cache_max_error=float((saved['features'][:,0]-g).abs().max()))
    checks['resumed_from_saved_features']=True
    finish(split,ix,ql[ix],gl,q[ix],g,saved['features'],checks)

if __name__=='__main__':main(sys.argv[1])
