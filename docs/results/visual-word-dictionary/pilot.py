"""Frozen visual-word dictionary encoding, Kaggle only."""
import sys,json,time,hashlib
from pathlib import Path
import torch
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');O=P/'visual-word-dictionary-diagnosis'
for d in ('projector-controls','residual-evidence-audit','contour-occupancy'):
    sys.path.insert(0,str(P/d))
from native_clip import build_model
from data import CK
sys.path.insert(0,str(O))
from render import rendered_bank
from scoring import finish

@torch.inference_mode()
def main(split):
    assert Path('/kaggle/working').is_dir();begin=time.time();torch.set_num_threads(1)
    torch.manual_seed(42);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    words=json.loads((P/'words.json').read_text());assert len(words)==601
    ck=torch.jit.load(CK,map_location='cpu');m=build_model(ck.state_dict()).cuda().float().eval();del ck
    m.requires_grad_(False)
    def digest():
        h=hashlib.sha256()
        for p in m.parameters():h.update(p.cpu().numpy().tobytes())
        return h.hexdigest()
    before=digest();banks={};meta={}
    for condition in ('words','permuted'):
        images,meta[condition]=rendered_bank(words,condition=='permuted')
        bank=torch.cat([normalize(m.encode_image(x.cuda()),dim=1).cpu() for x in images.split(64)])
        assert torch.isfinite(bank).all();banks[condition]=bank
        if condition=='words':
            replay=normalize(m.encode_image(images[:3].cuda()),dim=1).cpu()
            error=(replay-bank[:3]).abs().max().item();assert error<1e-5
    assert before==digest() and not torch.is_grad_enabled()
    assert all(not x.training for x in m.modules())
    assert all(p.grad is None and not p.requires_grad for p in m.parameters())
    checks=dict(parameter_sha256=before,batch_replay_max_error=error,seconds_encoding=time.time()-begin)
    finish(split,banks,meta,checks)

if __name__=='__main__':main(sys.argv[1])
