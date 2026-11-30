"""Kaggle-only algebraic feasibility diagnostic; no retrieval tuning."""
import sys,json,hashlib,time
from pathlib import Path
import torch
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');O=P/'semantic-preimage-feasibility'
for d in ('projector-controls','residual-evidence-audit','contour-occupancy','register-mechanism-audit','counterfactual-concept-probing'):
    sys.path.insert(0,str(P/d))
from native_clip import build_model
from data import load,CK
from dataset import Images
from reader import Reader
sys.path.insert(0,str(O))
from geometry import Preimage

@torch.inference_mode()
def main():
    assert P.is_dir();start=time.time();torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    ck=torch.jit.load(CK,map_location='cpu');m=build_model(ck.state_dict()).cuda().float().eval();del ck
    m.requires_grad_(False)
    def digest():
        h=hashlib.sha256()
        for p in m.parameters():h.update(p.cpu().numpy().tobytes())
        return h.hexdigest()
    before=digest();state={}
    def capture(module,args):state['tokens']=args[0].permute(1,0,2)
    hook=m.visual.transformer.resblocks[-1].register_forward_pre_hook(capture)
    classes=json.loads((P/'sketchy/classes.json').read_text())['sketchy_1'];report={}
    for role in ('sketch','photo'):
        paths,_,_=load(role,classes);ix=torch.randperm(len(paths),generator=torch.Generator().manual_seed(42))[:3]
        dataset=Images([paths[i] for i in ix]);x=torch.stack([dataset[i] for i in range(3)]).cuda()
        m.encode_image(x);tokens=state['tokens'];cls=tokens[:,0]
        t=torch.load(P/('drawing.pt' if role=='sketch' else 'photo.pt'),weights_only=True).float().cuda()
        solver=Preimage(m.visual,t);donor,meta=solver.donors(cls)
        raw=m.visual.ln_post(donor)@m.visual.proj
        expected=meta['alpha'][:,:,None]*t.double()[None]
        relative=float(((raw.double()-expected).norm(dim=-1)/expected.norm(dim=-1)).max())
        cosine=(normalize(raw,dim=-1)*t[None]).sum(-1)
        old=Reader(m.visual,t);approx=old.donors(cls)
        ac=(normalize(m.visual.ln_post(approx)@m.visual.proj,dim=-1)*t[None]).sum(-1)
        assert relative<1e-4 and cosine.min()>.99999,(relative,cosine.min())
        report[role]=dict(indices=ix.tolist(),rank=solver.rank,relative_output_error=relative,exact_min_cosine=float(cosine.min()),exact_mean_cosine=float(cosine.mean()),approximate_mean_cosine=float(ac.mean()),alpha_min=float(meta['alpha'].min()),alpha_max=float(meta['alpha'].max()),unit_output_fraction=float(meta['unit_output_fraction']),min_remaining=float(meta['min_remaining']))
    hook.remove();assert digest()==before and not torch.is_grad_enabled()
    assert all(not x.training for x in m.modules()) and all(p.grad is None and not p.requires_grad for p in m.parameters())
    report.update(parameter_sha256=before,seconds=time.time()-start,diagnostic_only=True)
    (O/'audit.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))

if __name__=='__main__':main()
