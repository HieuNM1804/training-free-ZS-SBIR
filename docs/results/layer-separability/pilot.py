"""Read-only layer features for a label-assisted diagnostic, Kaggle only."""
import sys,json,hashlib,time
from pathlib import Path
import torch
from torch.nn.functional import normalize
from torch.utils.data import DataLoader
P=Path('/kaggle/working/clip-rank');O=P/'layer-domain-separability-audit'
for d in ('projector-controls','residual-evidence-audit','contour-occupancy','register-mechanism-audit'):
    sys.path.insert(0,str(P/d))
from native_clip import build_model
from data import load,CK
from dataset import Images
sys.path.insert(0,str(O))
from analysis import analyze

@torch.inference_mode()
def main(split):
    assert Path('/kaggle/working').is_dir();start=time.time();torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    ck=torch.jit.load(CK,map_location='cpu');m=build_model(ck.state_dict()).cuda().float().eval();del ck
    m.requires_grad_(False)
    def digest():
        h=hashlib.sha256()
        for p in m.parameters():h.update(p.cpu().numpy().tobytes())
        return h.hexdigest()
    before=digest();state={};handles=[]
    for j,block in enumerate(m.visual.transformer.resblocks):
        def capture(module,args,out,j=j):
            state['block_%02d_cls'%j]=normalize(out[0],dim=-1)
            state['block_%02d_patch_mean'%j]=normalize(out[1:].mean(0),dim=-1)
        handles.append(block.register_forward_hook(capture))
    classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    saved={};checks={}
    for role,n,bankname in (('sketch',768,'drawing'),('photo',2048,'photo')):
        paths,labels,cache=load(role,classes)
        ix=torch.randperm(len(paths),generator=torch.Generator().manual_seed(42))[:n]
        bank=torch.load(P/(bankname+'.pt'),weights_only=True).float().cuda()
        features={};paths=[paths[i] for i in ix]
        for x in DataLoader(Images(paths),batch_size=64,num_workers=2,pin_memory=True):
            z=normalize(m.encode_image(x.cuda()),dim=-1)
            state['native']=z;state['semantic']=(100*z@bank.T).softmax(-1)
            for k,v in state.items():features.setdefault(k,[]).append(v.cpu())
        features={k:torch.cat(v) for k,v in features.items()}
        reference=cache[ix,0] if role=='sketch' else cache[ix]
        checks[role+'_cache_error']=float((features['native']-reference).abs().max())
        saved[role]=dict(features=features,labels=labels[ix],indices=ix)
    for h in handles:h.remove()
    assert digest()==before and not torch.is_grad_enabled()
    assert all(not x.training for x in m.modules())
    assert all(p.grad is None and not p.requires_grad for p in m.parameters())
    checks.update(parameter_sha256=before,seconds_encoding=time.time()-start)
    torch.save(saved,O/(split+'-features.pt'))
    analyze(split,saved,checks)

if __name__=='__main__':main(sys.argv[1])
