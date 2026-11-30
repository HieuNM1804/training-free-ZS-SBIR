"""Kaggle-only frozen concept intervention pilot."""
import sys,json,time,hashlib
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');O=P/'exact-concept-probing'
for d in ('projector-controls','residual-evidence-audit','contour-occupancy','register-mechanism-audit'):
    sys.path.insert(0,str(P/d))
from native_clip import build_model
from data import CK,load
from dataset import Images
sys.path.insert(0,str(O))
from reader import Reader
from checks import check_reader
from scoring import finish

@torch.inference_mode()
def main(split):
    assert P.is_dir();start=time.time();torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    ck=torch.jit.load(CK,map_location='cpu');m=build_model(ck.state_dict()).cuda().float().eval();del ck
    m.requires_grad_(False)
    def digest():
        h=hashlib.sha256()
        for p in m.parameters():h.update(p.cpu().numpy().tobytes())
        return h.hexdigest()
    before=digest();t=torch.load(P/'drawing.pt',weights_only=True).float().cuda()
    reader=Reader(m.visual,t);state={}
    def capture(module,args):state['tokens']=args[0].permute(1,0,2)
    hook=m.visual.transformer.resblocks[-1].register_forward_pre_hook(capture)
    mean=torch.tensor([.48145466,.4578275,.40821073],device='cuda')[None,:,None,None]
    std=torch.tensor([.26862954,.26130258,.27577711],device='cuda')[None,:,None,None]
    white=(torch.ones(1,3,224,224,device='cuda')-mean)/std
    white_feature=normalize(m.encode_image(white),dim=-1);blank=state['tokens'].clone()
    classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    paths,ql,q=load('sketch',classes);_,gl,g=load('photo',classes)
    ix=torch.randperm(len(q),generator=torch.Generator().manual_seed(42))[:256]
    paths=[paths[i] for i in ix];q=q[ix];ql=ql[ix];outputs={};checks={};count=0
    for x in DataLoader(Images(paths),batch_size=16,num_workers=2,pin_memory=True):
        x=x.cuda();views={}
        for image in (x,x.flip([-1])):
            z=normalize(m.encode_image(image),dim=-1);tokens=state['tokens']
            if not checks:checks=check_reader(reader,tokens[:3],blank)
            primary,permuted=reader.evidence(tokens,blank)
            scores=dict(native=z@t.T,concept_evidence=primary,permuted_concepts=permuted,native_blank_contrast=(z-white_feature)@t.T)
            for name,logits in scores.items():views.setdefault(name,[]).append((100*logits).softmax(-1).cpu())
        for name,values in views.items():outputs.setdefault(name,[]).append(torch.stack(values).mean(0))
        count+=len(x);print('encoded',count,'seconds',time.time()-start,flush=True)
    hook.remove();assert digest()==before and not torch.is_grad_enabled()
    assert all(not a.training for a in m.modules())
    assert all(p.grad is None and not p.requires_grad for p in m.parameters())
    checks.update(parameter_sha256=before,seconds_encoding=time.time()-start,all_donors_min_cosine=reader.min_cosine,all_donors_max_mean_error=reader.max_mean_error,all_donors_max_std_error=reader.max_std_error)
    finish(split,ix,ql,gl,q,g,t,{k:torch.cat(v) for k,v in outputs.items()},checks)

if __name__=='__main__':main(sys.argv[1])
