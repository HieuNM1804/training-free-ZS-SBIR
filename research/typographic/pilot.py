"""Frozen factorial visual-word intervention, executed on Kaggle only."""
import sys,json,time,hashlib
from pathlib import Path
import torch
from torch.nn.functional import normalize
from torch.utils.data import DataLoader
P=Path('/kaggle/working/clip-rank');O=P/'typographic-interaction-control'
for d in ('projector-controls','residual-evidence-audit','contour-occupancy','register-mechanism-audit'):sys.path.insert(0,str(P/d))
from native_clip import build_model
from data import CK,load
from dataset import Images
sys.path.insert(0,str(O))
from render import panels,frame,combine,normalize_pixels
from scoring import finish
from inference import measure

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
    before=digest();t=torch.load(P/'drawing.pt',weights_only=True).float().cuda()
    words=json.loads((P/'words.json').read_text());strips={};wordz={};meta={}
    blank=torch.ones(1,3,224,224,device='cuda');blankz=normalize(m.encode_image(normalize_pixels(blank)),dim=-1)
    for name,perm in (('real',False),('scrambled',True)):
        strips[name],meta[name]=panels(words,perm);strips[name]=strips[name].cuda()
        wordz[name]=torch.cat([normalize(m.encode_image(combine(blank.expand(len(s),-1,-1,-1),s[:,None])),dim=-1) for s in strips[name].split(64)])
    classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    paths,ql,q=load('sketch',classes);_,gl,g=load('photo',classes)
    ix=torch.randperm(len(q),generator=torch.Generator().manual_seed(42))[:256]
    paths=[paths[i] for i in ix];q=q[ix];ql=ql[ix]
    qb=(100*q.cuda()@t.T).softmax(-1).mean(1);nominees=qb.topk(16,dim=1).indices
    out={};off=0
    for x in DataLoader(Images(paths),batch_size=8,num_workers=2,pin_memory=True):
        x=x.cuda();ids=nominees[off:off+len(x)]
        values=measure(m,x,ids,t,strips,wordz,blankz)
        for k,v in values.items():out.setdefault(k,[]).append(v.cpu())
        off+=len(x)
        if off%64==0:print('encoded',off,'seconds',time.time()-start,flush=True)
    assert digest()==before and not torch.is_grad_enabled()
    assert all(not a.training for a in m.modules()) and all(p.grad is None and not p.requires_grad for p in m.parameters())
    checks=dict(parameter_sha256=before,seconds_encoding=time.time()-start,word_top1={k:float(((z@t.T).argmax(1)==torch.arange(601,device='cuda')).float().mean()) for k,z in wordz.items()})
    finish(split,ix,ql,gl,q,g,t,nominees,{k:torch.cat(v) for k,v in out.items()},checks,meta)

if __name__=='__main__':main(sys.argv[1])
