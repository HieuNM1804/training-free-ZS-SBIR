"""Kaggle-only partial FreeCP control; all model parameters remain frozen."""
import json,sys,hashlib,time
from pathlib import Path
import torch
from torch.utils.data import DataLoader
P=Path('/kaggle/working/clip-rank');O=P/'freecp-redundancy-sbir'
for d in ('projector-controls','residual-evidence-audit','contour-occupancy','register-mechanism-audit'):sys.path.insert(0,str(P/d))
from native_clip import build_model
from data import load,CK
from dataset import Images
from reader import read
from scoring import score_conditions

@torch.inference_mode()
def main(split):
    start=time.time();torch.set_num_threads(1);torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    paths,ql,q=load('sketch',classes);_,gl,g=load('photo',classes)
    ix=torch.randperm(len(q),generator=torch.Generator().manual_seed(42))[:768]
    paths=[paths[i] for i in ix];ql=ql[ix];q=q[ix].cuda();g=g.cuda()
    text=torch.load(P/'drawing.pt',weights_only=True).float().cuda()
    photo=torch.load(P/'photo.pt',weights_only=True).float().cuda()
    ck=torch.jit.load(CK,map_location='cpu');m=build_model(ck.state_dict()).cuda().float().eval();del ck
    m.requires_grad_(False)
    def digest():
        h=hashlib.sha256()
        for p in m.parameters():h.update(p.detach().cpu().numpy().tobytes())
        return h.hexdigest()
    before=digest();zs=[];ss=[];nulls=[];error=None
    for batch in DataLoader(Images(paths),batch_size=32,num_workers=2):
        batch=batch.cuda();zv=[];sv=[];nv=[]
        for x in (batch,batch.flip([-1])):
            z,s,n=read(m,x,text);zv.append(z.cpu());sv.append(s.cpu());nv.append(n.cpu())
            if error is None:
                native=torch.nn.functional.normalize(m.encode_image(x).float(),dim=1)
                error=(z-native).abs().max().item();assert error<1e-5,error
        zs.append(torch.stack(zv,1));ss.append(torch.stack(sv,1));nulls.append(torch.stack(nv,1))
    assert before==digest() and not torch.is_grad_enabled()
    assert all(not p.requires_grad and p.grad is None for p in m.parameters())
    report,rows=score_conditions(q,g,ql,gl,text,photo,torch.cat(zs).cuda(),torch.cat(ss).cuda(),torch.cat(nulls).cuda(),split)
    rows.update(indices=ix,labels=ql)
    O.mkdir(exist_ok=True);f=O/(split+'.pt');torch.save(rows,f)
    report.update(split=split,novelty='low; partial FreeCP redundancy adaptation',no_gradients_or_training=True,parameter_sha256=before,identity_error=error,seconds=time.time()-start,evidence_sha256=hashlib.sha256(f.read_bytes()).hexdigest())
    (O/(split+'.json')).write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)

if __name__=='__main__':main(sys.argv[1])
