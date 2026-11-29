"""Cache frozen CALIP logits for independent sketch and gallery samples."""
import json,sys,time,hashlib
from pathlib import Path
import torch
from torch.utils.data import DataLoader
P=Path('/kaggle/working/clip-rank');O=P/'calip-sbir-control'
for d in ('projector-controls','residual-evidence-audit','contour-occupancy','register-mechanism-audit'):sys.path.insert(0,str(P/d))
from native_clip import build_model
from data import load,CK
from dataset import Images
from readout import CalipReader

@torch.inference_mode()
def main(split):
    begin=time.time();torch.set_num_threads(1);torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    qp,ql,q=load('sketch',classes);gp,gl,g=load('photo',classes)
    ix=torch.randperm(len(q),generator=torch.Generator().manual_seed(42))[:768]
    qp=[qp[i] for i in ix];ql=ql[ix]
    text=torch.load(P/'drawing.pt',weights_only=True).float().cuda()
    photo=torch.load(P/'photo.pt',weights_only=True).float().cuda()
    ck=torch.jit.load(CK,map_location='cpu');m=build_model(ck.state_dict()).cuda().float().eval();del ck
    m.requires_grad_(False)
    def digest():
        h=hashlib.sha256()
        for p in m.parameters():h.update(p.detach().cpu().numpy().tobytes())
        return h.hexdigest()
    before=digest();reader=CalipReader(m);errors=[]
    def encode(paths,bank,flip):
        rows=[]
        for x in DataLoader(Images(paths),batch_size=64,num_workers=2):
            x=x.cuda();views=[]
            for view in ((x,x.flip([-1])) if flip else (x,)):
                values,error=reader(view,bank);errors.append(error);views.append(values.cpu())
            rows.append(torch.stack(views,1))
        return torch.cat(rows)
    query=encode(qp,text,True);print('queries complete',flush=True)
    gallery=encode(gp,photo,False);print('gallery complete',flush=True)
    assert max(errors)<1e-5 and before==digest()
    assert not torch.is_grad_enabled() and all(not p.requires_grad and p.grad is None for p in m.parameters())
    O.mkdir(exist_ok=True);f=O/(split+'-logits.pt')
    torch.save({'query':query,'gallery':gallery,'indices':ix,'query_labels':ql,'gallery_labels':gl},f)
    report={'split':split,'queries':len(qp),'gallery':len(gp),'identity_error':max(errors),'parameter_sha256':before,'no_gradients_or_training':True,'seconds':time.time()-begin,'logits_sha256':hashlib.sha256(f.read_bytes()).hexdigest()}
    (O/(split+'-cache.json')).write_text(json.dumps(report,indent=2));reader.close()

if __name__=='__main__':main(sys.argv[1])
