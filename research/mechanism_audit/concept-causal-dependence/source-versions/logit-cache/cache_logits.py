"""Cache counterfactual logits once, before calibration of the same mechanism."""
import sys,json,time,hashlib
from pathlib import Path
import torch
from torch.utils.data import DataLoader
P=Path('/kaggle/working/clip-rank');O=P/'concept-causal-dependence'
for d in ('projector-controls','residual-evidence-audit','contour-occupancy','register-mechanism-audit'):sys.path.insert(0,str(P/d))
from native_clip import build_model
from data import load,CK
from dataset import Images
from reader import ConceptDependence

@torch.inference_mode()
def main(split):
    begin=time.time();torch.set_num_threads(1);torch.manual_seed(42)
    classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    qp,ql,q=load('sketch',classes);gp,pl,p=load('photo',classes)
    ix=torch.randperm(len(q),generator=torch.Generator().manual_seed(42))[:768]
    qp=[qp[i] for i in ix]
    drawing=torch.load(P/'drawing.pt',weights_only=True).float().cuda()
    photo=torch.load(P/'photo.pt',weights_only=True).float().cuda()
    ck=torch.jit.load(CK,map_location='cpu');m=build_model(ck.state_dict()).cuda().eval();del ck
    m.requires_grad_(False);reader=ConceptDependence(m,drawing,photo,topk=64,count=32)
    error=reader.verify_empty(Images(qp)[0][None].cuda().half(),drawing)
    assert error<.001,error
    def encode(paths,text,flip):
        logits=[];native=[]
        for x in DataLoader(Images(paths),batch_size=8,num_workers=2,pin_memory=True):
            x=x.cuda().half();lv=[];nv=[]
            for view in ((x,x.flip([-1])) if flip else (x,)):
                lv.append(reader.read(view,text).cpu());nv.append(reader.native_scores.cpu())
            logits.append(torch.stack(lv,1));native.append(torch.stack(nv,1))
        return {'causal':torch.cat(logits),'native':torch.cat(native)}
    a=encode(qp,drawing,True);print('query complete',flush=True)
    b=encode(gp,photo,False);print('gallery complete',flush=True)
    dest=O/f'{split}-logits.pt'
    torch.save({'query':a,'gallery':b,'indices':ix,'empty_error':error},dest)
    report={'split':split,'queries':len(qp),'gallery':len(gp),'seconds':time.time()-begin,'sha256':hashlib.sha256(dest.read_bytes()).hexdigest(),'empty_error':error}
    (O/f'{split}-cache.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True);reader.close()

if __name__=='__main__':main(sys.argv[1])
