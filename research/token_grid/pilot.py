"""Diagnostic token-grid experiment, no training, gradients or new checkpoint."""
import json,sys,time,hashlib
from pathlib import Path
import torch
from torch.utils.data import DataLoader
P=Path('/kaggle/working/clip-rank');O=P/'token-grid-identification'
for d in ('projector-controls','residual-evidence-audit','contour-occupancy'):sys.path.insert(0,str(P/d))
from native_clip import build_model
from data import load,evaluate,summary,CK
from dataset import ResolutionViews
from encoder import encode

@torch.inference_mode()
def main(split):
    start=time.time();torch.set_num_threads(1);torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    paths,ql,q=load('sketch',classes);_,gl,g=load('photo',classes)
    ix=torch.randperm(len(q),generator=torch.Generator().manual_seed(42))[:768]
    paths=[paths[i] for i in ix];ql=ql[ix];q=q[ix].cuda();g=g.cuda()
    draw=torch.load(P/'drawing.pt',weights_only=True).float().cuda()
    photo=torch.load(P/'photo.pt',weights_only=True).float().cuda()
    gallery=(100*g@photo.T).softmax(1)
    base=evaluate((100*q@draw.T).softmax(2).mean(1),gallery,ql,gl,split)
    ck=torch.jit.load(CK,map_location='cpu');m=build_model(ck.state_dict()).cuda().float().eval();del ck
    m.requires_grad_(False)
    def digest():
        h=hashlib.sha256()
        for p in m.parameters():h.update(p.detach().cpu().numpy().tobytes())
        return h.hexdigest()
    before=digest();features={};identity=None
    for batch in DataLoader(ResolutionViews(paths),batch_size=16,num_workers=2):
        for name,x in batch.items():
            x=x.cuda()
            if name=='native224' and identity is None:
                native=torch.nn.functional.normalize(m.encode_image(x).float(),dim=1)
                identity=(native-encode(m,x)).abs().max().item();assert identity<1e-6
            z=torch.stack((encode(m,x),encode(m,x.flip([-1]))),1)
            features.setdefault(name,[]).append(z.cpu())
    assert before==digest() and not torch.is_grad_enabled()
    assert all(not p.requires_grad and p.grad is None for p in m.parameters())
    report={'split':split,'queries':len(ix),'gallery':len(g),'baseline':summary(*base),'identity_error':identity,'parameter_sha256':before,'diagnostic_only':True,'conditions':{}}
    rows={'indices':ix,'labels':ql,'baseline_ap':base[0],'baseline_p':base[1]}
    for name,parts in features.items():
        z=torch.cat(parts).cuda();ap,pr=evaluate((100*z@draw.T).softmax(2).mean(1),gallery,ql,gl,split)
        report['conditions'][name]=summary(ap,pr,base[0]);rows[name+'_ap']=ap;rows[name+'_p']=pr
        print(name,report['conditions'][name],flush=True)
    O.mkdir(exist_ok=True);f=O/(split+'.pt');torch.save(rows,f)
    report['seconds']=time.time()-start;report['evidence_sha256']=hashlib.sha256(f.read_bytes()).hexdigest()
    (O/(split+'.json')).write_text(json.dumps(report,indent=2))

if __name__=='__main__':main(sys.argv[1])
