"""Independent forward-only sufficiency screen on frozen CLIP."""
import json,sys,time,hashlib
from pathlib import Path
import torch
from torch.utils.data import DataLoader
P=Path('/kaggle/working/clip-rank');O=P/'concept-sufficiency-restoration'
for d in ('projector-controls','residual-evidence-audit','contour-occupancy','register-mechanism-audit'):sys.path.insert(0,str(P/d))
from native_clip import build_model
from data import load,evaluate,summary,CK
from dataset import Images
from restoration import Restoration

@torch.inference_mode()
def main(split):
    begin=time.time();torch.set_num_threads(1);torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    paths,ql,q=load('sketch',classes);_,gl,g=load('photo',classes)
    ix=torch.randperm(len(q),generator=torch.Generator().manual_seed(42))[:768]
    paths=[paths[i] for i in ix];q=q[ix].cuda();ql=ql[ix];g=g.cuda()
    t=torch.load(P/'drawing.pt',weights_only=True).float().cuda()
    u=torch.load(P/'photo.pt',weights_only=True).float().cuda();gallery=(100*g@u.T).softmax(1)
    baseline=evaluate((100*q@t.T).softmax(2).mean(1),gallery,ql,gl,split)
    ck=torch.jit.load(CK,map_location='cpu');m=build_model(ck.state_dict()).cuda().float().eval();del ck
    m.requires_grad_(False)
    def digest():
        h=hashlib.sha256()
        for p in m.parameters():h.update(p.cpu().numpy().tobytes())
        return h.hexdigest()
    before=digest();reader=Restoration(m,t,u);errors=[];posteriors={}
    null_error=max((reader.tail(h)-f).abs().max().item() for h,a,f in reader.references.values())
    assert null_error<1e-5,null_error
    for x in DataLoader(Images(paths),batch_size=16,num_workers=2):
        x=x.cuda();views={}
        for v in (x,x.flip([-1])):
            ids,values,native,error=reader.read(v,t);errors.append(error)
            for name,score in values.items():
                logits=torch.full((len(x),len(t)),-torch.inf,device='cuda').scatter(1,ids,100*score)
                views.setdefault(name,[]).append(logits.softmax(1))
            logits=100*native@t.T
            views.setdefault('native',[]).append(logits.softmax(1))
            limited=torch.full_like(logits,-torch.inf).scatter(1,ids,logits.gather(1,ids))
            views.setdefault('top16',[]).append(limited.softmax(1))
        for name,parts in views.items():posteriors.setdefault(name,[]).append(torch.stack(parts).mean(0).cpu())
    assert before==digest() and not torch.is_grad_enabled()
    assert all(p.grad is None and not p.requires_grad for p in m.parameters())
    rows={'indices':ix,'labels':ql,'baseline_ap':baseline[0],'baseline_p':baseline[1]}
    report={'split':split,'baseline':summary(*baseline),'conditions':{},'null_error':null_error,'tail_error':max(errors),'parameter_sha256':before,'no_gradients_or_training':True}
    assert max(errors)<1e-5
    for name,parts in posteriors.items():
        ap,pr=evaluate(torch.cat(parts).cuda(),gallery,ql,gl,split)
        report['conditions'][name]=summary(ap,pr,baseline[0]);rows[name+'_ap']=ap;rows[name+'_p']=pr
        print(name,report['conditions'][name],flush=True)
    O.mkdir(exist_ok=True);f=O/(split+'.pt');torch.save(rows,f)
    report.update(seconds=time.time()-begin,evidence_sha256=hashlib.sha256(f.read_bytes()).hexdigest())
    (O/(split+'.json')).write_text(json.dumps(report,indent=2));reader.close()

if __name__=='__main__':main(sys.argv[1])
