"""Low-novelty, query-independent TCA transfer on the existing Sketchy pilot."""
import json,sys,time,hashlib
from pathlib import Path
import torch
from torch.utils.data import DataLoader
P=Path('/kaggle/working/clip-rank');O=P/'tca-independent-sbir'
for d in ('projector-controls','residual-evidence-audit','contour-occupancy','register-mechanism-audit'):sys.path.insert(0,str(P/d))
from native_clip import build_model
from data import load,evaluate,summary,CK
from dataset import Images
from condense import encode

@torch.inference_mode()
def main(split):
    start=time.time();torch.set_num_threads(1);torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    paths,ql,q=load('sketch',classes);_,gl,g=load('photo',classes)
    ix=torch.randperm(len(q),generator=torch.Generator().manual_seed(42))[:768]
    paths=[paths[i] for i in ix];ql=ql[ix];q=q[ix].cuda();g=g.cuda()
    text=torch.load(P/'drawing.pt',weights_only=True).float().cuda()
    photo=torch.load(P/'photo.pt',weights_only=True).float().cuda()
    gallery=(100*g@photo.T).softmax(1)
    base=evaluate((100*q@text.T).softmax(2).mean(1),gallery,ql,gl,split)
    ck=torch.jit.load(CK,map_location='cpu');m=build_model(ck.state_dict()).cuda().eval();del ck
    m=m.float();m.requires_grad_(False)
    digest=lambda:hashlib.sha256(b''.join(p.detach().cpu().numpy().tobytes() for p in m.parameters())).hexdigest()
    before=digest();configs=[('native',0.)]+[(mode,rate) for mode in ('tca','evit','permuted') for rate in (.1,.2)]
    features={str(c):[] for c in configs};counts={};identity=None
    for batch in DataLoader(Images(paths),batch_size=32,num_workers=2,pin_memory=True):
        x=batch.cuda().float()
        if identity is None:
            native=torch.nn.functional.normalize(m.encode_image(x).float(),dim=1)
            identity=(encode(m,x)[0]-native).abs().max().item();assert identity<.003
        for mode,rate in configs:
            a,n=encode(m,x,mode,rate);b,_=encode(m,x.flip([-1]),mode,rate)
            features[str((mode,rate))].append(torch.stack((a,b),1).cpu());counts[str((mode,rate))]=n
    assert before==digest() and not torch.is_grad_enabled()
    assert all(not p.requires_grad and p.grad is None for p in m.parameters())
    out={'split':split,'queries':len(ix),'gallery':len(g),'baseline':summary(*base),'identity_error':identity,'parameter_sha256':before,'precision':'float32, TF32 disabled','no_gradient_or_training':True,'novelty':'low; isolated TCA token condensation without online cache','conditions':{}}
    rows={'indices':ix,'labels':ql,'baseline_ap':base[0],'baseline_p':base[1]}
    for key,parts in features.items():
        z=torch.cat(parts).cuda();ap,pr=evaluate((100*z@text.T).softmax(2).mean(1),gallery,ql,gl,split)
        out['conditions'][key]=dict(**summary(ap,pr,base[0]),token_counts=counts[key]);rows[key+'_ap']=ap;rows[key+'_p']=pr
        print(key,out['conditions'][key],flush=True)
    O.mkdir(exist_ok=True);dest=O/(split+'.pt');torch.save(rows,dest)
    out['seconds']=time.time()-start;out['evidence_sha256']=hashlib.sha256(dest.read_bytes()).hexdigest()
    (O/(split+'.json')).write_text(json.dumps(out,indent=2))

if __name__=='__main__':main(sys.argv[1])
