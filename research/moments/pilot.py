"""Gallery-only hidden moment estimation and independent sketch inference."""
import sys,json,time,hashlib
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');O=P/'hidden-moment-transfer'
for d in ('projector-controls','residual-evidence-audit','contour-occupancy','register-mechanism-audit'):sys.path.insert(0,str(P/d))
from native_clip import build_model
from data import load,evaluate,summary,CK
from dataset import Images
from intervention import HiddenMoments

@torch.inference_mode()
def main(split):
    begin=time.time();torch.set_num_threads(1);torch.manual_seed(42)
    classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    paths,ql,q=load('sketch',classes);gp,gl,g=load('photo',classes)
    ix=torch.randperm(len(q),generator=torch.Generator().manual_seed(42))[:768]
    paths=[paths[i] for i in ix];ql=ql[ix];q=q[ix].cuda();g=g.cuda()
    drawing=torch.load(P/'drawing.pt',weights_only=True).float().cuda()
    photo=torch.load(P/'photo.pt',weights_only=True).float().cuda()
    gallery=(100*g@photo.T).softmax(1)
    base=evaluate((100*q@drawing.T).softmax(2).mean(1),gallery,ql,gl,split)
    ck=torch.jit.load(CK,map_location='cpu');m=build_model(ck.state_dict()).cuda().eval();del ck
    m.requires_grad_(False);op=HiddenMoments(m)
    refs=torch.randperm(len(gp),generator=torch.Generator().manual_seed(42))[:512]
    for x in DataLoader(Images([gp[i] for i in refs]),batch_size=64,num_workers=2):m.encode_image(x.cuda().half())
    op.freeze()
    configs=[('native',0),('identity',0)]+[(mode,j) for mode in ('all','patch') for j in (0,3,6,9)]
    features={f'{mode}-{j}':[] for mode,j in configs}
    for x in DataLoader(Images(paths),batch_size=64,num_workers=2,pin_memory=True):
        x=x.cuda().half()
        for mode,j in configs:
            op.set(mode,j)
            z=torch.stack([normalize(m.encode_image(v).float(),dim=1) for v in (x,x.flip([-1]))],1)
            features[f'{mode}-{j}'].append(z.cpu())
    error=(torch.cat(features['native-0'])-torch.cat(features['identity-0'])).abs().max().item()
    assert error<.001,error
    report={'split':split,'queries':len(ix),'gallery':len(g),'baseline':summary(*base),'identity_error':error,'prior_art_diagnostic':True,'conditions':{}}
    evidence={'indices':ix,'gallery_reference_indices':refs,'baseline_ap':base[0],'baseline_p':base[1]}
    for name,rows in features.items():
        z=torch.cat(rows).cuda();ap,pr=evaluate((100*z@drawing.T).softmax(2).mean(1),gallery,ql,gl,split)
        report['conditions'][name]=summary(ap,pr,base[0]);evidence[name+'_ap']=ap;evidence[name+'_p']=pr
        print(name,report['conditions'][name],flush=True)
    O.mkdir(exist_ok=True);dest=O/f'{split}.pt';torch.save(evidence,dest)
    report['seconds']=time.time()-begin;report['evidence_sha256']=hashlib.sha256(dest.read_bytes()).hexdigest()
    (O/f'{split}.json').write_text(json.dumps(report,indent=2));op.close()

if __name__=='__main__':main(sys.argv[1])
