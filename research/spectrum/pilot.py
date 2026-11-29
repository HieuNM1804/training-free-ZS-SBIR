"""Frozen spectral truncation control on a fixed pilot and the complete untouched gallery."""
import sys,json,time,hashlib
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');O=P/'value-spectrum-control'
for d in ('residual-evidence-audit','projector-controls','contour-occupancy','register-mechanism-audit'):
    sys.path.insert(0,str(P/d))
from native_clip import build_model
from data import load,evaluate,summary,CK
from dataset import Images
from intervention import ValueSpectrum

@torch.inference_mode()
def main(split):
    begin=time.time();torch.set_num_threads(1);torch.manual_seed(42)
    classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    paths,ql,q=load('sketch',classes);_,gl,g=load('photo',classes)
    ix=torch.randperm(len(q),generator=torch.Generator().manual_seed(42))[:768]
    paths=[paths[i] for i in ix];ql=ql[ix];q=q[ix].cuda();g=g.cuda()
    drawing=torch.load(P/'drawing.pt',weights_only=True).float().cuda()
    photo=torch.load(P/'photo.pt',weights_only=True).float().cuda()
    gallery=(100*g@photo.T).softmax(1)
    base=evaluate((100*q@drawing.T).softmax(2).mean(1),gallery,ql,gl,split)
    ck=torch.jit.load(CK,map_location='cpu');m=build_model(ck.state_dict()).cuda().eval();del ck
    m.requires_grad_(False);intervention=ValueSpectrum(m)
    mean=torch.tensor([.48145466,.4578275,.40821073],device='cuda')[None,:,None,None]
    std=torch.tensor([.26862954,.26130258,.27577711],device='cuda')[None,:,None,None]
    m.encode_image(((torch.ones(1,3,224,224,device='cuda')-mean)/std).half())
    configs=[('native',12),('leading64',9)]+[(mode+str(rank),layer) for mode in ('leading','random') for rank in (16,32,48) for layer in (6,9,10)]
    features={f'{mode}-{start}':[] for mode,start in configs}
    for x in DataLoader(Images(paths),batch_size=64,num_workers=2,pin_memory=True):
        x=x.cuda().half()
        for mode,start in configs:
            intervention.set('native' if mode=='native' else mode.rstrip('0123456789'),start,64 if mode=='native' else int(''.join(c for c in mode if c.isdigit())))
            z=torch.stack([normalize(m.encode_image(v).float(),dim=1) for v in (x,x.flip([-1]))],dim=1)
            features[f'{mode}-{start}'].append(z.cpu())
    native=torch.cat(features['native-12'])
    control=torch.cat(features['leading64-9'])
    error=(native-control).abs().max().item();assert error<.003,error
    report={'split':split,'queries':len(ix),'gallery':len(g),'seed':42,'diagnostic_only':True,'baseline':summary(*base),'full_rank_identity_error':error,'native_cache_max_error':(native-q.cpu()).abs().max().item(),'conditions':{},'retained_energy':intervention.energy,'prior_art_control':True}
    evidence={'indices':ix,'labels':ql,'baseline_ap':base[0],'baseline_p':base[1]}
    for name,rows in features.items():
        z=torch.cat(rows).cuda();ap,pr=evaluate((100*z@drawing.T).softmax(2).mean(1),gallery,ql,gl,split)
        report['conditions'][name]=summary(ap,pr,base[0]);evidence[name+'_ap']=ap;evidence[name+'_p']=pr
        print(name,report['conditions'][name],flush=True)
    intervention.close();O.mkdir(exist_ok=True);dest=O/f'{split}.pt';torch.save(evidence,dest)
    report['seconds']=time.time()-begin;report['evidence_sha256']=hashlib.sha256(dest.read_bytes()).hexdigest()
    (O/f'{split}.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)

if __name__=='__main__':main(sys.argv[1])
