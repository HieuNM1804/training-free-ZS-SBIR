"""Measure the prerequisite for test-time registers on the exact frozen CLIP."""
import sys,json,time,hashlib
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');O=P/'register-mechanism-audit'
sys.path.insert(0,str(P/'state-interchange'))
sys.path.insert(0,str(P/'residual-evidence-audit'))
sys.path.insert(0,str(P/'projector-controls'))
sys.path.insert(0,str(P/'contour-occupancy'))
from native_clip import build_model
from data import load,CK
from dataset import Images

@torch.inference_mode()
def main(split):
    start=time.time();torch.set_num_threads(1);torch.manual_seed(42)
    ck=torch.jit.load(CK,map_location='cpu')
    m=build_model(ck.state_dict()).cuda().eval();m.requires_grad_(False)
    del ck
    state={};hooks=[]
    for i,b in enumerate(m.visual.transformer.resblocks):
        hooks.append(b.register_forward_hook(lambda mod,args,out,i=i:state.__setitem__(i,out.detach().permute(1,0,2).float())))
    classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    result={'split':split,'checkpoint':CK,'seed':42,'diagnostic_only':True,'roles':{}}
    tensors={}
    for role in ('photo','sketch'):
        paths,labels,cached=load(role,classes)
        ix=torch.randperm(len(paths),generator=torch.Generator().manual_seed(42))[:512]
        paths=[paths[i] for i in ix];ratios=[];maxima=[];medians=[];features=[]
        for x in DataLoader(Images(paths),batch_size=64,num_workers=2,pin_memory=True):
            z=normalize(m.encode_image(x.cuda().half()).float(),dim=1);features.append(z.cpu())
            norms=torch.stack([state[i][:,1:].norm(dim=-1) for i in range(12)],dim=1)
            med=norms.median(-1).values;mx=norms.max(-1).values
            ratios.append((mx/med).cpu());maxima.append(mx.cpu());medians.append(med.cpu())
        ratio=torch.cat(ratios);mx=torch.cat(maxima);med=torch.cat(medians)
        original=cached[ix] if role=='photo' else cached[ix,0]
        error=(torch.cat(features)-original).abs().max().item()
        result['roles'][role]={'n':len(ix),'max_feature_error':error,'layers':[{'layer':i,'median_max_norm':mx[:,i].median().item(),'median_patch_norm':med[:,i].median().item(),'median_ratio':ratio[:,i].median().item(),'fraction_ratio_gt2':(ratio[:,i]>2).float().mean().item(),'fraction_ratio_gt3':(ratio[:,i]>3).float().mean().item()} for i in range(12)]}
        tensors[role]={'indices':ix,'ratio':ratio,'maximum':mx,'median':med}
    for h in hooks:h.remove()
    O.mkdir(exist_ok=True);dest=O/f'{split}.pt';torch.save(tensors,dest)
    result['seconds']=time.time()-start;result['evidence_sha256']=hashlib.sha256(dest.read_bytes()).hexdigest()
    (O/f'{split}.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)

if __name__=='__main__':main(sys.argv[1])
