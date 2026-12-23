"""Read unaugmented CLIP patch tokens; preserve the original global embedding."""
from pathlib import Path
import json,sys,torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from text_encoder import FrozenTextEncoder
P=Path('/kaggle/working/clip-rank')
sys.path.insert(0,str(P/'register-mechanism-audit'))
from dataset import Images

@torch.inference_mode()
def collect(scope,dataset):
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    if scope=='seen':
        original=torch.load(P/'strict-seen-development-v2'/dataset/'sketch.pt',weights_only=True)
        paths=original['paths'];expected=original['features']
    else:
        assert scope=='full'
        root=P/('tuberlin' if dataset=='tuberlin' else 'sketchy')
        classes=json.loads((P/'sketchy/classes.json').read_text())[dataset]
        paths=[];parts=[]
        for shard in range(4):
            names,features,_=torch.load(root/f'tu-sketch-{shard}.pt',weights_only=True)
            selected=[i for i,n in enumerate(names) if Path(n).parent.name in classes]
            paths.extend(names[i] for i in selected);parts.append(features[selected])
        expected=torch.cat(parts)
    encoder=FrozenTextEncoder();visual=encoder.model.visual;last=visual.transformer.resblocks[-1]
    captured={};rows={k:[] for k in ['cls','mean','attention']}
    def before(module,args):captured['input']=args[0]
    def after(module,args,output):captured['output']=output.permute(1,0,2)
    handles=[last.attn.register_forward_pre_hook(before),last.register_forward_hook(after)]
    for images in DataLoader(Images(paths),batch_size=128,num_workers=2,pin_memory=True):
        cls=F.normalize(encoder.model.encode_image(images.cuda()).float(),dim=-1)
        tokens=visual.ln_post(captured['output'])@visual.proj
        assert torch.allclose(F.normalize(tokens[:,0],dim=-1),cls,atol=1e-6,rtol=1e-6)
        x=captured['input'];length,batch,width=x.shape;heads=last.attn.num_heads
        q,k,_=F.linear(x,last.attn.in_proj_weight,last.attn.in_proj_bias).chunk(3,dim=-1)
        q=q[0].reshape(batch,heads,-1)
        k=k.permute(1,0,2).reshape(batch,length,heads,-1).permute(0,2,1,3)
        scores=(q[:,:,None]*k).sum(-1)/(width//heads)**0.5
        weights=scores.softmax(-1).mean(1)[:,1:];weights=weights/weights.sum(-1,keepdim=True)
        rows['cls'].append(cls.cpu())
        rows['mean'].append(F.normalize(tokens[:,1:].mean(1),dim=-1).cpu())
        rows['attention'].append(F.normalize((weights[:,:,None]*tokens[:,1:]).sum(1),dim=-1).cpu())
    for h in handles:h.remove()
    features={k:torch.cat(v) for k,v in rows.items()}
    error=float((features['cls']-expected).abs().max());assert error<2e-5,error
    encoder.verify();out=P/'visual-pool';out.mkdir(exist_ok=True)
    torch.save(dict(paths=paths,features=features,error=error),out/f'{scope}-{dataset}.pt')
    print('POOL_CACHE',scope,dataset,len(paths),error,flush=True)

if __name__=='__main__':collect(sys.argv[1],sys.argv[2])
