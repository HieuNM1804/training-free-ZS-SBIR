"""Read original-sketch intermediate CLIP states without augmenting images."""
from pathlib import Path
import json,sys,torch
from torch.nn.functional import normalize
from torch.utils.data import DataLoader
from text_encoder import FrozenTextEncoder
P=Path('/kaggle/working/clip-rank')
sys.path.insert(0,str(P/'register-mechanism-audit'))
from dataset import Images

@torch.inference_mode()
def collect(scope,dataset):
    assert scope in ['seen','full']
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    encoder=FrozenTextEncoder();model=encoder.model;visual=model.visual
    if scope=='seen':
        source=torch.load(P/'strict-seen-development-v2'/dataset/'sketch.pt',weights_only=True)
        paths=source['paths'];expected=source['features']
    else:
        root=P/('tuberlin' if dataset=='tuberlin' else 'sketchy')
        classes=json.loads((P/'sketchy/classes.json').read_text())[dataset]
        paths=[];features=[]
        for shard in range(4):
            names,values,_=torch.load(root/f'tu-sketch-{shard}.pt',weights_only=True)
            ids=[i for i,n in enumerate(names) if Path(n).parent.name in classes]
            paths.extend(names[i] for i in ids);features.append(values[ids])
        expected=torch.cat(features)
    levels=[8,9,10,11,12];captured={};hooks=[]
    def hook(level):
        def save(module,args,output):captured[level]=output[0]
        return save
    for level in levels:hooks.append(visual.transformer.resblocks[level-1].register_forward_hook(hook(level)))
    rows={k:[] for k in levels}
    for images in DataLoader(Images(paths),batch_size=128,num_workers=2,pin_memory=True):
        reference=normalize(model.encode_image(images.cuda()).float(),dim=-1)
        for level in levels:
            value=normalize((visual.ln_post(captured[level])@visual.proj).float(),dim=-1)
            rows[level].append(value.cpu())
            if level==12:assert torch.allclose(reference,value,atol=1e-6,rtol=1e-6)
    for handle in hooks:handle.remove()
    features={str(k):torch.cat(v) for k,v in rows.items()}
    error=float((features['12']-expected).abs().max())
    assert error<2e-5,('Original cache mismatch',error)
    encoder.verify()
    out=P/'visual-depth';out.mkdir(exist_ok=True)
    torch.save(dict(paths=paths,features=features,original_error=error,augmentation=False),out/f'{scope}-{dataset}.pt')
    print('DEPTH_CACHE',scope,dataset,len(paths),error,flush=True)

if __name__=='__main__':collect(sys.argv[1],sys.argv[2])
