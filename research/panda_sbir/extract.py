from pathlib import Path
import sys,json,hashlib,time
import torch
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');O=P/'panda-sbir-control'
sys.path[:0]=[str(O),str(P/'contour-occupancy'),str(P/'residual-evidence-audit'),str(P/'register-mechanism-audit')]
import data
from native_clip import build_model
from dataset import Images
from negative import load_author,fixture

def digest(m):
    h=hashlib.sha256()
    for p in m.parameters():h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()

@torch.inference_mode()
def main(split):
    assert Path('/kaggle/working').is_dir();torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;start=time.time()
    classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
    paths,labels,cache=data.load('sketch',classes)
    old=torch.load(P/'coupled-tree-inference-control'/(split+'.pt'),weights_only=True);sel=old['selected']
    chosen=[paths[i] for i in sel.tolist()];checks=fixture();shuffle=load_author()
    jit=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
    model=build_model(jit.state_dict()).float().cuda().eval().requires_grad_(False);del jit
    before=digest(model);bank=torch.load(P/'drawing.pt',weights_only=True).cuda()
    mean=torch.tensor([.48145466,.4578275,.40821073],device='cuda')[None,:,None,None]
    std=torch.tensor([.26862954,.26130258,.27577711],device='cuda')[None,:,None,None]
    white=normalize(model.encode_image((torch.ones(1,3,224,224,device='cuda')-mean)/std),dim=-1)
    outputs={k:[] for k in ['native','panda','original_mean','white']};features=[];offsets=[]
    loader=torch.utils.data.DataLoader(Images(chosen),batch_size=32,num_workers=4)
    for i,batch in enumerate(loader):
        batch=batch.cuda();n=len(batch);images=torch.cat((batch,batch.flip(-1)))
        assert len(images)>1;torch.manual_seed(42+i)
        f=normalize(model.encode_image(images),dim=-1)
        bias=normalize(model.encode_image(shuffle(images,32)),dim=-1).mean(0,keepdim=True)
        corrections=dict(native=torch.zeros_like(bias),panda=bias,original_mean=f.mean(0,keepdim=True),white=white)
        for name,b in corrections.items():
            prob=(100*((f-.6*b)@bank.T)).softmax(-1)
            outputs[name].append(((prob[:n]+prob[n:])/2).cpu())
        features.append(torch.stack((f[:n],f[n:]),1).cpu());offsets.append({k:b.cpu() for k,b in corrections.items()})
    features=torch.cat(features);after=digest(model);error=float((features-cache[sel]).abs().max())
    assert error<1e-5 and before==after and all(p.grad is None for p in model.parameters())
    torch.save(dict(selected=sel,labels=labels[sel],features=features,outputs={k:torch.cat(v) for k,v in outputs.items()},offsets=offsets),O/(split+'-features.pt'))
    report=dict(selected_paths=chosen,checks=checks,native_feature_error=error,parameter_hash_before=before,parameter_hash_after=after,seconds=time.time()-start)
    (O/(split+'-features.json')).write_text(json.dumps(report,indent=2));print('DONE',split,flush=True)

if __name__=='__main__':
    for s in sys.argv[1:]:main(s)
