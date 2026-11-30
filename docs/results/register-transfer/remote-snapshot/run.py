from pathlib import Path
import sys,json,hashlib
import torch
P=Path('/kaggle/working/clip-rank');O=P/'test-time-register-control'
sys.path[:0]=[str(P/'contour-occupancy'),str(P/'residual-evidence-audit'),str(P/'register-mechanism-audit')]
import data
from native_clip import build_model
from dataset import Images

def fingerprint(m):
    h=hashlib.sha256()
    for p in m.parameters():h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()

@torch.inference_mode()
def main(split):
    assert Path('/kaggle/working').is_dir();torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    ck='/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt'
    m=build_model(torch.jit.load(ck,map_location='cpu').state_dict()).float().cuda().eval().requires_grad_(False)
    before=fingerprint(m);state={};hooks=[]
    for i,b in enumerate(m.visual.transformer.resblocks):
        if i<6:hooks.append(b.mlp.gelu.register_forward_hook(lambda mod,args,out,i=i:state.__setitem__(i,out.detach().permute(1,0,2))))
    hooks.append(m.visual.transformer.resblocks[-1].register_forward_hook(lambda mod,args,out:state.__setitem__('last',out.detach().permute(1,0,2))))
    classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
    paths,_,cache=data.load('photo',classes);ids=torch.randperm(len(paths),generator=torch.Generator().manual_seed(137))[:128]
    norms=[];scores=[];all_scores=[];features=[];error=0.
    for batch in torch.utils.data.DataLoader(Images([paths[i] for i in ids.tolist()]),batch_size=32,num_workers=4):
        features.append(torch.nn.functional.normalize(m.encode_image(batch.cuda()),dim=-1).cpu())
        n=state['last'].norm(dim=-1);mask=n>30;norms.append(n.cpu())
        a=torch.stack([state[i].abs() for i in range(6)],1)
        v=(a*mask[:,None,:,None]).sum(2)/mask.sum(1).clamp_min(1)[:,None,None]
        for j in range(len(batch)):
            if mask[j].any():error=max(error,float((v[j].double()-a[j,:,mask[j]].double().mean(1)).abs().max()))
        scores.append(v.cpu());all_scores.append(a.mean(2).cpu())
    for h in hooks:h.remove()
    n=torch.cat(norms);qual=(n>30).any(1);v=torch.cat(scores)
    err=float((torch.cat(features)-cache[ids]).abs().max());assert err<2e-6 and error<2e-5,(err,error)
    assert before==fingerprint(m) and all(p.grad is None for p in m.parameters())
    torch.save(dict(norms=n,scores=v,all_scores=torch.cat(all_scores),selected=ids),O/(split+'.pt'))
    result=dict(split=split,qualifying=int(qual.sum()),patch_fraction=float((n[:,1:]>30).float().mean()),cls_only=int(((n[:,0]>30)&~(n[:,1:]>30).any(1)).sum()),feature_error=err,aggregation_error=error,parameter_hash=before,gradients=False,training=False)
    (O/(split+'.json')).write_text(json.dumps(result,indent=2));print(result,flush=True)

if __name__=='__main__':
    for split in sys.argv[1:]:main(split)
