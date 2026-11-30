from pathlib import Path
import sys,json,time,hashlib
import torch
from null_stats import select,summary
P=Path('/kaggle/working/clip-rank');O=P/'sparse-null-code-audit'
sys.path[:0]=[str(P/'contour-occupancy'),str(P/'residual-evidence-audit'),str(P/'register-mechanism-audit')]
import data
from native_clip import build_model
from dataset import Images

def digest(model):
    h=hashlib.sha256()
    for p in model.parameters():h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()

@torch.inference_mode()
def main(split):
    assert Path('/kaggle/working').is_dir();torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    start=time.time();ck='/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt'
    m=build_model(torch.jit.load(ck,map_location='cpu').state_dict()).float().cuda().eval().requires_grad_(False)
    before=digest(m);state={}
    hooks=[b.register_forward_hook(lambda mod,args,out,i=i:state.__setitem__(i,out.detach().permute(1,0,2).float())) for i,b in enumerate(m.visual.transformer.resblocks)]
    mean=torch.tensor([.48145466,.4578275,.40821073],device='cuda')[None,:,None,None]
    std=torch.tensor([.26862954,.26130258,.27577711],device='cuda')[None,:,None,None]
    m.encode_image((torch.tensor([1.,.5,0.],device='cuda')[:,None,None,None].expand(3,3,224,224)-mean)/std)
    blank={n:torch.stack([state[i][j].cpu() for i in range(12)]) for j,n in enumerate(['white','gray','black'])}
    classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
    roles={};checks={};identities={}
    for role in ['sketch','photo']:
        paths,_,cache=data.load(role,classes)
        ids=torch.load(P/'coupled-tree-inference-control'/(split+'.pt'),weights_only=True)['selected'][:128] if role=='sketch' else torch.randperm(len(paths),generator=torch.Generator().manual_seed(137))[:128]
        chosen=[paths[i] for i in ids.tolist()];identities[role]=chosen;chunks=[];features=[];errors=[]
        for batch in torch.utils.data.DataLoader(Images(chosen),batch_size=32,num_workers=4):
            features.append(torch.nn.functional.normalize(m.encode_image(batch.cuda()).float(),dim=-1).cpu())
            selected=[select(state[i]) for i in range(12)];errors.extend(e for _,e in selected)
            chunks.append({n:{k:torch.stack([v[n][k] for v,_ in selected],1) for k in selected[0][0][n]} for n in ['maximum','median']})
        roles[role]={n:{k:torch.cat([v[n][k] for v in chunks]) for k in chunks[0][n]} for n in chunks[0]}
        reference=cache[ids,0] if role=='sketch' else cache[ids]
        error=float((torch.cat(features)-reference).abs().max());assert error<2e-6,error
        checks[role]=dict(feature_error=error,kurtosis_error=max(errors))
    for h in hooks:h.remove()
    after=digest(m);assert before==after and all(p.grad is None for p in m.parameters())
    torch.save(dict(roles=roles,blank=blank),O/(split+'.pt'))
    out=dict(split=split,layers=summary(roles['sketch'],roles['photo'],blank),checks=checks,paths=identities,parameter_hash=after,seconds=time.time()-start,gradients=False,training=False)
    (O/(split+'.json')).write_text(json.dumps(out,indent=2));print('DONE',split,checks,flush=True)

if __name__=='__main__':
    for s in sys.argv[1:]:main(s)
