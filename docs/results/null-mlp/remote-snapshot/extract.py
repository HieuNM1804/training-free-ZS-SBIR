from pathlib import Path
import sys,json,time,hashlib
import torch
from reader import reference,transform,fixture
P=Path('/kaggle/working/clip-rank');O=P/'null-mlp-path-control'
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
    start=time.time();checks=dict(fixture=fixture())
    ck='/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt'
    model=build_model(torch.jit.load(ck,map_location='cpu').state_dict()).float().cuda().eval().requires_grad_(False)
    before=digest(model);u,w,position=reference(model)
    from path_check import check_path
    classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
    paths,labels,cache=data.load('sketch',classes)
    sel=torch.load(P/'coupled-tree-inference-control'/(split+'.pt'),weights_only=True)['selected']
    chosen=[paths[i] for i in sel.tolist()];outputs={n:[] for n in ['native','remove','matched']};records=[]
    for batch_index,batch in enumerate(torch.utils.data.DataLoader(Images(chosen),batch_size=32,num_workers=4)):
        x=torch.cat((batch,batch.flip(-1))).cuda();count=len(batch)
        if batch_index==0:checks['path']=check_path(model,x[:4],u,w)
        for name in outputs:
            hook=None
            if name!='native':
                def edit(mod,args):
                    out=args[0]
                    a,b,meta=transform(out[1:],u,w);value=out.clone()
                    value[1:]=a if name=='remove' else b
                    if name=='remove':records.append(meta)
                    return (value,)
                hook=model.visual.transformer.resblocks[10].ln_2.register_forward_pre_hook(edit)
            features=torch.nn.functional.normalize(model.encode_image(x).float(),dim=-1).cpu()
            if hook is not None:hook.remove()
            outputs[name].append(torch.stack((features[:count],features[count:]),1))
    outputs={n:torch.cat(v) for n,v in outputs.items()}
    error=float((outputs['native']-cache[sel]).abs().max());assert error<2e-6,error
    after=digest(model);assert before==after and all(p.grad is None for p in model.parameters())
    torch.save(dict(features=outputs,selected=sel,labels=labels[sel],direction=u.cpu()),O/(split+'-features.pt'))
    result=dict(split=split,paths=chosen,checks=checks,native_feature_error=error,white_position=position,interventions=records,parameter_hash_before=before,parameter_hash_after=after,seconds=time.time()-start,gradients=False,training=False)
    (O/(split+'-features.json')).write_text(json.dumps(result,indent=2));print('DONE',split,error,flush=True)

if __name__=='__main__':
    for s in sys.argv[1:]:main(s)
