from pathlib import Path
import sys,json,time,hashlib
import torch
from reader import Reader
P=Path('/kaggle/working/clip-rank');O=P/'gramloop-sbir-control'
sys.path[:0]=[str(P/'contour-occupancy'),str(P/'residual-evidence-audit'),str(P/'register-mechanism-audit')]
import data
from native_clip import build_model
from dataset import Images

def digest(m):
    h=hashlib.sha256()
    for p in m.parameters():h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()

@torch.inference_mode()
def main(split):
    assert Path('/kaggle/working').is_dir();torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    start=time.time();ck='/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt'
    m=build_model(torch.jit.load(ck,map_location='cpu').state_dict()).float().cuda().eval().requires_grad_(False)
    before=digest(m);reader=Reader(m);checks=reader.verify()
    classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
    paths,labels,cache=data.load('sketch',classes)
    sel=torch.load(P/'coupled-tree-inference-control'/(split+'.pt'),weights_only=True)['selected'][:256]
    chosen=[paths[i] for i in sel.tolist()];outputs={n:[] for n in ['native','ungated','gram','uniform','shifted']}
    diagnostics={n:[] for n in outputs if n!='native'}
    for index,batch in enumerate(torch.utils.data.DataLoader(Images(chosen),batch_size=16,num_workers=4)):
        x=torch.cat((batch,batch.flip(-1))).cuda();count=len(batch)
        for name in outputs:
            f=reader(x,name)
            if index==0 and name=='native':
                error=float((f-torch.nn.functional.normalize(m.encode_image(x),dim=-1)).abs().max())
                assert error<2e-6;checks['native_forward_error']=error
            f=f.cpu();outputs[name].append(torch.stack((f[:count],f[count:]),1))
            if name!='native':
                d=reader.diagnostics;diagnostics[name].append(torch.stack((d[:count],d[count:]),1))
    outputs={n:torch.cat(v) for n,v in outputs.items()}
    error=float((outputs['native']-cache[sel]).abs().max());assert error<2e-6,error
    after=digest(m);assert before==after and all(p.grad is None for p in m.parameters())
    torch.save(dict(features=outputs,selected=sel,labels=labels[sel],diagnostics={n:torch.cat(v) for n,v in diagnostics.items()}),O/(split+'-features.pt'))
    out=dict(split=split,paths=chosen,checks=checks,native_feature_error=error,parameter_hash_before=before,parameter_hash_after=after,seconds=time.time()-start,gradients=False,training=False)
    (O/(split+'-features.json')).write_text(json.dumps(out,indent=2));print('DONE',split,out['checks'],flush=True)

if __name__=='__main__':
    for s in sys.argv[1:]:main(s)
