from pathlib import Path
import sys,json,time,hashlib
import torch
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');O=P/'radial-abstraction-diagnosis'
sys.path[:0]=[str(P/'contour-occupancy'),str(P/'residual-evidence-audit'),str(P/'runtime-recovery'),str(P/'two-mechanism-feasibility')]
from data import load
from native_clip import build_model
from prompts import OfflineTokenizer
from pilot import digest
from geometry import compare,relation

@torch.inference_mode()
def main(split):
    assert Path('/kaggle/working').is_dir();torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    start=time.time();classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    paths,ql,q=load('sketch',classes);photos,gl,g=load('photo',classes)
    lookup={(Path(p).parent.name,Path(p).stem):i for i,p in enumerate(photos)}
    source=torch.tensor([lookup[(Path(p).parent.name,Path(p).stem.rsplit('-',1)[0])] for p in paths])
    assert torch.equal(ql,gl[source]);gen=torch.Generator().manual_seed(137);same=[];different=[]
    for y,src in zip(ql.tolist(),source.tolist()):
        a=torch.where((gl==y)&(torch.arange(len(gl))!=src))[0];b=torch.where(gl!=y)[0]
        same.append(a[torch.randint(len(a),(1,),generator=gen)].item());different.append(b[torch.randint(len(b),(1,),generator=gen)].item())
    within=torch.tensor(same);other=torch.tensor(different)
    jit=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
    model=build_model(jit.state_dict()).float().cuda().eval().requires_grad_(False);del jit
    before=digest(model);tokens=OfflineTokenizer(P)(['','a photo of an object.'])
    assert tokens[0,:2].tolist()==[49406,49407] and int(tokens[0,2:].sum())==0
    encoded=normalize(model.encode_text(tokens.cuda()).float(),dim=1);after=digest(model)
    assert before==after and all(not x.requires_grad and x.grad is None for x in model.parameters());del model
    q=normalize(q.cuda(),dim=-1);g=normalize(g.cuda(),dim=-1);reports={};saved=dict(source=source,within=within,other=other,labels=ql)
    for name,root in [('empty',encoded[0]),('object',encoded[1]),('zero',torch.zeros_like(encoded[0]))]:
        for flip in (0,1):
            key=name+'-'+str(flip);reports[key],saved[key]=compare(q[:,flip],g,source,within,other,root,ql)
    expected=-((1-(q[:,0]*g[source]).sum(1)).clamp_min(0)/2).sqrt()
    error=float((relation(q[:,0],g[source],torch.zeros_like(encoded[0]))-expected).abs().max());assert error<2e-6
    torch.save(saved,O/(split+'.pt'))
    out=dict(split=split,queries=len(q),reports=reports,zero_root_identity_error=error,parameters_before=before,parameters_after=after,seconds=time.time()-start,gradients=False,training=False)
    (O/(split+'.json')).write_text(json.dumps(out,indent=2));print(json.dumps(out),flush=True)

if __name__=='__main__':main(sys.argv[1])
