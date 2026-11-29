"""Identify dictionary coverage limitations; this is not a retrieval method."""
import sys,json,time,hashlib
from pathlib import Path
import torch
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');O=P/'sith-dictionary-identification'
for d in ('projector-controls','residual-evidence-audit','contour-occupancy','sith-query-task-control'):sys.path.insert(0,str(P/d))
from native_clip import build_model
from data import load,CK
from sparse import comp,verify
from targets import construct

@torch.inference_mode()
def main(split):
    begin=time.time();torch.set_num_threads(1);torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    _,_,gallery=load('photo',classes);gallery=gallery.cuda()
    photo=torch.load(P/'photo.pt',weights_only=True).float().cuda()
    ck=torch.jit.load(CK,map_location='cpu');m=build_model(ck.state_dict()).cuda().float().eval();del ck
    m.requires_grad_(False);solver=verify()
    dictionary,targets,ids,gi=construct(m,photo,gallery)
    report={'split':split,'n_each':256,'seed':42,'solver_control':solver,'conditions':{},'diagnostic_only':True}
    evidence={'singular_indices':ids.cpu(),'gallery_indices':gi.cpu()}
    for name,x in targets.items():
        chosen,weights,stats=comp(x,dictionary,k=5,coherence=.3)
        reconstructed=(weights[:,:,None]*dictionary[chosen]).sum(1)
        residual=(x-reconstructed).norm(dim=-1)
        explained=(1-residual.square()).clamp_min(0)
        alignment=(normalize(reconstructed,dim=-1)*x).sum(-1)
        report['conditions'][name]=dict(stats,explained_energy_mean=explained.mean().item(),cosine_mean=alignment.mean().item(),residual_max=residual.max().item())
        evidence[name+'_residual']=residual.cpu();evidence[name+'_energy']=explained.cpu();evidence[name+'_ids']=chosen.cpu();evidence[name+'_weights']=weights.cpu()
        if name=='dictionary_atoms':assert residual.max()<1e-5,float(residual.max())
        print(name,report['conditions'][name],flush=True)
    assert not torch.is_grad_enabled() and all(p.grad is None and not p.requires_grad for p in m.parameters())
    O.mkdir(exist_ok=True);f=O/(split+'.pt');torch.save(evidence,f)
    report.update(seconds=time.time()-begin,evidence_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),no_gradients_or_training=True)
    (O/(split+'.json')).write_text(json.dumps(report,indent=2))

if __name__=='__main__':main(sys.argv[1])
