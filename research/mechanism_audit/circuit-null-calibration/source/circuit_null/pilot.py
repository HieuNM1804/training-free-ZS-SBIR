"""Matched random-circuit reference distributions for one sketch at a time."""
import sys,json,time,hashlib
from pathlib import Path
import torch
from torch.utils.data import DataLoader
P=Path('/kaggle/working/clip-rank');O=P/'circuit-null-calibration'
for d in ('projector-controls','residual-evidence-audit','contour-occupancy','register-mechanism-audit'):sys.path.insert(0,str(P/d))
from native_clip import build_model
from data import load,evaluate,summary,CK
from dataset import Images
from null_reader import NullReader

@torch.inference_mode()
def main(split):
    start=time.time();torch.set_num_threads(1)
    cache=torch.load(P/'concept-causal-dependence'/f'{split}-logits.pt',weights_only=True)
    classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    paths,ql,q=load('sketch',classes);_,gl,g=load('photo',classes)
    ix=cache['indices'];paths=[paths[i] for i in ix];q=q[ix].cuda();ql=ql[ix];g=g.cuda()
    draw=torch.load(P/'drawing.pt',weights_only=True).float().cuda()
    photo=torch.load(P/'photo.pt',weights_only=True).float().cuda()
    gallery=(100*g@photo.T).softmax(1)
    base=evaluate((100*q@draw.T).softmax(2).mean(1),gallery,ql,gl,split)
    ck=torch.jit.load(CK,map_location='cpu');m=build_model(ck.state_dict()).cuda().eval();del ck
    m.requires_grad_(False);reader=NullReader(m)
    error=reader.verify(Images(paths)[0][None].cuda().half());assert error<.003,error
    rows=[]
    for x in DataLoader(Images(paths),batch_size=64,num_workers=2):
        x=x.cuda().half()
        rows.append(torch.stack([reader.effects(v,draw) for v in (x,x.flip([-1]))],1).cpu())
    null=torch.cat(rows).cuda();true=cache['query']['causal'].cuda()
    eligible=cache['query']['native'].cuda().topk(16,-1).indices
    report={'split':split,'baseline':summary(*base),'tail_error':error,'conditions':{},'exchangeable_p_value_claim':False}
    evidence={'indices':ix,'baseline_ap':base[0],'baseline_p':base[1]}
    for mode in ('matched','permuted'):
        reference=null if mode=='matched' else null.roll(137,-1)
        z=(true-reference.mean(2))/reference.std(2).clamp_min(1e-5)
        for scale in (1.,3.):
            selected=torch.full_like(z,-torch.inf).scatter(-1,eligible,z.gather(-1,eligible))
            ap,pr=evaluate((scale*selected).softmax(-1).mean(1),gallery,ql,gl,split)
            key=f'{mode}-{scale}';report['conditions'][key]=summary(ap,pr,base[0]);evidence[key+'_ap']=ap;evidence[key+'_p']=pr
    O.mkdir(exist_ok=True);dest=O/f'{split}.pt';torch.save(evidence,dest)
    report['seconds']=time.time()-start;report['evidence_sha256']=hashlib.sha256(dest.read_bytes()).hexdigest()
    (O/f'{split}.json').write_text(json.dumps(report,indent=2));print(json.dumps(report));reader.close()

if __name__=='__main__':main(sys.argv[1])
