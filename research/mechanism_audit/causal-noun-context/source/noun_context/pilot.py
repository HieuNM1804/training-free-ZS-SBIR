"""Test shared noun states while retaining native domain-specific EOT readout."""
import sys,json,time,hashlib
from pathlib import Path
import torch
P=Path('/kaggle/working/clip-rank');O=P/'causal-noun-context'
for name in ('projector-controls','residual-evidence-audit','contour-occupancy'):
    sys.path.insert(0,str(P/name))
from native_clip import build_model
from data import load,evaluate,summary,CK
from text_intervention import NounContext

@torch.inference_mode()
def main(split):
    begin=time.time();torch.set_num_threads(1);torch.manual_seed(42)
    ck=torch.jit.load(CK,map_location='cpu')
    model=build_model(ck.state_dict()).cuda().eval();model.requires_grad_(False);del ck
    op=NounContext(model,P)
    picture=op.encode('a picture of a {}.')
    sketch=op.encode('a drawing of a {}.')
    photo=op.encode('a photo of the {}.')
    selfpatched=op.encode('a drawing of a {}.',donor=sketch,start=0)
    identity_error=(sketch['features']-selfpatched['features']).abs().max().item()
    assert identity_error==0,identity_error
    del selfpatched
    banks={'native':(sketch['features'],photo['features']),
           'shared-picture':(picture['features'],picture['features'])}
    for start in (0,4,8):
        a=op.encode('a drawing of a {}.',donor=picture,start=start)
        b=op.encode('a photo of the {}.',donor=picture,start=start)
        banks[f'path-{start}']=(a['features'],b['features']);del a,b
    classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    _,ql,q=load('sketch',classes);_,gl,g=load('photo',classes)
    ix=torch.randperm(len(q),generator=torch.Generator().manual_seed(42))[:768]
    q=q[ix].cuda();ql=ql[ix];g=g.cuda()
    cached=(torch.load(P/'drawing.pt',weights_only=True).float().cuda(),torch.load(P/'photo.pt',weights_only=True).float().cuda())
    def score(pair):
        a,b=pair
        return evaluate((100*q@a.T).softmax(2).mean(1),(100*g@b.T).softmax(1),ql,gl,split)
    base=score(cached)
    report={'split':split,'queries':len(ix),'gallery':len(g),'seed':42,'diagnostic_only':True,
            'identity_max_error':identity_error,'baseline':summary(*base),
            'native_bank_max_error':[float((banks['native'][i]-cached[i]).abs().max()) for i in (0,1)],'conditions':{}}
    evidence={'indices':ix,'labels':ql,'baseline_ap':base[0],'baseline_p':base[1]}
    for name,pair in banks.items():
        ap,pr=score(pair);report['conditions'][name]=summary(ap,pr,base[0])
        evidence[name+'_ap']=ap;evidence[name+'_p']=pr
        print(name,report['conditions'][name],flush=True)
    O.mkdir(exist_ok=True);dest=O/f'{split}.pt';torch.save(evidence,dest)
    report['seconds']=time.time()-begin;report['evidence_sha256']=hashlib.sha256(dest.read_bytes()).hexdigest()
    (O/f'{split}.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)

if __name__=='__main__':main(sys.argv[1])
