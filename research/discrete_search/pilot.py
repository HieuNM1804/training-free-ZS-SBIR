"""Discrete description search control; no gradients, continuous tokens or training."""
import json,sys,time,hashlib
from pathlib import Path
import torch
P=Path('/kaggle/working/clip-rank');O=P/'discrete-description-search'
sys.path.insert(0,str(P/'contour-occupancy'))
from data import load,evaluate,summary,CK
from textbank import TextBank
from search import search_descriptions

@torch.inference_mode()
def main(split):
    start=time.time();torch.set_num_threads(1);torch.manual_seed(42)
    names=json.loads((P/'words.json').read_text())
    classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    _,ql,q=load('sketch',classes);_,gl,g=load('photo',classes)
    ix=torch.randperm(len(q),generator=torch.Generator().manual_seed(42))[:256]
    q=q[ix].cuda();ql=ql[ix];g=g.cuda();source=q.mean(1)
    t=torch.load(P/'drawing.pt',weights_only=True).float().cuda()
    u=torch.load(P/'photo.pt',weights_only=True).float().cuda()
    baseline=evaluate((100*q@t.T).softmax(2).mean(1),(100*g@u.T).softmax(1),ql,gl,split)
    model=torch.jit.load(CK,map_location='cuda').eval()
    for parameter in model.parameters():parameter.requires_grad_(False)
    def digest():
        h=hashlib.sha256()
        for p in model.parameters():h.update(p.cpu().numpy().tobytes())
        return h.hexdigest()
    before=digest();bank=TextBank(model,names)
    candidates=(source@t.T).topk(16,dim=1).indices.cpu().tolist()
    history,fits=search_descriptions(source,bank,candidates)
    conditions={'single':history['1'],'top2':[(ids[0],ids[1]) for ids in candidates],'search2':history['2'],'search3':history['3']}
    report={'split':split,'queries':len(q),'gallery':len(g),'baseline':summary(*baseline),'conditions':{},'novelty':'low; discrete search prior-art control'}
    rows={'indices':ix,'labels':ql,'baseline_ap':baseline[0],'baseline_p':baseline[1]}
    for name,sequences in conditions.items():
        captions=bank.get(sequences,'photo')
        ap,pr=evaluate(captions,g,ql,gl,split)
        report['conditions'][name]=summary(ap,pr,baseline[0]);rows[name+'_ap']=ap;rows[name+'_p']=pr
        report[name+'_descriptions']=[bank.sentence(s,'photo') for s in sequences]
        print(name,report['conditions'][name],flush=True)
    rows.update({key+'_source_cosine':value for key,value in fits.items()})
    report['source_cosine_gain']=(fits['3']-fits['1']).mean().item()
    assert not torch.is_grad_enabled() and before==digest()
    assert all(p.grad is None and not p.requires_grad for p in model.parameters())
    O.mkdir(exist_ok=True);f=O/(split+'.pt');torch.save(rows,f)
    report.update(parameter_sha256=before,no_gradients_or_training=True,seconds=time.time()-start,evidence_sha256=hashlib.sha256(f.read_bytes()).hexdigest())
    (O/(split+'.json')).write_text(json.dumps(report,indent=2))

if __name__=='__main__':main(sys.argv[1])
