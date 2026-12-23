"""Sensitivity analysis for a single causal-evidence mechanism."""
import sys,json,time,hashlib
from pathlib import Path
import torch
P=Path('/kaggle/working/clip-rank');O=P/'concept-causal-dependence'
sys.path.insert(0,str(P/'contour-occupancy'))
from data import load,evaluate,summary

@torch.inference_mode()
def main(split):
    begin=time.time();torch.set_num_threads(1)
    cached=torch.load(O/f'{split}-logits.pt',weights_only=True)
    classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    _,ql,q=load('sketch',classes);_,pl,p=load('photo',classes)
    ix=cached['indices'];ql=ql[ix];q=q[ix].cuda();p=p.cuda()
    text=torch.load(P/'drawing.pt',weights_only=True).float().cuda()
    photo=torch.load(P/'photo.pt',weights_only=True).float().cuda()
    bp=(100*p@photo.T).softmax(1)
    base=evaluate((100*q@text.T).softmax(2).mean(1),bp,ql,pl,split)
    qn=cached['query']['native'].cuda();qn_indices=qn.argsort(-1,descending=True)
    gn=cached['gallery']['native'].cuda();gn_indices=gn.argsort(-1,descending=True)
    qc=cached['query']['causal'].cuda();gc=cached['gallery']['causal'].cuda()
    report={'split':split,'baseline':summary(*base),'query_count':len(q),'empty_error':cached['empty_error'],'conditions':{}}
    evidence={'indices':ix,'baseline_ap':base[0],'baseline_p':base[1]}
    for k in (16,64):
        qs=torch.full_like(qc,-torch.inf).scatter(-1,qn_indices[:,:,:k],qc.gather(-1,qn_indices[:,:,:k]))
        gs=torch.full_like(gc,-torch.inf).scatter(-1,gn_indices[:,:,:k],gc.gather(-1,gn_indices[:,:,:k]))
        for scale in (10,30,100,300):
            a=(scale*qs).softmax(-1).mean(1);b=(scale*gs).softmax(-1).mean(1)
            for side,gallery in [('query',bp),('both',b)]:
                ap,pr=evaluate(a,gallery,ql,pl,split);name=f'{side}-k{k}-scale{scale}'
                report['conditions'][name]=summary(ap,pr,base[0]);evidence[name+'_ap']=ap;evidence[name+'_p']=pr
                print(name,report['conditions'][name],flush=True)
    dest=O/f'{split}-calibration.pt';torch.save(evidence,dest)
    report['seconds']=time.time()-begin;report['evidence_sha256']=hashlib.sha256(dest.read_bytes()).hexdigest()
    (O/f'{split}-calibration.json').write_text(json.dumps(report,indent=2))

if __name__=='__main__':main(sys.argv[1])
