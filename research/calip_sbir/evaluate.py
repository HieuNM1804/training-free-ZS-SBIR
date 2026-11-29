"""Canonical retrieval controls for an explicitly low-novelty CALIP adaptation."""
import json,sys,time,hashlib
from pathlib import Path
import torch
P=Path('/kaggle/working/clip-rank');O=P/'calip-sbir-control'
sys.path.insert(0,str(P/'contour-occupancy'))
from data import load,evaluate,summary

@torch.inference_mode()
def main(split):
    start=time.time();torch.set_num_threads(1)
    c=torch.load(O/(split+'-logits.pt'),weights_only=True)
    classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    _,ql,q=load('sketch',classes);_,gl,g=load('photo',classes)
    assert torch.equal(ql[c['indices']],c['query_labels']) and torch.equal(gl,c['gallery_labels'])
    q=q[c['indices']].cuda();ql=ql[c['indices']];g=g.cuda()
    text=torch.load(P/'drawing.pt',weights_only=True).float().cuda()
    photo=torch.load(P/'photo.pt',weights_only=True).float().cuda()
    gp=(100*g@photo.T).softmax(1)
    base=evaluate((100*q@text.T).softmax(2).mean(1),gp,ql,gl,split)
    a=c['query'].cuda();b=c['gallery'].cuda()
    def posterior(x,beta2,beta3,uniform=False):
        i,j=(3,4) if uniform else (1,2)
        return (x[:,:,0]+beta2*x[:,:,i]+beta3*x[:,:,j]).softmax(-1).mean(1)
    report={'split':split,'baseline':summary(*base),'novelty':'low; CALIP prior-art adaptation, not a new contribution','conditions':{}}
    rows={'indices':c['indices'],'labels':ql,'baseline_ap':base[0],'baseline_p':base[1]}
    configs=[('native',0.,0.,False),('uniform',1.,.01,True)]+[(f'calip-{u}-{v}',u,v,False) for u in (.1,1.,2.) for v in (.001,.01,.1)]
    for name,u,v,uniform in configs:
        qa=posterior(a,u,v,uniform);gb=posterior(b,u,v,uniform)
        for side,gallery in [('query',gp),('both',gb)]:
            ap,pr=evaluate(qa,gallery,ql,gl,split);key=name+'-'+side
            report['conditions'][key]=summary(ap,pr,base[0]);rows[key+'_ap']=ap;rows[key+'_p']=pr
            print(key,report['conditions'][key],flush=True)
    f=O/(split+'.pt');torch.save(rows,f)
    report['seconds']=time.time()-start;report['evidence_sha256']=hashlib.sha256(f.read_bytes()).hexdigest()
    (O/(split+'.json')).write_text(json.dumps(report,indent=2))

if __name__=='__main__':main(sys.argv[1])
