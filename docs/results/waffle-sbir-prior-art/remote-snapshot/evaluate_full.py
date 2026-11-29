"""Canonical retrieval evaluation for the explicitly low-novelty prior art."""
import json,sys,time,hashlib
from pathlib import Path
import torch
P=Path('/kaggle/working/clip-rank');O=P/'waffle-sbir-prior-art'
sys.path.insert(0,str(P/'contour-occupancy'))
from data import load,evaluate,summary

@torch.inference_mode()
def main(split,limit=768):
    start=time.time();torch.set_num_threads(1);torch.manual_seed(42)
    names=json.loads((P/'sketchy/classes.json').read_text())[split]
    _,ql,q=load('sketch',names);_,gl,g=load('photo',names)
    indices=torch.randperm(len(q),generator=torch.Generator().manual_seed(42))[:limit] if limit else torch.arange(len(q))
    q=q[indices].cuda();ql=ql[indices];g=g.cuda()
    a=torch.load(O/'drawing.pt',weights_only=True);b=torch.load(O/'photo.pt',weights_only=True)
    cached_a=torch.load(P/'drawing.pt',weights_only=True).float().cuda()
    cached_b=torch.load(P/'photo.pt',weights_only=True).float().cuda()
    def score(x,y):
        x=x.cuda();y=y.cuda()
        return evaluate((100*q@x.T).softmax(2).mean(1),(100*g@y.T).softmax(1),ql,gl,split)
    baseline=score(cached_a,cached_b)
    report={'split':split,'queries':len(q),'gallery':len(g),'seed':42,'full_unseen':not bool(limit),'baseline':summary(*baseline),'novelty':'low; prior-art adaptation, not a new contribution','conditions':{}}
    rows={'indices':indices,'labels':ql,'baseline_ap':baseline[0],'baseline_p':baseline[1]}
    configs=[(k,a[k],b[k]) for k in a]
    configs.extend([('waffle_query',a['waffle'],cached_b),('waffle_gallery',cached_a,b['waffle'])])
    if not limit:
        configs=[(name,x,y) for name,x,y in configs if name in ('words','waffle')]
    for name,x,y in configs:
        ap,pr=score(x,y);report['conditions'][name]=summary(ap,pr,baseline[0])
        rows[name+'_ap']=ap;rows[name+'_p']=pr
        print(name,report['conditions'][name],flush=True)
    stem=split+('-full' if not limit else '-pilot')
    dest=O/(stem+'.pt');torch.save(rows,dest)
    report['seconds']=time.time()-start;report['evidence_sha256']=hashlib.sha256(dest.read_bytes()).hexdigest()
    report['bank_sha256']={role:hashlib.sha256((O/(role+'.pt')).read_bytes()).hexdigest() for role in ('drawing','photo')}
    (O/(stem+'.json')).write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)

if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else 768)
