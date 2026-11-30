"""Full Ext-1 interval ceiling; exact AP ranks checked against canonical KD."""
import sys,json,hashlib,time
from pathlib import Path
import torch
P=Path('/kaggle/working/clip-rank');O=P/'gallery-mirror-identification'
sys.path.insert(0,str(P/'contour-occupancy'));sys.path.insert(0,str(O))
from data import load
from metrics import evaluate_scores

def ap_at_rank(scores,ql,gl,optimistic=False):
    rel=ql[:,None]==gl[None]
    if optimistic:
        tie=rel.int().argsort(dim=1,descending=True,stable=True)
        local=scores.gather(1,tie).argsort(dim=1,descending=True,stable=True)
        rank=tie.gather(1,local)
    else:rank=scores.argsort(1,descending=True)
    hit=rel.gather(1,rank)
    precision=hit.cumsum(1).double()/torch.arange(1,len(gl)+1,device=scores.device)
    return (precision*hit).sum(1)/rel.sum(1)

@torch.inference_mode()
def main(part):
    assert P.is_dir();torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    start=time.time();classes=json.loads((P/'sketchy/classes.json').read_text())['sketchy_1']
    _,ql,q=load('sketch',classes);_,gl,g=load('photo',classes)
    ix=torch.arange(len(q))[part::2];ql=ql[ix];q=q[ix].cuda();glc=gl.cuda()
    feature=torch.load(O/'sketchy_1-features.pt',weights_only=True)
    assert torch.equal(feature['labels'],gl)
    t=torch.load(P/'drawing.pt',weights_only=True).float().cuda();u=torch.load(P/'photo.pt',weights_only=True).float().cuda()
    qp=(100*q@t.T).softmax(-1).mean(1)
    gp=(100*feature['features'].cuda()@u.T).softmax(-1)
    cached=(100*g.cuda()@u.T).softmax(-1)
    rows={k:[] for k in ('cached','native','mean','upper')};errors={}
    for off in range(0,len(ix),128):
        z=qp[off:off+128];labels=ql[off:off+128];r=labels.cuda()[:,None]==glc[None]
        a=z@gp[:,0].T;b=z@gp[:,1].T
        scores=dict(cached=z@cached.T,native=a,mean=(a+b)/2,upper=torch.where(r,a.maximum(b),a.minimum(b)))
        for name,s in scores.items():
            ap=ap_at_rank(s,labels.cuda(),glc,name=='upper');rows[name].append(ap.cpu())
            if off==0:
                kd=evaluate_scores(s[:32],labels[:32],gl,'sketchy_1')[0]
                err=float((ap[:32].cpu()-kd).abs().max());errors[name]=err
                assert err<1e-5,(name,err)
        if off%1024==0:print('scored',part,off,'seconds',time.time()-start,flush=True)
    rows={k:torch.cat(v) for k,v in rows.items()};rows['indices']=ix
    assert (rows['upper']+2e-6>=rows['native']).all()
    assert (rows['upper']+2e-6>=rows['mean']).all()
    path=O/('full-'+str(part)+'.pt');torch.save(rows,path)
    report=dict(part=part,queries=len(ix),seconds=time.time()-start,canonical_subset_max_errors=errors,evidence_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (O/('full-'+str(part)+'.json')).write_text(json.dumps(report,indent=2));print(json.dumps(report))

if __name__=='__main__':main(int(sys.argv[1]))
