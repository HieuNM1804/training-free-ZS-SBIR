"""Canonical KD check on every query in both complete Ext-1 partitions."""
from full_bound import *

@torch.inference_mode()
def verify(part):
    assert P.is_dir();torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    start=time.time();classes=json.loads((P/'sketchy/classes.json').read_text())['sketchy_1']
    _,ql,q=load('sketch',classes);_,gl,g=load('photo',classes)
    saved=torch.load(O/('full-'+str(part)+'.pt'),weights_only=True)
    ix=saved['indices'];q=q[ix].cuda();ql=ql[ix];glc=gl.cuda()
    feature=torch.load(O/'sketchy_1-features.pt',weights_only=True)['features'].cuda()
    t=torch.load(P/'drawing.pt',weights_only=True).float().cuda();u=torch.load(P/'photo.pt',weights_only=True).float().cuda()
    qp=(100*q@t.T).softmax(-1).mean(1);gp=(100*feature@u.T).softmax(-1)
    cached=(100*g.cuda()@u.T).softmax(-1);errors={};outputs={}
    for off in range(0,len(ix),128):
        z=qp[off:off+128];labels=ql[off:off+128];rel=labels.cuda()[:,None]==glc[None]
        a=z@gp[:,0].T;b=z@gp[:,1].T
        scores=dict(cached=z@cached.T,native=a,mean=(a+b)/2,upper=torch.where(rel,a.maximum(b),a.minimum(b)))
        for name,s in scores.items():
            ap,_,_=evaluate_scores(s,labels,gl,'sketchy_1')
            formula=ap_at_rank(s,labels.cuda(),glc,False).cpu()
            err=float((formula-ap).abs().max());errors[name]=max(errors.get(name,0.),err)
            assert err<1e-5,(name,off,err)
            if name=='upper':assert (saved[name][off:off+len(ap)]+2e-6>=ap).all()
            else:assert (saved[name][off:off+len(ap)]-ap).abs().max()<1e-5
            outputs.setdefault(name,[]).append(ap)
        if off%2048==0:print('verified',part,off,'seconds',time.time()-start,flush=True)
    rows={k:torch.cat(v) for k,v in outputs.items()};rows['indices']=ix
    path=O/('full-canonical-'+str(part)+'.pt');torch.save(rows,path)
    report=dict(part=part,queries=len(ix),all_queries_checked=True,max_ap_errors=errors,canonical_mAP={k:100*float(rows[k].double().mean()) for k in outputs},seconds=time.time()-start,evidence_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (O/('full-canonical-'+str(part)+'.json')).write_text(json.dumps(report,indent=2));print(json.dumps(report))

if __name__=='__main__':verify(int(sys.argv[1]))
