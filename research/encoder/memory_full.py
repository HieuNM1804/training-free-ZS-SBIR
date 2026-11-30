from pathlib import Path
import sys,json,time,hashlib
import torch
P=Path('/kaggle/working/clip-rank');O=P/'independent-photo-memory'
sys.path[:0]=[str(P/'independent-encoder-diagnosis'),str(P/'contour-occupancy'),str(P/'finch-group-diagnosis'),str(P/'two-mechanism-feasibility')]
from inference import load_model,fingerprint,encode
import data
from metrics import evaluate
from banks import neighbors,donor_mean

@torch.inference_mode()
def main(split):
    assert Path('/kaggle/working').is_dir();torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    start=time.time();classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
    paths,ql,q=data.load('sketch',classes);gallery,gl,g=data.load('photo',classes)
    old=torch.load(P/'two-mechanism-feasibility'/('full-'+split+'.pt'),weights_only=True);sel=torch.arange(len(q))
    assert torch.equal(ql[sel],old['query_labels']) and torch.equal(gl,old['gallery_labels'])
    db=torch.load(P/'drawing.pt',weights_only=True).cuda();pb=torch.load(P/'photo.pt',weights_only=True).cuda()
    qp=(100*q.cuda()@db.T).softmax(-1).mean(1)[sel];gp=(100*g.cuda()@pb.T).softmax(-1)
    clip_ids=torch.load(P/'two-mechanism-feasibility'/(split+'-banks.pt'),weights_only=True)['neighbors'].cuda()
    dino_ids=torch.load(O/(split+'-neighbors.pt'),weights_only=True)['dino'].cuda()
    saved=dict(selected=sel,query_labels=ql[sel],gallery_labels=gl);reports={};checks={};base=None
    for name,ids in [('baseline',None),('clip64',clip_ids),('dino64',dino_ids)]:
        photo=gp if ids is None else donor_mean(gp,ids)
        if ids is not None:
            err=float((photo[:8].double()-gp[ids[:8]].double().mean(1)).abs().max());assert err<2e-6;checks[name+'_mean_error']=err
        ap,pr,checks[name]=evaluate(qp,photo,ql[sel],gl,split)
        if base is None:base=ap
        saved[name+'_ap']=ap;saved[name+'_precision']=pr;reports[name]=data.summary(ap,pr,base)
        print(name,reports[name],flush=True)
    checks['baseline_replay']=float((base-old['native_ap']).abs().max());assert checks['baseline_replay']<2e-6
    checks['clip64_replay']=float((saved['clip64_ap']-old['native_donor64_ap']).abs().max());assert checks['clip64_replay']<2e-6
    pilot=torch.load(O/(split+'.pt'),weights_only=True);subset=pilot['selected']
    checks['pilot_replay']={n:float((saved[n+'_ap'][subset]-pilot[n+'_ap']).abs().max()) for n in ['baseline','clip64','dino64']}
    assert max(checks['pilot_replay'].values())<2e-6
    torch.save(saved,O/('full-'+split+'.pt'))
    out=dict(split=split,reports=reports,checks=checks,seconds=time.time()-start,gradients=False,training=False,novelty='low, independent retrieval encoder memory')
    (O/('full-'+split+'.json')).write_text(json.dumps(out,indent=2));print('DONE',split,flush=True)

if __name__=='__main__':
    for s in sys.argv[1:]:main(s)