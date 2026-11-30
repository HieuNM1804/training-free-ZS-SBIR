"""Full-gallery scores, admissible label oracle and interval upper bound."""
import json,hashlib,time
from pathlib import Path
import torch
from data import evaluate,summary
from metrics import evaluate_scores,extreme_scores,optimistic_bound,verify_synthetic
P=Path('/kaggle/working/clip-rank');O=P/'gallery-mirror-identification'

@torch.inference_mode()
def finish(split,ix,ql,gl,q,g,feature,checks):
    begin=time.time();t=torch.load(P/'drawing.pt',weights_only=True).float().cuda()
    u=torch.load(P/'photo.pt',weights_only=True).float().cuda()
    qp=(100*q.cuda()@t.T).softmax(-1).mean(1)
    cached=(100*g.cuda()@u.T).softmax(-1)
    gp=(100*feature.cuda()@u.T).softmax(-1)
    base=evaluate(qp,cached,ql,gl,split)
    replay=evaluate_scores(qp@cached.T,ql,gl,split)
    assert torch.equal(base[0],replay[0]) and torch.equal(base[1],replay[1])
    s0=qp@gp[:,0].T;s1=qp@gp[:,1].T
    scores=dict(native=s0,flipped=s1,mean_posterior=(s0+s1)/2)
    scores['label_extreme']=extreme_scores(s0,s1,ql,gl)
    rows=dict(indices=ix,labels=ql,baseline_ap=base[0],baseline_p=base[1])
    report=dict(split=split,queries=len(ix),gallery=len(g),baseline=summary(*base),checks=checks,conditions={},diagnostic_only=True,no_gradients_or_training=True,oracle_uses_evaluation_labels=True)
    for name,s in scores.items():
        ap,pr,_=evaluate_scores(s,ql,gl,split)
        rows[name+'_ap']=ap;rows[name+'_p']=pr
        report['conditions'][name]=summary(ap,pr,base[0]);print(name,report['conditions'][name],flush=True)
    bound=optimistic_bound(scores['label_extreme'],ql,gl,split)
    for name in scores:assert (bound+2e-6>=rows[name+'_ap']).all(),name
    report['bound_minus_canonical_extreme_max_abs_ap']=float((bound-rows['label_extreme_ap']).abs().max())
    rows['interval_upper_bound_ap']=bound
    report['interval_upper_bound']=dict(mAP=100*float(bound.mean()),delta_native=100*float((bound-rows['native_ap']).mean()),relaxed_positive_deletion=split=='sketchy_2',not_deployable=True)
    report['metric_synthetic_check']=verify_synthetic()
    report['seconds_evaluation']=time.time()-begin
    torch.save(rows,O/(split+'.pt'));torch.save(dict(query_posterior=qp.cpu(),gallery_posterior=gp.cpu(),ql=ql,gl=gl),O/(split+'-posteriors.pt'))
    report['evidence_sha256']=hashlib.sha256((O/(split+'.pt')).read_bytes()).hexdigest()
    (O/(split+'.json')).write_text(json.dumps(report,indent=2))
