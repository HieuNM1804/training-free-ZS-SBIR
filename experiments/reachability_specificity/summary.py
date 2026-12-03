from pathlib import Path
import torch
P=Path('/kaggle/working/clip-rank')

def aggregate(v,labels,mask):
    x=v[mask].double();y=labels[mask]
    per_class=torch.stack([x[y==c].mean() for c in y.unique()])
    return dict(count=len(x),mean=float(x.mean()),class_macro=float(per_class.mean()),
        positive_classes=int((per_class>0).sum()),classes=len(per_class))

def summarize(v,roles,labels,split):
    truth=roles['truth'];winner=v['winner'];covered=truth>=0;wrong=covered&(winner!=truth)
    masks=dict(covered=covered,native_wrong=wrong,native_correct=covered&~wrong)
    valid=torch.ones_like(v['bound'],dtype=torch.bool)
    valid.scatter_(1,winner[:,None],False);valid.scatter_(1,truth.clamp_min(0)[:,None],False)
    native=v['logits'];target=native.gather(1,truth.clamp_min(0)[:,None])
    distance=(native-target).abs().masked_fill(~valid,torch.inf)
    matched=distance.argmin(-1);ix=torch.arange(len(truth));observations={};rows={}
    for name in ['logits','bound','shared']:
        matrix=v[name];target=matrix[ix,truth.clamp_min(0)]
        higher=(target[:,None]>matrix).double()+.5*(target[:,None]==matrix).double()
        percentile=(higher*valid).sum(-1)/valid.sum(-1)
        matched_gain=target-matrix[ix,matched]
        non_target_positive=((matrix>2e-5)&valid).sum(-1).double()/valid.sum(-1)
        values=dict(percentile=percentile,matched_gain=matched_gain,
            matched_win=(matched_gain>0).double()+.5*(matched_gain==0).double(),
            non_target_positive=non_target_positive)
        observations[name]=values
        rows[name]={key:{group:aggregate(x,labels,mask) for group,mask in masks.items()} for key,x in values.items()}
    delta=observations['bound']['percentile']-observations['logits']['percentile']
    class_gain=aggregate(delta,labels,wrong)
    prior=torch.load(P/'value-reachability-v1'/(split+'-evidence.pt'),map_location='cpu',weights_only=True)
    assert torch.equal(prior['truth'],truth) and torch.equal(prior['rival'][wrong],winner[wrong])
    error=float((v['bound'][ix[wrong],truth[wrong]]-prior['observations']['bound'][wrong]).abs().max())
    assert error<2e-5,error
    matched_stats=rows['bound']['matched_gain']['native_wrong']
    passed=(class_gain['class_macro']>0 and matched_stats['positive_classes']>matched_stats['classes']/2)
    return dict(rows=rows,percentile_delta=class_gain,gate_passed=passed,prior_oracle_max_error=error),dict(
        observations=observations,matched=matched,valid=valid,truth=truth,labels=labels,groups=masks)
