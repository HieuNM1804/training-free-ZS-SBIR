import torch

def grouped(x,labels,mask):
    value=x[mask].double();lab=labels[mask]
    means=torch.stack([value[lab==c].mean() for c in lab.unique()])
    return dict(count=len(value),mean=float(value.mean()),class_macro=float(means.mean()),
        class_se=float(means.std(unbiased=True)/len(means)**.5),classes=len(means))

def summarize(values,truth,labels):
    logits=values['logits'];winner=logits.argmax(-1);covered=truth>=0
    masks=dict(covered=covered,native_wrong=covered&(winner!=truth),native_correct=covered&(winner==truth))
    valid=torch.ones_like(logits,dtype=torch.bool)
    valid.scatter_(1,winner[:,None],False);valid.scatter_(1,truth.clamp_min(0)[:,None],False)
    target=logits.gather(1,truth.clamp_min(0)[:,None]);distance=(logits-target).abs().masked_fill(~valid,torch.inf)
    matched=distance.argmin(-1);ix=torch.arange(len(truth));rows={};observed={}
    for name in ['logits','enrichment','standardized','independent_standardized']:
        score=values[name];t=score[ix,truth.clamp_min(0)];gap=t-score[ix,matched]
        percentile=(((t[:,None]>score).double()+.5*(t[:,None]==score).double())*valid).sum(-1)/valid.sum(-1)
        data=dict(percentile=percentile,matched_win=(gap>0).double()+.5*(gap==0).double(),matched_gap=gap)
        observed[name]=data;rows[name]={k:{g:grouped(x,labels,m) for g,m in masks.items()} for k,x in data.items()}
    delta=observed['standardized']['percentile']-observed['logits']['percentile']
    result=grouped(delta,labels,masks['native_wrong'])
    gate=result['class_macro']>0 and rows['standardized']['matched_win']['native_wrong']['class_macro']>.5
    return dict(rows=rows,percentile_delta=result,gate_passed=gate,
        zero_variance=int(values['zero'].sum()),independent_zero_variance=int(values['independent_zero'].sum())),dict(
        observations=observed,matched=matched,valid=valid,groups=masks,winner=winner,truth=truth,labels=labels)
