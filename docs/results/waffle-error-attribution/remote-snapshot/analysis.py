"""Evaluation-only decomposition; no oracle choices enter retrieval."""
import torch

def analyze(rows):
    n=rows['native_ap'];q=rows['query_ap'];g=rows['gallery_ap'];b=rows['both_ap']
    effects={'query':100*(q-n),'gallery':100*(g-n),'interaction':100*(b-q-g+n),'both':100*(b-n)}
    labels=rows['labels'];classes=labels.unique();gen=torch.Generator().manual_seed(93242)
    out={'effects':{},'groups':{},'oracle':{}}
    for name,d in effects.items():
        means=torch.stack([d[labels==c].mean() for c in classes])
        sampled=means[torch.randint(len(means),(5000,len(means)),generator=gen)].mean(1)
        out['effects'][name]={'query_mean':d.mean().item(),'query_se':d.std().item()/len(d)**.5,'class_mean':means.mean().item(),'class_ci95':sampled.quantile(torch.tensor([.025,.975])).tolist()}
    masks={'name_changed':rows['query_name_changed'],'name_unchanged':~rows['query_name_changed'],'baseline_ap_below_half':n<.5,'baseline_ap_at_least_half':n>=.5,'entropy_increased':rows['query_entropy_change']>0,'entropy_not_increased':rows['query_entropy_change']<=0}
    for name,mask in masks.items():
        out['groups'][name]={'n':int(mask.sum()),'fraction':mask.float().mean().item(),'baseline_mAP':100*n[mask].mean().item(),'delta_query':effects['query'][mask].mean().item(),'delta_gallery':effects['gallery'][mask].mean().item(),'delta_both':effects['both'][mask].mean().item()}
    for name,items in [('native_or_both',[n,b]),('four_fixed_readers',[n,q,g,b])]:
        best=torch.stack(items).max(0).values
        out['oracle'][name]={'mAP':100*best.mean().item(),'delta_mAP':100*(best-n).mean().item(),'label_assisted_upper_bound_only':True}
    out['identity_max_error']=(effects['both']-effects['query']-effects['gallery']-effects['interaction']).abs().max().item()
    assert out['identity_max_error']<2e-5
    out['limitations']='Repeatedly inspected Sketchy splits; factorial effects apply to these fixed banks only. Class intervals are macro estimates. Oracle uses evaluation labels and is not deployable.'
    return out
