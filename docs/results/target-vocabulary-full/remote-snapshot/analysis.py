import numpy as np
import torch

def compare(delta,labels):
    d=delta.double().cpu().numpy();y=labels.cpu().numpy();classes=np.unique(y)
    sums=np.array([d[y==c].sum() for c in classes]);counts=np.array([(y==c).sum() for c in classes])
    idx=np.random.default_rng(42).integers(len(classes),size=(2000,len(classes)))
    sampled=100*sums[idx].sum(1)/counts[idx].sum(1)
    return dict(delta_mAP=float(d.mean()*100),class_bootstrap_ci95=np.quantile(sampled,[.025,.975]).tolist(),replicates=2000,class_deltas={str(int(c)):float(100*s/n) for c,s,n in zip(classes,sums,counts)},improved_classes=int((sums>0).sum()),harmed_classes=int((sums<0).sum()),total_classes=len(classes))

def analyze(saved,classes,missing):
    labels=saved['query_labels'];comparisons={}
    base=saved['baseline_ap']
    for name in ['baseline_donor64','augmented','augmented_donor64','closed','closed_donor64','random_augmented','random_augmented_donor64']:
        comparisons[name+'_vs_baseline']=compare(saved[name+'_ap']-base,labels)
    for name in ['baseline_donor64','augmented','random_augmented_donor64']:
        comparisons['augmented_donor64_vs_'+name]=compare(saved['augmented_donor64_ap']-saved[name+'_ap'],labels)
    interaction=saved['augmented_donor64_ap']-saved['augmented_ap']-saved['baseline_donor64_ap']+base
    comparisons['factorial_interaction']=compare(interaction,labels)
    def canon(s):return ' '.join(s.lower().replace('_',' ').replace('-',' ').split())
    membership=torch.tensor([canon(c) in set(missing) for c in classes])
    groups={}
    for name,which in [('missing_names',membership),('already_present',~membership)]:
        mask=which[labels]
        groups[name]=dict(queries=int(mask.sum()),classes=[c for c,flag in zip(classes,which) if flag])
        if mask.any():
            for condition in ['augmented','augmented_donor64']:
                groups[name][condition+'_delta_mAP']=float((saved[condition+'_ap'][mask]-base[mask]).double().mean()*100)
    return dict(comparisons=comparisons,name_coverage_groups=groups)
