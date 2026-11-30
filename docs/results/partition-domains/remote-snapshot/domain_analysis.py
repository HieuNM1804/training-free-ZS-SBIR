import torch

def contrast(saved):
    labels=saved['query_labels'];classes=labels.unique();out={}
    changes={
        'interaction':saved['both_ap']-saved['sketch_ap']-saved['photo_ap']+saved['baseline_ap'],
        'sketch_given_photo':saved['both_ap']-saved['photo_ap'],
        'photo_given_sketch':saved['both_ap']-saved['sketch_ap']}
    for name,value in changes.items():
        delta=100*value;macro=torch.stack([delta[labels==c].mean() for c in classes])
        indices=torch.randint(len(macro),(10000,len(macro)),generator=torch.Generator().manual_seed(137))
        out[name]=dict(query_mean=float(delta.mean()),query_se=float(delta.std()/len(delta)**.5),
            class_macro=float(macro.mean()),class_bootstrap_95=macro[indices].mean(1).quantile(torch.tensor([.025,.975])).tolist())
    return out

def check_means(features,labels,means):
    errors=[]
    for group in torch.unique(labels)[:8].tolist():
        direct=features[labels.to(features.device)==group].double().mean(0)
        errors.append(float((direct-means[group].double()).abs().max()))
    assert max(errors)<2e-6
    return max(errors)
