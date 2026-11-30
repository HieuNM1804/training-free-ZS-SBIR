import torch

def posterior(x,bank):
    out=[]
    for chunk in x.split(512):
        p=(100*chunk.cuda()@bank.T).softmax(-1)
        out.append(p.mean(1) if p.ndim==3 else p)
    return torch.cat(out)

def comparisons(saved):
    label=saved['query_labels'];classes=label.unique();out={}
    plain=saved['public_ap']-saved['baseline_ap']
    grouped=saved['public_grouped_ap']-saved['native_grouped_ap']
    for name,delta in dict(ungrouped_vocabulary=plain,grouped_vocabulary=grouped,interaction=grouped-plain).items():
        delta=100*delta
        macro=torch.stack([delta[label==c].mean() for c in classes])
        idx=torch.randint(len(macro),(10000,len(macro)),generator=torch.Generator().manual_seed(137))
        out[name]=dict(query_mean=float(delta.mean()),class_macro=float(macro.mean()),
            class_bootstrap_95=macro[idx].mean(1).quantile(torch.tensor([.025,.975])).tolist(),
            per_class=macro.tolist())
    return out

def check_means(x,c,m):
    error=0.
    for k in c.unique()[:8].tolist():
        direct=x[c.cuda()==k].double().mean(0)
        error=max(error,float((direct-m[k].double()).abs().max()))
    assert error<2e-6,error
    return error