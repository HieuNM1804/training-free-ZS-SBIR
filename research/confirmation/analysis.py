import torch

def contrasts(saved):
    labels=saved['query_labels'];classes=labels.unique();out={}
    for reference in ('baseline','budget','donor64'):
        delta=100*(saved['independent_ap']-saved[reference+'_ap'])
        macro=torch.stack([delta[labels==c].mean() for c in classes])
        gen=torch.Generator().manual_seed(137)
        ids=torch.randint(len(macro),(10000,len(macro)),generator=gen)
        bootstrap=macro[ids].mean(1)
        out[reference]=dict(query_mean=float(delta.mean()),query_paired_se=float(delta.std()/len(delta)**.5),
            class_macro=float(macro.mean()),class_bootstrap_95=bootstrap.quantile(torch.tensor([.025,.975])).tolist(),
            improved=int((delta>1e-5).sum()),harmed=int((delta< -1e-5).sum()),
            caveat='class resampling conditional on this fixed split and fitted-free partition')
    return out
