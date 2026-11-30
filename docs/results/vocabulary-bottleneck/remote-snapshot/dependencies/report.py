"""Paired factorial contrasts; labels are used only after ranking."""
import torch

def interactions(saved):
    y=saved['query_labels'];base=saved['native_ap'];donor=saved['native_donor64_ap']
    out={}
    for name in ('waffle','dualprompt'):
        text=saved[name+'_ap'];combined=saved[name+'_donor64_ap']
        interaction=100*(combined-text-donor+base)
        delta_text=text-base;delta_donor=donor-base
        classes=torch.unique(y)
        macro=torch.stack([interaction[y==c].mean() for c in classes])
        gen=torch.Generator().manual_seed(42)
        resamples=torch.randint(len(macro),(10000,len(macro)),generator=gen)
        boot=macro[resamples].mean(1)
        out[name]=dict(interaction_query_mean=float(interaction.mean()),
            interaction_query_se=float(interaction.std()/len(y)**.5),
            interaction_class_macro=float(macro.mean()),
            class_bootstrap_interval=boot.quantile(torch.tensor([.025,.975])).tolist(),
            text_gain=float(100*delta_text.mean()),donor_gain=float(100*delta_donor.mean()),
            combined_gain=float(100*(combined-base).mean()),
            incremental_over_donor=float(100*(combined-donor).mean()),
            both_help=int(((delta_text>1e-5)&(delta_donor>1e-5)).sum()),
            text_only_helps=int(((delta_text>1e-5)&(delta_donor<=1e-5)).sum()),
            donor_only_helps=int(((delta_text<=1e-5)&(delta_donor>1e-5)).sum()),
            neither_helps=int(((delta_text<=1e-5)&(delta_donor<=1e-5)).sum()))
    return out
