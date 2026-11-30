import torch
import numpy as np
from scipy.stats import kurtosis

def centered_unit(x):
    return torch.nn.functional.normalize(x-x.mean(-1,keepdim=True),dim=-1)

def select(x):
    x=x[:,1:].float();center=x-x.mean(-1,keepdim=True)
    variance=center.square().mean(-1)
    k=center.pow(4).mean(-1)/variance.square().clamp_min(1e-30)-3
    k=torch.where(variance>0,k,torch.zeros_like(k))
    order=k.argsort(dim=1);rows=torch.arange(len(x),device=x.device)
    out={}
    for name,ids in [('maximum',order[:,-1]),('median',order[:,len(order[0])//2])]:
        token=x[rows,ids];c=token-token.mean(-1,keepdim=True)
        energy=c.square();values,coordinates=energy.topk(4,dim=-1)
        out[name]=dict(vector=token.cpu(),kurtosis=k[rows,ids].cpu(),
            top4_fraction=(values.sum(-1)/energy.sum(-1).clamp_min(1e-30)).cpu(),
            coordinate=coordinates[:,0].cpu(),position=ids.cpu())
    reference=kurtosis(x[:2,:3].cpu().double().numpy(),axis=-1,fisher=True,bias=True)
    finite=np.isfinite(reference)
    actual=k[:2,:3].cpu().numpy()
    error=float(np.max(abs(reference[finite]-actual[finite]))) if finite.any() else 0.
    assert np.all(actual[~finite]==0)
    assert error<2e-3,error
    return out,error

def summary(q,g,blank):
    reports=[]
    for layer in range(12):
        row=dict(layer=layer+1)
        for name in ('maximum','median'):
            a=centered_unit(q[name]['vector'][:,layer]);b=centered_unit(g[name]['vector'][:,layer])
            cross=a@b.T
            report=dict(cross_median=float(cross.median()),cross_mean=float(cross.mean()))
            for role,item,v in [('sketch',q,a),('photo',g,b)]:
                same=v@v.T;keep=~torch.eye(len(v),dtype=torch.bool)
                count=torch.bincount(item[name]['coordinate'][:,layer],minlength=v.shape[-1])
                entry=dict(kurtosis_median=float(item[name]['kurtosis'][:,layer].median()),
                    top4_fraction_median=float(item[name]['top4_fraction'][:,layer].median()),
                    within_median=float(same[keep].median()),within_mean=float(same[keep].mean()),
                    most_common_coordinate=int(count.argmax()),coordinate_frequency=float(count.max()/count.sum()))
                for reference,states in blank.items():
                    match=v@centered_unit(states[layer,1:]).T
                    entry[reference+'_maximum_correlation_median']=float(match.max(1).values.median())
                report[role]=entry
            row[name]=report
        reports.append(row)
    return reports
