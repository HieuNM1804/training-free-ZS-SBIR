import numpy as np
from scipy.stats import rankdata

def auc(y,s):
    y=np.asarray(y,dtype=bool);s=np.asarray(s,dtype=float)
    n=int(y.sum());m=int((~y).sum())
    if n==0 or m==0:return None
    value=float((rankdata(s)[y].sum()-n*(n+1)/2)/(n*m))
    direct=float(((s[y,None]>s[None,~y]).sum()+.5*(s[y,None]==s[None,~y]).sum())/(n*m))
    assert abs(value-direct)<1e-12
    return value

def summarize(scores,ql,gl,qp,gp):
    out={}
    for condition in ('all_mapped','purity_08'):
        qi=np.arange(len(ql)) if condition=='all_mapped' else np.flatnonzero(qp>=.8)
        gi=np.arange(len(gl)) if condition=='all_mapped' else np.flatnonzero(gp>=.8)
        y=ql[qi,None]==gl[None,gi];reports={};rows={}
        for name,s in scores.items():
            v=s[np.ix_(qi,gi)];row=np.array([auc(a,b) for a,b in zip(y,v)],dtype=float)
            good=np.isfinite(row);classes=np.unique(ql[qi][good])
            macro=np.array([row[(ql[qi]==c)&good].mean() for c in classes])
            reports[name]=dict(pair_auc=auc(y.flatten(),v.flatten()),class_macro_auc=float(macro.mean()) if len(macro) else None,
                evaluable_query_groups=int(good.sum()),class_count=len(classes),per_class=dict(zip(map(str,classes.tolist()),macro.tolist())))
            rows[name]=row
        contrasts={}
        for name in ('literal','text','semantic'):
            delta=rows['taxonomy']-rows[name];good=np.isfinite(delta);classes=np.unique(ql[qi][good])
            macro=np.array([delta[(ql[qi]==c)&good].mean() for c in classes])
            boot=np.random.default_rng(137).choice(macro,(10000,len(macro)),replace=True).mean(1) if len(macro) else None
            contrasts['taxonomy_minus_'+name]=dict(class_macro=float(macro.mean()) if len(macro) else None,
                class_bootstrap_95=np.quantile(boot,[.025,.975]).tolist() if boot is not None else None)
        out[condition]=dict(query_groups=len(qi),gallery_groups=len(gi),positive_pairs=int(y.sum()),negative_pairs=int((~y).sum()),reports=reports,contrasts=contrasts)
    return out