import numpy as np
from scipy.special import xlogy
from scipy.spatial.distance import jensenshannon

def histogram(words):return np.bincount(words,minlength=601).astype(float)

def js(a,b):
    p=a/a.sum();q=b/b.sum();m=(p+q)/2
    value=float(.5*(xlogy(p,p).sum()+xlogy(q,q).sum())-xlogy(m,m).sum())
    error=abs(value-float(jensenshannon(a,b)**2));assert error<1e-12
    return value,error

def assess(votes,ql,gl,n):
    rng=np.random.default_rng(137);rows=[];max_error=0.
    for c in range(n):
        qi=rng.permutation(np.flatnonzero(ql==c));gi=rng.permutation(np.flatnonzero(gl==c))
        m=min(len(qi),len(gi))//2;assert m>0
        hist={}
        for domain,ids in [('query',qi),('photo',gi)]:
            for bank in ['drawing','photo']:
                v=votes[domain][bank]
                hist[domain+'_'+bank]=[histogram(v[ids[:m]]),histogram(v[ids[m:2*m]])]
        row=dict(samples=m,counts={k:[a.tolist() for a in h] for k,h in hist.items()},comparisons={})
        for qb in ['drawing','photo']:
            for gb in ['drawing','photo']:
                q=hist['query_'+qb];g=hist['photo_'+gb]
                cross,ce=js(q[0],g[0]);within_q,qe=js(*q);within_g,ge=js(*g)
                max_error=max(max_error,ce,qe,ge)
                row['comparisons'][qb+'_'+gb]=dict(cross=cross,query_within=within_q,photo_within=within_g,excess=cross-(within_q+within_g)/2)
        row['prompt_shift']={}
        for domain in ['query','photo']:
            value,error=js(hist[domain+'_drawing'][0],hist[domain+'_photo'][0]);max_error=max(max_error,error)
            row['prompt_shift'][domain]=value
        rows.append(row)
    summary={};ix=np.random.default_rng(42).integers(n,size=(2000,n))
    for name in rows[0]['comparisons']:
        cross=np.array([r['comparisons'][name]['cross'] for r in rows]);excess=np.array([r['comparisons'][name]['excess'] for r in rows])
        summary[name]=dict(median_cross=float(np.median(cross)),mean_excess=float(excess.mean()),positive_excess_classes=int((excess>0).sum()),excess_ci95=np.quantile(excess[ix].mean(1),[.025,.975]).tolist())
    return rows,dict(comparisons=summary,independent_js_max_error=max_error,prompt_switch={d:float((v['drawing']!=v['photo']).mean()) for d,v in votes.items()},median_prompt_js={d:float(np.median([r['prompt_shift'][d] for r in rows])) for d in ['query','photo']})
