import numpy as np
from scipy.stats import rankdata

def row_auc(matrix,ql,gl,same=False):
    output=[];max_error=0.
    for i,score in enumerate(matrix):
        keep=np.ones(len(gl),dtype=bool)
        if same:keep[i]=False
        s=score[keep];y=gl[keep]==ql[i];p=int(y.sum());n=int((~y).sum())
        if not p or not n:output.append(float('nan'));continue
        value=(rankdata(s)[y].sum()-p*(p+1)/2)/(p*n);output.append(float(value))
        if i<8:
            direct=((s[y,None]>s[None,~y]).sum()+.5*(s[y,None]==s[None,~y]).sum())/(p*n)
            max_error=max(max_error,abs(float(value-direct)))
    assert max_error<1e-12
    return np.array(output),max_error

def report(embeddings,labels):
    reports={};arrays={}
    for direction,a,b,same in [('sketch_to_photo','q','g',False),('photo_to_sketch','g','q',False),('sketch_to_sketch','q','q',True),('photo_to_photo','g','g',True)]:
        rows={};checks={};ql=labels[a].numpy();gl=labels[b].numpy()
        for name,pair in embeddings.items():
            matrix=(pair[a].cuda()@pair[b].cuda().T).cpu().numpy()
            rows[name],checks[name]=row_auc(matrix,ql,gl,same)
        good=np.logical_and.reduce([np.isfinite(v) for v in rows.values()]);classes=np.unique(ql[good])
        macro={name:np.array([value[(ql==c)&good].mean() for c in classes]) for name,value in rows.items()}
        stats={name:dict(query_mean=float(value[good].mean()),class_macro=float(macro[name].mean()),per_class=dict(zip(map(str,classes.tolist()),macro[name].tolist()))) for name,value in rows.items()}
        contrasts={}
        for name in ('clip_visual','clip_semantic'):
            delta=macro['dinov2']-macro[name]
            boot=np.random.default_rng(137).choice(delta,(10000,len(delta)),replace=True).mean(1)
            contrasts['dinov2_minus_'+name]=dict(class_macro=float(delta.mean()),class_bootstrap_95=np.quantile(boot,[.025,.975]).tolist())
        reports[direction]=dict(stats=stats,contrasts=contrasts,metric_errors=checks,evaluable_queries=int(good.sum()))
        arrays[direction]=rows
    return reports,arrays