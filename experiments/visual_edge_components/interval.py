"""Fixed 13,800 prefix, monotone sensitivity bounds, never impute individual scores."""
from partial import *
full=Bootstrap(b['class_ids']);assert np.all(b['class_ids'][N:]==24)
assert np.array_equal(full.draws,bs.draws)
results={}
for key,sub in [('hard',g),('all',np.ones(len(IDS),bool))]:
    sub0=sub[:N];miss=sub[N:].sum()
    for j in [5,13,11]:
        name=key+'-U9-'+m[j];item=results[name]={}
        for label,x in [('source',auc),('other',other),('ap',a),('hits',z['hits200'].astype(float)),('fix',100*h[:,3,:,1])]:
            top=200 if label=='hits' else 100
            num=bs.total(sub0*(x[:,6]-x[:,j]));den=bs.total(sub0*(h[:,3,0,0] if label=='fix' else np.ones(N)))
            assert np.all(abs(num)<=den*top+1.e-5)
            # Weighted rates have common denominator with 0 <= added weight <= miss.
            # (A +/- M*t)/(B+t) is monotone on t >= 0 when abs(A) <= M*B.
            subset=bs.ci(np.r_[num[:-1],0.],np.r_[den[:-1],0.])
            lo=num.copy();hi=num.copy();lo[-1]-=top*miss;hi[-1]+=top*miss;den[-1]+=miss
            both=[full.ci(v,den)for v in [lo,hi]]
            item[label]=dict(complete24=subset,lower_endpoint=[v['ci95'][0]for v in both],mean_bounds=[v['mean']for v in both])
        print(name,[(k,tuple(round(float(v),3)for v in row['lower_endpoint']))for k,row in item.items()])
write('triage.json',results)
