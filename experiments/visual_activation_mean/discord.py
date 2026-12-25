"""Descriptive query-level sign conflicts after scoring. No input to the ranking."""
from report import load, Bootstrap, write, np
meta,z=load()
bs=Bootstrap(z['class_ids'])
i,j=[meta['modes'].index(k) for k in ['Both','FP']]
a=z['pair_changes'][:,meta['pairs'].index([i,j])].astype(float)
pairs=a[:,0]-a[:,1]
def diff(k):return z[k][:,i].astype(float)-z[k][:,j].astype(float)
ap=100*diff('ap_all');short=100*diff('ap200');hits=diff('hits200')
assert pairs.sum()==261131548 and hits.sum()==13385
assert np.allclose(ap.mean(),-0.48190270572815647)
out={}
for k,x in [('pair',pairs),('ap200',short),('hits',hits)]:
    out[k]={}
    for name,cond in [('gain',x>0),('gain_loss',(x>0)&(ap<0)),('loss_gain',(x<0)&(ap>0)),('either',x*ap<0)]:
        out[k][name]=dict(queries=cond.sum(),fraction=bs.ci(bs.total(cond.astype(float))),ap_contribution=bs.ci(bs.total(ap*cond)),pair_delta=int(pairs[cond].sum()),hit_delta=int(hits[cond].sum()))
write('effects.json',out)
for k,row in out.items():print(k,[(l,s['queries'],s['pair_delta'],s['hit_delta']) for l,s in row.items()])
