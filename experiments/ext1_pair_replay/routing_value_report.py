from pathlib import Path
import hashlib,numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay';sha=lambda t:hashlib.sha256(t.read_bytes()).hexdigest()
assert sha(d/'routing_value-plan.md')=='352213875184a95e418a373610d1c7feb0071031d48673b549420a04797a0c0c'
a=np.load(d/'routing_value.npz');b=np.load(d/'word_collision.npz');C=np.load(d/'cross_distractor.npz');r=np.load(d.parent/'ext1-visual-error-audit/results/recorded.npz')
y=b['y'];L=b['gl'];G=b['gt'];flags=np.load(d/'distractor_trade.npz')['flags'][0];np.testing.assert_array_equal(r['class_id'],y)
x=a['x'].astype(float)*100;cost=a['cost']*100;ap=x[:,:,0];hist=r['ap_p'][:,0].astype(float)*100
assert a['code']==sha(p.with_name('routing_value.py')) and a['evaluator']==b['evaluator'] and a['rank']==12 and a['err']<1e-5
assert x.shape==(4,14179,2) and np.isfinite(x).all() and np.max(abs(cost[0]-C['x'][:,3]*100))<1e-6
np.testing.assert_allclose(ap[0],np.load(d/'single_ray.npz')['x'][:,197]*100,atol=0.0001)
w=np.random.default_rng(42).multinomial(25,np.ones(25)/25,5000)
def show(lab,v,k=y):
 n=np.bincount(k);t=np.bincount(k,v);ci=np.quantile((w@t)/(w@n),[.025,.975]);print(lab,'%.6f [%.6f %.6f] %d/25'%(v.mean(),*ci,(t>0).sum()))
print(a['gpu'],a['err'],a['rank']);print('AP P100',x.mean(1));print('cost',cost.mean(1))
for i in [1,2,3]:
 gain=ap[i]-ap[0];save=cost[0]-cost[i]
 for key,t in [('gain',gain),('hist',ap[i]-hist),('flag saving',save),('rest',gain-save)]:show(str(i)+key,t)
show('photo-sketch',ap[2]-ap[1]);show('interaction',ap[3]+ap[0]-ap[1]-ap[2]);print('cos norm',a['sketch'].astype(float).mean(0),a['photo'].astype(float).mean(0))
photo=a['photo'][:,0];vals=[];k=[]
for g in np.unique(L*601+G):
 h=L*601+G==g;u=photo[h&flags];v=photo[h&~flags]
 if len(u)*len(v):
    vals.append(((u[:,None]>v)+.5*(u[:,None]==v)).ravel());k.append(np.full(len(u)*len(v),g//601))
show('matched AUC-50',(np.concatenate(vals)-.5)*100,np.concatenate(k));print('pairs',sum(map(len,vals)))
