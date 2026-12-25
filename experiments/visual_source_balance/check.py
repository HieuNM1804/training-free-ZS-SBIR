from pathlib import Path
import json,hashlib,numpy as np
from sampling import pick
r=Path('ket-qua/anh-anh/P162');read=lambda p:json.loads(p.read_bytes());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
ver=read(r/'source.json');assert sha(r/'observed.json')==ver['sha'] and sha(Path(__file__).with_name('summary.py'))==ver['summary']
for k,v in read(r/'lock.json')['files'].items():assert sha(Path(__file__).with_name(k))==v
ids,M,h=read(r/'observed.json');assert h==ver['actual']
rows={};names=['CLIP','FP','Psham','B10','VP','VQ','VV','A11','NP','P01']
for f in (r.parent/'P158/segments').glob('*/*.json'):
 q=read(f);ptr=f.with_suffix('.npz');assert sha(ptr)==q['sha'];ind=[q['modes'].index(k)for k in names]
 with np.load(ptr)as z:rows.update(zip(z['sketches'],z['ap_all'][:,ind]))
S=sorted(rows);assert ids==pick(S);ap=100*np.stack([rows[S[i]]for i in ids]).reshape(25,100,-1).mean(1)
z=np.concatenate([np.array(M)*np.array([1000,100,100,100,1000,1000,100]),ap[:,:,None]],-1);assert z.shape==(25,10,8)and np.isfinite(z).all()
B=np.random.default_rng(42).multinomial(25,[1/25]*25,size=10000)/25
stat=lambda x:np.round(np.vstack([x.mean(0),np.quantile(B@x,[.025,.975],0)]).T,6).tolist()
report={n:stat(z[:,i])for i,n in enumerate(names)}
for a,b in ((1,3),(4,5),(2,1),(2,0),(3,0),(7,3),(6,3),(1,8),(2,9)):report[names[a]+'-'+names[b]]=stat(z[:,a]-z[:,b])
report['gates']=[all(v[j]>0 if j==1 else v[j]<0 for v in report[k][:2]) if k!='Psham' else report[k][0][1]>0 and report[k][1][1]>50 for k,j in [('Psham',1),('FP-B10',2),('VP-VQ',2),('Psham-FP',1)]]
print(report['gates']);(r/'decision.json').write_bytes((json.dumps(report,indent=2)+'\n').encode())
raw,h=read(r/'random_control.json');assert h==ver['actual'];u=np.array(raw)
np.testing.assert_allclose(u[:,0],np.array(M)[:,:,:2]);np.testing.assert_allclose(u[:,1],np.array(M)[:,:,5:7])
q=np.array(read(r/'heldout.json'));assert q.shape==(25,10,9);np.testing.assert_allclose(q[:,:,0]/4950,np.array(M)[:,:,1],atol=.0001)
assert sha(r/'heldout.json')=='6ee200869aa9ac0aafd824c8edf27c018f94cf2c5a6751e7b5e5232568d23027'
assert sha(r/'random_control.json')=='6c246a2cd2dc402e6d9a47bdaf6fc23c28d19b57d8eef05159a80e843a8ef774'
def ratio(n,d):return np.round([n.sum()/d.sum(),*np.quantile((B@n)/(B@d),[.025,.975])],7).tolist()
extra={}
for j,n in enumerate(names):
 a,b,c,d,e,f,g,k,l=q[:,j].T
 extra[n]=dict(random=stat(u[:,2,j]*[1000,100]),conflict=ratio(c,a),same=ratio(d,c),stable=ratio(e,c),explained=ratio(f-g,f),count=[int(x.sum())for x in (a,b,c,d)])
print(extra['Psham']);(r/'interaction.json').write_bytes((json.dumps(extra,indent=2)+'\n').encode())
