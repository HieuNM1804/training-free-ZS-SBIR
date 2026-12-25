from pathlib import Path
import numpy as np,json,hashlib
r=Path('ket-qua/anh-anh/P175');rd=lambda f:json.loads(f.read_bytes());sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
f=r/'agg.npz';s=rd(r/'source.json');lock=rd(r/'lock.json');assert [f.stat().st_size,sha(f)]==s['receipt'] and sha(Path(__file__).with_name('audit.py'))==s['audit']==lock['audit']
assert lock['plan']==sha(r/'plan.md') and lock['input']==rd(r/'validation.json')['bundle']
z=np.load(f);a=z['data'];e=z['e'];assert a.shape==(25,3,2,4) and np.isfinite(a).all() and sum(z['n'])==14179
np.testing.assert_allclose(e[:,:,:3].sum(2),e[:,:,3],atol=1e-7)
B=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,[1/25]*25,10000)])
def st(x):return np.round([x[0],*np.quantile(x[1:],[.025,.975])],7).tolist()
n,m,d,mag=(B@a.reshape(25,-1)).reshape(-1,3,2,4).transpose(3,0,1,2);assert n.min()>0
M=100*(m/n).mean(2);D=100*(d/n).mean(2);v=(B@e.reshape(25,-1)/(B@z['n'])[:,None]).reshape(-1,3,6)
p=rd(r/'paired.json');ans={}
for i,k in enumerate(('Qfix','Pfix','FP')):
 ans[k]={l:st(v[:,i,j]) for j,l in enumerate(('direct','between','within','dD','dM','dS'))}
 ans[k].update(M=st(M[:,i]),D=st(D[:,i]),gain=st(D[:,i]-M[:,i]))
ans['Sdiff']=st((v[:,1,1:3]-v[:,0,1:3]).sum(-1));ans['withinDiff']=st(v[:,1,2]-v[:,1,1]);ans['passed']=[p[x]['ap']['ci95'][0]>0 for x in ('Qdir-Qscale','Pdir-Pscale')]+[ans[k][1]>0 for k in ('Sdiff','withinDiff')]+[all(ans[k]['D'][1]>60 for k in ('Qfix','Pfix'))];print(ans);(r/'decision.json').write_bytes((json.dumps(ans,indent=2)+'\n').encode())
