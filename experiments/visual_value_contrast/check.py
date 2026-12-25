from pathlib import Path
import json,hashlib,numpy as np
r=Path('ket-qua/anh-anh/P151');rows=[];qs=[];y=[];hashes=[]
for p in sorted((r/'segments').glob('*/*.json')):
 u=p.with_suffix('.npz');m=json.loads(p.read_bytes());assert hashlib.sha256(u.read_bytes()).hexdigest()==m['sha'];hashes.append(m['sha'])
 modes=['B10','C001','C010','C011','C100','C101','C110','A11'];idx=[m['modes'].index(k)for k in modes]
 with np.load(u)as z:
  y.extend(z['class_ids']);qs.extend(z['sketches']);h=z['path_data']
  rows.append(np.stack([z['ap_all'],z['ap1001_end'],h[:,7,:,2],h[:,1,:,1],h[:,1,:,0],z['hits200']/100,h[:,5,:,0],h[:,7,:,5]],2)[:,idx])
assert len(set(qs))==len(qs)==14179 and len(hashes)==142
x=np.concatenate(rows);d=x[:,1::2]-x[:,::2];assert (d[:,:,4]==0).all()
B=np.random.default_rng(42).multinomial(25,[1/25]*25,size=10000)
def ci(x,den):
 a=np.bincount(y,weights=x);b=np.bincount(y,weights=den);assert (b>0).all()
 return [float(100*a.sum()/b.sum()),*(100*np.quantile((B@a)/(B@b),[.025,.975])).tolist(),int((a<0).sum())]
q={}
for k,j in dict(ap=0,tail=1,source=2,outside=3,hits=5,margin=6,other=7).items():
 q[k]=[ci(d[:,i,j],x[:,0,4] if j==3 else np.ones(len(qs))) for i in range(4)]
 print(k,np.round(q[k],4))
checks={k:bool(max(u[2]for u in q[k])<0)for k in q}
o=dict(values=q,checks=checks,passed=all(checks[k] for k in ('ap','outside','hits')),sha=hashlib.sha256(''.join(hashes).encode()).hexdigest())
(r.parent/'P156/decision.json').write_bytes((json.dumps(o,indent=2)+'\n').encode())
# Post hoc. Net error relative to the same CLIP ordering is additive across edges.
changes=[];direct=[];sizes=[]
for p in sorted((r/'segments').glob('*/*.json')):
 m=json.loads(p.read_bytes());ij=m['pairs'].index([13,11]);assert m['pairs'][:21]==[[i,0] for i in range(1,22)]
 with np.load(p.with_suffix('.npz'))as f:
  K=f['pair_changes'].astype(np.int64);changes.append(K[:,np.array(idx)-1,:2]);direct.append(K[:,ij]);sizes.append(f['joint'].sum((1,2,3)))
K=np.concatenate(changes);T=np.concatenate(direct);size=np.concatenate(sizes);change=K[:,1::2]-K[:,::2];net=change[:,:,1]-change[:,:,0]
np.testing.assert_array_equal(net[:,0],T[:,1]-T[:,0]);np.testing.assert_array_equal(T[:,4]-T[:,5],np.rint(d[:,0,5]*100).astype(int))
b=dict(fields=m['pair_fields'],direct=T.sum(0).tolist(),net=net.sum(0).tolist(),fix_vs_orig=change[:,:,0].sum(0).tolist(),break_vs_orig=change[:,:,1].sum(0).tolist(),rate=[ci(net[:,j]/size,np.ones(len(qs)))for j in range(4)])
print(b);(r.parent/'P156'/'interaction.json').write_bytes((json.dumps(b,indent=2)+'\n').encode())
# Selection sensitivity: restore E before drawing conclusions about repair rates.
S=[]
for f in sorted((r/'segments').glob('*/*.npz')):
 with np.load(f)as z:
  h=z['path_data'];S.append(h[:,0:2,idx,:3]);np.testing.assert_allclose(h[:,:3,:,1].sum(1),h[:,6,:,0],atol=1e-9)
S=np.concatenate(S);weight=S[:,:2,0,0].sum(1);base=S[:,0,0,0];delta=S[:,:,1::2,1]-S[:,:,::2,1]
checks={k:[ci(v[:,i],weight)for i in range(4)]for k,v in [('E',delta[:,0]),('outside',delta[:,1]),('all',delta.sum(1))]}
b['weighted_all_strict']=checks;b['E_share']=ci(base,weight);print('same denominator',np.round([checks[k] for k in checks],4))
# E is defined on the complete B10 and A11 endpoints, not on C110.
np.testing.assert_allclose(S[:,0,7,1]-S[:,0,0,1],-base,atol=1e-10)
np.testing.assert_allclose(delta.sum(1),S[:, :,1::2,1].sum(1)-S[:, :,::2,1].sum(1),atol=1e-10)
(r.parent/'P156'/'interaction.json').write_bytes((json.dumps(b,indent=2)+'\n').encode())
