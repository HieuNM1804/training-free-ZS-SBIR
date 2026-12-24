from fetch import D,rd,sha
import numpy as np,json,csv
files=[];old=D.parent/'P109'
for i in range(2):
 m=rd(D/f'done{i}.json');f=D/f'obs{i}.npz';assert sha(f.read_bytes())==m['sha'] and m['n']==7090-i and m['err']<1.e-6
 files.append(dict(np.load(f,allow_pickle=False)))
a,b=files;g=a['g'];n=len(g);assert n==17100 and np.array_equal(g,b['g']);cnt=a['counts']+b['counts'];assert cnt.sum()==14179
L,W=[(a[k]+b[k])/cnt[None,:,None] for k in ['L','W']];H=np.empty_like(W);names=m['modes'];assert len(names)==16
for k in range(25):H[:,:,g==k]=W[:,:,g==k].mean(2,keepdims=True)
assert not L[:,g,np.arange(n)].any() and not W[:,g,np.arange(n)].any()
A=100*(1-L.sum(2)@cnt/cnt.sum());prior=list(csv.DictReader((old/'metrics.csv').open()));assert names==[l['mode'] for l in prior]
np.testing.assert_allclose(A,[float(l['mAP']) for l in prior],atol=1.e-5,rtol=0)
S=np.vstack([np.ones(25),1-np.eye(25),np.random.default_rng(42).multinomial(25,[1/25]*25,10000)])
T=(S[:,:,None]*S[:,None,:]*(1-np.eye(25))).reshape(len(S),-1);T/=T.sum(1,keepdims=True)
def ci(t):return dict(mean=t[0],ci=np.percentile(t[26:],[2.5,97.5]).tolist(),loo=[t[1:26].min(),t[1:26].max()])
res={};fmt=lambda t:np.round([t['mean'],*t['ci']],4).tolist()
for k in ['scaled','absolute']:
 x=L/L.sum(2,keepdims=True) if k=='scaled' else L;y=(W-H)/W.sum(2,keepdims=True) if k=='scaled' else W-H
 U={m:T@(x[i]@y[i].T).ravel()*(n if k=='scaled' else 100) for i,m in enumerate(names)}
 z=res[k]={j:ci(t) for j,t in U.items()};a=U['CLIP']-U['AR']

 for d in ['CLIP-AR','AR-FP','XN-BN','XF-BF','NP-Qfix','NP-Pfix','NP-FP','BN-NP','BF-FP','FN-XN','FF-XF','AR-FN','FAR-FF','AR-FAR','HN-XN','HF-XF','CLIP-PRE']:
  u,v=d.split('-');z[d]=ci(U[u]-U[v])
  if d in ['AR-FP','XN-BN','XF-BF']:z['self_vs_'+d]=ci(a-U[u]+U[v])
 z['pass']=all(z[j]['ci'][0]>0 for j in ['CLIP-AR','self_vs_AR-FP','self_vs_XN-BN','self_vs_XF-BF'])
 print(k,z['pass'],[(j,fmt(z[j])) for j in ['CLIP','FP','CLIP-AR','AR-FP','self_vs_AR-FP','XN-BN','XF-BF','NP-Qfix','NP-Pfix','NP-FP']])
for i in [0,1]:
 with np.load(D.parent/'P121'/f'obs{i}.npz') as ref:
  for j in ['L','W']:np.testing.assert_array_equal(ref[j][:2],files[i][j][:2])
for j in ['CLIP','FP']:
 np.testing.assert_allclose(res['scaled'][j]['mean'],rd(D.parent/'P121/scale_posthoc.json')[j]['norm']['mean'],atol=1.e-9)
print('16 controls + CLIP/FP exact on W and L')
file=D/'decision.json';buf=json.dumps(res,indent=2,allow_nan=False).encode()
if file.exists():assert file.read_bytes()==buf
else:file.write_bytes(buf)
