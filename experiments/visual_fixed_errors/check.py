from fetch import *
import numpy as np
assert rd(D/'pair_lock.json')['code']==sha((S/'compare.py').read_text().encode())
def stack(a,k):
 paths=[D/f'{a}{i}.npz' for i in range(2)]
 for i,p in enumerate(paths):assert sha(p.read_bytes())==rd(D/f"{'done' if a=='obs' else a}{i}.json")['sha']
 return np.concatenate([np.load(p)[k] for p in paths])
h=stack('obs','hist');rows,cnt,links=[stack('pair',k) for k in ['rows','counts','links']];y=h[:,0].astype(int);src=h[:,1].astype(int);sel=links[:,1]!=links[:,0];n=len(h)
assert n==14179 and sel.sum()==14178 and np.array_equal(links[:,0],np.arange(n)) and (y[links]==y[:,None]).all()
assert (src[links[:,1]]==src).all() and (src[links[:,2]]!=src).all()
np.testing.assert_array_equal(cnt[:,0].sum(0),[2118665210,971904445]);np.testing.assert_array_equal(h[:,13:15].sum(0),[246667,190928]);np.testing.assert_allclose(h[:,2:7].mean(0)*100,[30.160710,69.158985,63.73882,66.87006,66.661],atol=.0006)
for i in range(2):
 a=np.load(D.parent/f'P126/obs{i}.npz')['hist'];b=np.load(D/f'obs{i}.npz')['hist'];np.testing.assert_allclose(a[:,:5],b[:,[0,1,2,4,5]],atol=1e-12,rtol=0)
loss=1-h[:,2,None,None];fix,harm,bad,tf,th=np.moveaxis(rows,-1,0);good=loss-fix-harm-bad
assert good.min()>-1e-10 and (tf<=fix+1e-12).all() and (th<=harm+1e-12).all()
B=np.random.default_rng(42).multinomial(25,[.04]*25,10000)
def agg(x):return np.array([x[(y==i)&sel].mean(0) for i in range(25)])*100
def ci(v):
 u=B@v/25;return [v.mean(),*np.percentile(u,[2.5,97.5]),int((v>0).sum())]
res={}; by={}
for k,name in enumerate(['Qfix','Pfix','FP']):
 result={};v=agg(fix[:,:,k]-harm[:,:,k]);u=agg(fix[:,:,k]-harm[:,:,k]-tf[:,:,k]+th[:,:,k]);
 for label,x in [('self',v[:,0]),('peer',v[:,1]),('different',v[:,2]),('test',v[:,2]-.5*v[:,1]),('same_diff',v[:,1]-v[:,2]),('self_peer',v[:,0]-v[:,1]),('selfstrict',u[:,0]),('peerstrict',u[:,1]),('diffstrict',u[:,2])]:result[label]=ci(x)
 for label,x in [('fix',fix),('harm',harm),('bad',bad),('both_correct',good),('tie_fix',tf),('tie_harm',th)]:result[label]=[ci(z) for z in agg(x[:,:,k]).T]
 by[name]=v.tolist();res[name]=result;print(name,[(l,np.round(result[l][:3],4).tolist()) for l in ['self','peer','different','test','same_diff','self_peer']]);print('strict',np.max(abs(v-u)), 'counts',cnt[:,k,:].sum(0))
res['pass']=all(res['Qfix'][z][1]>0 for z in ('self','peer','test'));res['byclass']=by;res['full']=dict(map=h[:,2:7].mean(0).tolist(),changes=h[:,7:].sum(0).reshape(5,2).tolist(),counts=cnt.sum(0).tolist())
print('pass',res['pass'],res['full']);f=D/'decision.json';b=json.dumps(res,indent=1).encode();assert not f.exists() or f.read_bytes()==b;f.write_bytes(b)
