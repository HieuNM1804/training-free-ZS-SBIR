from pull import *
from report import Bootstrap
fs=[p for p in sorted((D/'segments').rglob('*.npz')) if int(p.stem)<=7000];assert len(fs)==140
m=read(fs[0].with_suffix('.json'));V=[];Y=[];S=[];lat=[];A=[];Q=[]
for p in fs:
 assert sha(p.read_bytes())==read(p.with_suffix('.json'))['sha']
 with np.load(p) as z:
  V.append(np.stack([z[f].astype(float) for f in m['fields'][-4:]],-1));Y.extend(z['class_ids']);S.append(z['path_data'][:,-1]);lat.extend(z['latency_s']);A.append(z['ap_all'].astype(float));Q.append(z['pair_changes'][:,m['pairs'].index([6,1])])
v,s,a,q=map(np.concatenate,(V,S,A,Q));np.testing.assert_allclose(v.sum(-1),a,atol=1e-6);bs=Bootstrap(np.array(Y));ci=lambda x:bs.ci(bs.total(x));out={};
for j in [1,4]:
 L=v[:,6]-v[:,j];out[m['modes'][j]]=dict(clip_bands=[ci(100*b) for b in L.T],auc_delta=ci(100*(s[:,6,2]-s[:,j,2])),nonsource_delta=ci(100*(s[:,6,5]-s[:,j,5])),gt=ci(100*(a[:,6]-a[:,j])))
u=q[:,0]-q[:,1];w=q[:,2]-q[:,3];t=q[:,6]-q[:,7];d=a[:,6]-a[:,1];out.update(by_fp_ranks=[dict(total=x.sum(),avg=ci(x)) for x in (u-w,w-t,t)],n_up=int((d>0).sum()),n_pair_up_AP_down=int(((u>0)&(d<0)).sum()),n_pair_up=int((u>0).sum()),latency_median_ms=1000*np.median(lat),ledger_max=float(abs(v.sum(-1)-a).max()))
print(out);(D/'partial_bands.json').write_text(json.dumps(out,default=lambda x:x.tolist(),indent=2))
