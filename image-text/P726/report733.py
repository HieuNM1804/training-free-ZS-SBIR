from audit import *
rows=[['split','subset','method','n','base','ap','diff','lo','hi','wins','nc','rescued50','gain_oracle','lost']];C=[]
for k in range(2):
 z=np.load(f'p733{k}.npz');o=np.load(f'../P376/{k}.npz');ids=np.r_[z['idx'],z['extra']];y=z['y'];v=z['scores'][:,0].astype(float)*100;p=o['scores'][ids,k].astype(float)*100;m=json.loads(Path(f'../P376/encoded{k}.json').read_text());check=json.loads(Path('../P376/manifest.json').read_text())['sha256'];assert check[f'{k}.npz']==sha(Path(f'../P376/{k}.npz'));assert len(set(ids))==len(ids) and np.array_equal(y,o['y'][ids]) and all(z[x]==o[x] for x in ('gallery','psha')) and all(z[x]==m[x]for x in ('qsha','model'))
 e=abs(v[:,[0,1,7]]-p[:,[0,2,1]]);assert e.mean()<.002 and z['checks'].max()<.00005;C.append([k+1,e.mean(),e.max(),z['checks'].max()]);vis=v[:,2:7].max(1);bad=p.max(1)<50;pilot=np.arange(len(y))<len(z['idx']);print('replay',C[-1]);
 for g,M in [('all',y>=0),('shared',bad),('shared_pilot',bad&pilot),('shared_repeat',bad&~pilot),('other',~bad)]:
  for key,t in [*zip(z['names'],v.T),('oracle_visual',vis)]:
   d=t-v[:,1];r=[k+1,g,key,M.sum(),v[M,1].mean(),t[M].mean(),*ci(d[M],y[M])[:5],((t>=50)&M).sum(),(np.maximum(d,0)*M).mean(),(np.minimum(d,0)*M).mean()];rows.append(r)
   if key in ('direct49','message','oracle_visual'):print(*r[:3],np.round(r[3:],3))
table(A/'direct733.csv',rows);table(A/'verify733.csv',[['split','mean','max','metric'],*C])
