from send import R,run
import csv,json
ref=list(csv.DictReader((R/'profile_about.csv').open()))
code='''from pathlib import Path
import numpy as np, json, hashlib
items=[]
for row in refs:
 j=row['split'];p=Path('/content/fp80_b32/patchstudy')/f'profile49_{j}.npz';assert hashlib.sha256(p.read_bytes()).hexdigest()==row['sha256']
 z=np.load(p,allow_pickle=False);a=z['ap'].astype(float);fp=a[:,0];v=a[:,1:];n=len(a);assert v.shape==(int(row['N']),49) and np.isfinite(a).all()
 s=-np.sort(-v,axis=1);best=s[:,0];second=s[:,1];assert np.array_equal(second,np.partition(v,47,axis=1)[:,47]);assert abs(best.mean()-float(row['best_patch']))<1e-6
 ties=best==second;assert ties.sum()==int(row['ties']);diff=np.where(v<best[:,None],v,-np.inf).max(1);ok=np.isfinite(diff)
 idx=(-z['x'][:,0]).argsort(axis=1,kind='stable');att2=v[np.arange(n),idx[:,1]];hard=(~ties)&(best-fp>=10)
 for key,q in [('FP',fp),('best',best),('second',second),('second_distinct',diff),('FP_or_second',np.maximum(fp,second)),('attention_second',att2),('third',s[:,2]),('fourth',s[:,3]),('fifth',s[:,4]),('uniform_top2',s[:,:2].mean(1))]:
  use=np.isfinite(q);delta=q[use]-fp[use];items.append([j,key,int(use.sum()),q[use].mean(),delta.mean(),int(ties.sum()),int((delta>0).sum()),int(hard.sum()),q[hard].mean()])
print('PATCH_TABLE',json.dumps(items))'''
resp=run('refs='+repr(ref)+'\n'+code,'Second patch over all queries');assert 'PATCH_TABLE' in resp,resp[-240:];rows=json.loads(resp.split('PATCH_TABLE')[-1]);assert len(rows)==20
with (R/'patch_second.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow('split method n mAP delta_FP tied_first beats_FP gain10_unique_n gain10_unique_mAP'.split());w.writerows(rows)
for row in rows:print(*row)
