from pathlib import Path
import csv,json,numpy as np,hashlib,itertools
D=Path('../P376');manifest=json.loads((D/'manifest.json').read_text())['sha256'];a=json.load(open('counts779.json'));N=a['n'];rows=[['condition','measure','n','mean','lo','hi']]
def expected(n,r,k):
 l=n-k;h=np.arange(1,l+1,dtype=float);return np.mean((1+(h-1)*(r-1)/(l-1))/(h+k))
for j in [0,2]:
 for r in (1,2,4):
  v=np.mean([np.mean(np.arange(1,r+1)/np.array(c))for c in itertools.combinations(range(j+1,9),r)]);assert abs(v-expected(8,r,j))<1e-12
for k in (0,1):
 path=D/f'{k}.npz';assert manifest[path.name]==hashlib.sha256(path.read_bytes()).hexdigest();z=np.load(path);v=z['scores'].astype(float)*100;y=z['y'];p=v[:,k];n=len(y);base=p[:,2];print(k+1,n,base.mean());assert n in [14179,12694]
 def add(label,name,x,mask=np.ones(n,dtype=bool)):
  u=y[mask];g=np.bincount(u,weights=x[mask]);num=np.bincount(u);idx=np.random.default_rng(42).integers(len(num),size=(10000,len(num)));den=num[idx].sum(1);val=g[idx].sum(1);b=val[den>0]/den[den>0];r=[label,name,int(sum(mask)),x[mask].mean(),*np.percentile(b,[2.5,97.5])];rows.append(r);print(label,name,r[2],np.round(r[3:],4))
 add(k+1,'best4',p.max(1));add(k+1,'gain4',p.max(1)-base)
 if not k:continue
 assert str(z['psha'])==a['psha'];m=base==0;assert m.sum()==671 and np.array_equal(m,v[:,2,2]==0)
 E=np.array([expected(N,r,200)*100 for r in a['counts']])[y];h=v[:,0,2];print('medians',np.median(h[m]),np.median(E[m]))
 ranks=z['ranks'][:,2];ok=ranks>0
 print('coverage',int((m&ok).sum()),int(m.sum()),'above',int((m&(h>E)).sum()))
 add('floor','APall',h,m);add('floor','permute_tail',E,m);add('floor','APall_above_null',100.*(h>E),m);add('floor','diff_vs_null',h-E,m);add('floor','top32_covered',100.*(ranks<=32),m&ok)
 for i,method in enumerate(['DD','native','P376','fixed50']):
  add('floor',method+'_hit200',100.*(p[:,i]>0),m);add('floor',method+'_AP200',p[:,i],m);add('floor',method+'_APall',v[:,0,i],m)
 add('floor','best4_at_200',p.max(1),m);add('floor','best4_hit',100.*(p.max(1)>0),m);add('overall','best4_floor_only',np.where(m,p.max(1),base))
with open('results779.csv','w',newline='')as f:csv.writer(f).writerows(rows)
