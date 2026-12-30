import numpy as np,hashlib,csv
from pathlib import Path
sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
rows=[];cs=[]
for k,C in enumerate((25,21)):
 a=np.load(f'p1032{k}.npz');b=np.load(f'p1034{k}.npz');c=np.load(f'p1035{k}.npz');assert sha('p1035.py')==str(c['code']) and sha(f'p1034{k}.npz')==str(c['ref'])
 y=a['y'];v=c['out'];N=len(y);print(k+1,N,c['err'].max());assert abs(v[:,4:8].sum(1)-b['ap'][:,0]+a['ap'][:,0]).max()<1e-5
 h,l,s,t,d,e,f,g,up,dn,a2,b2=v.T;w=b['rows'][:,4];I=np.random.default_rng(42).integers(C,size=(10000,C));Z=np.bincount(y)[I].sum(1)
 for tag,val in [('j1',d),('j2_10',e),('j11+',f),('support',g),('dAP',v[:,4:8].sum(1)),('pair_fix',(s==0)&(w>0)),('pair_harm',(s==1)&(w<0)),('top1_fix',t>s),('top1_harm',t<s),('top1_net',t-s),('AP200_P376',a2),('AP200_cov',b2),('entry_n',up),('exit_n',dn),('win',v[:,4:8].sum(1)>1e-6),('loss',v[:,4:8].sum(1)<-1e-6)]:
  z=val*(1 if tag.endswith('_n') else 100);r=np.bincount(y,z);lo,hi=np.percentile(r[I].sum(1)/Z,[2.5,97.5]);print(tag,*np.round([z.mean(),lo,hi,val.sum()],4));rows.append([k+1,tag,z.mean(),lo,hi,val.sum()]);cs.extend([[k+1,i,tag,j]for i,j in enumerate(r/np.bincount(y))])
for f,head,data in [('effects1035','split measure mean lo hi raw_sum',rows),('classes','split label measure mean',cs)]:
 with open(f+'.csv','w',newline='')as o:
  w=csv.writer(o);w.writerow(head.split());w.writerows(data)
