from pathlib import Path
import sys, csv, numpy as np,json
r=Path('ket-qua/anh-anh');sys.path.insert(0,str(r/'P279'));from audit import read,ci,table
rows=[['split','subset','scope','n','mean_ap','positive_at_32','negative_at_32','positive_at_256','negative_at_256','margin32','margin256','top32_ceiling','tail_only_rate']]
for k in [0,1]:
 p=r/f'P279/support279a/{k}'
 if not(p/'checksums.json').exists():continue
 m,y,x=read(p);v=np.concatenate([np.load(p/f)['depth']for f,h in json.loads((p/'checksums.json').read_text())]);a=x[:,5:,0];q=np.arange(len(y));w=a.argmax(1);base=x[:,1,0];recovery=a.max(1)>base+20
 for role,g in [('all',y>=0),('recoverable',recovery),('hard',base<20)]:
  for kind,z in [('first',q*0),('best',w)]:
   s,t=v[q,0,z],v[q,1,z];limit=np.where(v[:,0,:,1]>=.5,a,0).max(1);row=[k+1,role,kind,g.sum(),a[q,z][g].mean(),s[g,1].mean(),t[g,1].mean(),s[g,2].mean(),t[g,2].mean(),(s-t)[g,1].mean(),(s-t)[g,2].mean(),np.maximum(limit,base)[g].mean(),(s[g,2]<.05).mean()];rows.append(row);print(*row[:4],np.round(row[4:],3))
if len(rows)>1:table(r/'P279/depth_ceiling.csv',rows)
