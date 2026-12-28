from pathlib import Path
import numpy as np, csv
from audit import *
rows=[['split','factor','n','mean','positive','negative','remove_best3','best3_gain','best3_classes','bottom3_classes','bottom3_gain','excl_overlap']]
for k in range(2):
 p=A/'med249a'/str(k)
 if not (p/'done.json').exists():continue
 m,y,x=read(p);z=x[:,:,0];names=np.array(m['names']);s=np.isin(names[y],list(set(json.loads((A.parent/'P241/pair241a'/str(1-k)/'done.json').read_text())['names'])))
 for role,d in [('DD',z[:,4]-z[:,1]),('interaction',z[:,4]+z[:,1]-z[:,5]-z[:,6]),('mediation',z[:,2]-z[:,1])]:
  gains=np.bincount(y,d)/len(y);order=gains.argsort();a=order[-3:];b=order[:3];r=[k+1,role,len(y),d.mean(),sum(gains>0),sum(gains<0),d[~np.isin(y,a)].mean(),gains[a].sum(),'+'.join(names[a]),'+'.join(names[b]),gains[b].sum(),d[~s].mean()];print(*r);rows.append(r)
table(A/'stability.csv',rows)
