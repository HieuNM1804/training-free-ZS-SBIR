import csv,numpy as np
rows=[['word','top1_before','top1_after','n','delta_ap','contribution_pp']]
for k,name,w,c in [(0,'harp',2,3),(1,'dolphin',7,5),(1,'skyscraper',5,6)]:
 z=np.load(f'p807{k}.npz');sel=z['y']==z['classes'].tolist().index(name);a=z['ap'][sel].astype(float)*100;d=a[:,c]-a[:,0];b=z['top'][sel,0]==z['words'][w];t=z['top'][sel,c]==z['words'][w];s=0
 for i in (False,True):
  for j in (False,True):
   x=(b==i)&(t==j)
   if not x.any():continue
   q=d[x].sum()/len(d);s+=q;rows.append([name,i,j,x.sum(),d[x].mean(),q]);print(name,i,j,x.sum(),round(d[x].mean(),4),round(q,4))
 assert abs(s-d.mean())<1e-8
with open('bytop.csv','w',newline='')as f:csv.writer(f).writerows(rows)
