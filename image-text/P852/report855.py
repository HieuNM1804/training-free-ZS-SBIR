import numpy as np,csv,json
from pathlib import Path
exec(Path('report.py').read_text().split('for k in range(2):')[0]);out=[['split','word','phrase','side','top','prob','n','effect','low','high','loss_share','gross_gain','gross_loss']]
for k in (0,1):
 d=np.load(f'p853{k}.npz');a=d['ap'].astype(float)*100;t=d['top'];p=d['prob'];y=d['y'];c=d['classes'].tolist()
 for j,name in enumerate(json.loads(Path('words.json').read_text())):
  if name not in c:continue
  for r,col in enumerate(['type','type_part','repeat','repeat_part']):
   z=1+8*j+r;delta=a[:,z]-a[:,0];same=t[:,0]==t[:,z];change=p[:,z,j]-p[:,0,j]
   for side,m in [('other',y!=c.index(name)),('own',y==c.index(name))]:
    grp=y if side=='other' else d['grp'];loss=np.maximum(-delta,0);total=loss[m].sum();check=[]
    for label,mask in [('all',m),('same',m&same),('changed',m&~same)]:
     for prob,sel in [('all',mask),('up',mask&(change>0)),('down',mask&(change<0)),('equal',mask&(change==0))]:
      g=np.where(sel,delta,0);s=loss[sel].sum();row=[k+1,name,col,side,label,prob,int(sel.sum()),*ci(g[m],grp[m]),100*s/total if total else 0,np.maximum(g,0).sum(),s];out.append(row)
      if prob=='all':
       check.append(row[7]);
       if col==('type_part' if name=='parrot' else 'repeat_part'):print(name,side,label,np.round(row[6:11],4))
    assert abs(check[0]-sum(check[1:]))<1e-8
with open('spill855.csv','w',newline='') as f:csv.writer(f).writerows(out)
