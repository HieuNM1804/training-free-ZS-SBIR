"""Reproduce the paired query plots using the two frozen P1060 B/32 archives."""
from pathlib import Path
import csv,hashlib,io,json,zipfile
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
D=Path(__file__).resolve().parent
checks=list(csv.DictReader((D.parent/'checks.csv').open()))
steps=['CLIP','AR','NP','FP']; rows=[]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'axes.edgecolor':'#718096','axes.linewidth':.7,'text.color':'#152e44','xtick.color':'#476070','ytick.color':'#476070'})
fig,axs=plt.subplots(2,3,figsize=(12.6,9.6))
fig.subplots_adjust(left=.098,right=.893,bottom=.104,top=.842,hspace=.42,wspace=.29)
fig.text(.105,.954,'Which sketches benefit at each step?',fontsize=20,weight='bold')
fig.text(.105,.913,'OpenAI CLIP ViT-B/32    /    Each bin counts sketches. Above the diagonal, the new step improves AP.',fontsize=11)
for j,h in enumerate(['1   Exclude the CLS key','2   Read the patch message','3   Fix the query per head']):
 axs[0,j].set_title(h,fontsize=11.4,weight='bold',pad=27)
for r,(i,n,k) in enumerate([(1,14179,0),(2,12694,2)]):
 f=D.parent/f'tu1060a-b32-{i}.zip';sha=hashlib.sha256(f.read_bytes()).hexdigest()
 assert sha==next(x['sha'] for x in checks if x['backbone']=='b32' and x['split']==str(i))
 with zipfile.ZipFile(f) as z:
  a=np.load(io.BytesIO(z.read(f'split{i}/{n}.npz')),allow_pickle=False)
  assert np.array_equal(a['index'],np.arange(n))
  val={m:t[:,k].astype(float)*100 for m,t in zip(a['modes'],a['metrics'].transpose(1,0,2))}
  y=a['label']; label='AP (all)' if i==1 else 'AP@200'
  assert np.isfinite(np.stack(list(val.values()))).all()
 for j,(p,q) in enumerate([*zip(steps,steps[1:]),('CLIP','FP'),('AR','FAR'),('FAR','FP')]):
  x,t=val[p],val[q]; d=t-x; up,eq,down=[int(w.sum()) for w in [d>0,d==0,d<0]]
  rows.append([i,label,p,q,n,up,eq,down,d.mean(),int((np.bincount(y,weights=d)>0).sum()),len(set(y))]);assert up+eq+down==n
  if j>2:continue
  ax=axs[r,j]
  cnt,_,_,mesh=ax.hist2d(x,t,bins=50,range=[[0,100],[0,100]],norm=LogNorm(1,1000),cmap='viridis',cmin=1)
  assert np.nansum(cnt)==n
  ax.plot([0,100],[0,100],lw=1.25,ls=(0,(4,3)),c='#d9532f')
  ax.set(xlim=(0,100),ylim=(0,100),xticks=range(0,101,25),yticks=range(0,101,25),aspect='equal',xlabel=p+'   /   '+label,ylabel=q+'   /   '+label)
  ax.tick_params(labelsize=8.3,length=3)
  ax.text(.5,1.032,f'Improved {100*up/n:.1f}%    Tied {100*eq/n:.1f}%    Lower {100*down/n:.1f}%',ha='center',transform=ax.transAxes,fontsize=8.1)
  if j==0:fig.text(.028,[.69,.25][r],f'Ext-{i}     /     {n:,} sketches',rotation=90,va='center',ha='center',weight='bold',fontsize=11)
 all3=np.all(np.diff(np.stack([val[t] for t in steps]),axis=0)>0,axis=0)
 print(i,'all 3 improve',int(all3.sum()),len(y),all3.mean(),rows[-6:])
bar=fig.colorbar(mesh,cax=fig.add_axes([.913,.26,.012,.45]),ticks=[1,10,100,1000],extend='max')
bar.ax.set_yticklabels(['1','10','100','1,000']);bar.set_label('Sketches per bin',fontsize=10)
fig.text(.105,.022,'Each bin spans 2 AP points on each axis. Percentages use the unrounded paired scores. No gallery adaptation.',color='#476070',fontsize=9.3)
for ext in ['pdf','png']:fig.savefig(D/('paired-ap.'+ext),dpi=165,facecolor='white')
with (D/'paired-ap.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow('split metric before after total improved tied lower mean_delta classes_improved classes'.split());w.writerows(rows)
