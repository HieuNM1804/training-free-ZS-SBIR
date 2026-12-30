"""Ext-1 only. V067 stores signs for 16 fixed non-source triplets per sketch."""
from pathlib import Path as P
import numpy as np, hashlib, zipfile, io, csv, sys
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
D=P(__file__).resolve().parent
with zipfile.ZipFile(D.parent/'tu1060a-b32-1.zip') as z:
 a=dict(np.load(io.BytesIO(z.read('split1/14179.npz'))))
M={m:t.astype(float)*100 for m,t in zip(a['modes'],a['metrics'][:,:,0].T)}
f=D/'flips.csv'
if len(sys.argv)>1:
 src=P(sys.argv[1]);assert hashlib.sha256(src.read_bytes()).hexdigest()=='baa062dfcbc7ecdff585b99b7d8bffc1218011adda8ee2d5291a40d92fb0d053'
 z=np.load(src);m=list(z['modes']);edges=z['modes'][z['edges']].tolist()
 for k in ['index','label']:np.testing.assert_array_equal(z[k],a[k])
 for k in M:np.testing.assert_array_equal(z['metrics'][:,m.index(k),0].astype(float)*100,M[k])
 with f.open('w',newline='') as h:
  w=csv.writer(h);w.writerow('before after fixed broken unchanged'.split())
  for x,y in [('CLIP','AR'),('AR','NP'),('NP','FP')]:
   C=z['changes'][:,edges.index([y,x])].sum(0).reshape(3,3);assert C.sum()==16*14179 and C[1].sum()+C[:,1].sum()==0
   w.writerow([x,y,C[2,0],C[0,2],C[0,0]+C[2,2]])
rows=list(csv.DictReader(f.open()));print(rows)
fig,(ax,b)=plt.subplots(1,2,figsize=(11.8,4.6),gridspec_kw={'width_ratios':[1.2,1]})
fig.subplots_adjust(left=.094,right=.964,top=.76,bottom=.23,wspace=.32)
fig.text(.035,.90,'How does the last CLIP block change rankings?',fontsize=17,weight='bold',color='#16344a')
fig.text(.035,.84,'ViT-B/32     /     Sketchy Ext-1     /     14,179 sketches     /     17,100 gallery photos',color='#43566d')
for axis in (ax,b):
 axis.spines[['top','right','left']].set_visible(False);axis.grid(axis='y',alpha=.18);axis.set_axisbelow(True);axis.tick_params(length=0,pad=7)
navy='#15374B';good='#00816e';bad='#cc5340'
x=np.arange(3)
for off,key,color,lab in [(-.18,'fixed',good,'Wrong to right'),(.18,'broken',bad,'Right to wrong')]:
 vals=[int(r[key]) for r in rows];rect=ax.bar(x+off,vals,width=.34,color=color,label=lab)
 ax.bar_label(rect,labels=[f'{v:,}' for v in vals],padding=3,fontsize=9,color=navy)
ax.set_xticks(x,[r['before']+' to '+r['after'] for r in rows]);ax.set(ylim=(0,27200),yticks=[0,5000,10000,15000,20000],ylabel='Pair order changes')
ax.legend(ncol=2,loc='upper center',frameon=False,fontsize=9.5,borderpad=0)
c=np.bincount(a['label']);W=np.random.default_rng(42).multinomial(len(c),[1/len(c)]*len(c),10000)
for first,last,color,name in [('AR','NP',navy,'Query from the image'),('FAR','FP',good,'Fixed query')]:
 v=[M[q] for q in [first,last]];center=np.array([s.mean() for s in v]);lo,hi=np.quantile(np.stack([W@np.bincount(a['label'],weights=s)/(W@c) for s in v],1),[.025,.975],axis=0)
 b.errorbar([0,1],center,yerr=[center-lo,hi-center],capsize=3,fmt='o-',color=color,lw=2.0,elinewidth=1.2,ms=7,label=name)
 for i,q in enumerate([first,last]):b.text(i+(.06 if i==0 else -.06),center[i]+(-3.8 if first=='AR' else 4.0),q+'  %.2f'%center[i],ha='left' if i==0 else 'right',color=color,fontsize=10,weight='bold',bbox=dict(facecolor='white',edgecolor='none',pad=0.6))
b.set(xticks=[0,1],xticklabels=['CLS output','Patch message'],xlim=(-.16,1.16),ylim=(36,82),yticks=[40,50,60,70],ylabel='mAP (all)');b.legend(ncol=2,loc='upper center',frameon=False,fontsize=8.7,borderpad=0,columnspacing=.8)
fig.text(.035,.074,'Left   |   Same 16 photo pairs per sketch at every step. The source photo is excluded from this diagnostic only.',color='#43566d',fontsize=9.5)
fig.text(.035,.027,'Right |   Full gallery. Error bars show 95% class bootstrap intervals for each mean. Both paths exclude the CLS key.',color='#43566d',fontsize=9.5)
for ext in ['pdf','png']:fig.savefig(D/('order-changes.'+ext),dpi=150,facecolor='white')
