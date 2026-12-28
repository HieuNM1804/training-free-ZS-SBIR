from audit import *
from data236 import read as ref
rows=[['split','group','n','C','mAP601','mAP20931','mAP32875','diff_601_20931','lo','hi','pos','classes','up','down','diff_601_32875','lo2','hi2']]
words={r['DisplayName'].lower() for r in csv.DictReader(Path('.review/official-openimages-v7-boxable.csv').open(encoding='utf8'))};assert len(words)==601
for k in range(2):
 p=A/'box253a'/str(k)
 if not (p/'done.json').exists():continue
 m,y,x=read(p);ma,ya,a=read(A.parent/'P243/oi243a'/str(k));mb,yb,b=read(A.parent/'P241/pair241a'/str(k));assert all(m[f]==ma[f]==mb[f] for f in ['model','gallery','qsha','psha','n','nq','names']);assert np.array_equal(y,ya) and np.array_equal(y,yb)
 names,yr,_,h,v,_,_=ref(k);assert np.array_equal(y,yr);g=np.array([n.replace('_',' ').lower() in words for n in names])[y];print(k,'Absent:',[n for n in names if n.replace('_',' ').lower() not in words]);
 for name,r in [('all',y>=0),('covered',g),('absent',~g),('covered_miss',g&v&~h[:,0]),('covered_hit',g&h[:,0]),('compound',g&~v)]:
  if not r.any():continue
  u,w,z=x[r,4,0],a[r,4,0],b[r,4,0];row=[k+1,name,r.sum(),len(set(y[r])),u.mean(),w.mean(),z.mean(),*ci(u-w,y[r]),*ci(u-z,y[r])[:3]];rows.append(row);print(name,np.round(row[2:10],2))
if len(rows)>1:table(A/'vocabulary.csv',rows)
