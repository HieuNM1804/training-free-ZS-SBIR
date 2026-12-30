from analyze import *

def report():
 rows=[];z=zipfile.ZipFile(rec/'interaction.zip');main=zipfile.ZipFile(rec/'tables.zip');clusters=[]
 for i in (1,2):
  m=np.load(io.BytesIO(main.read(f'{i}/summary.npz')));y=m['y'];a=np.load(io.BytesIO(z.read(f'{i}/cutoff.npz')));fp=a['fp'].astype(float)
  for key in a:
   v=a[key].astype(float);d=v-fp;assert np.allclose(v[:,i-1],m[key][:,0],atol=.0002)
   for k,metric in enumerate(['all','200']):
    val,low,high,wins=effect(d[:,k],y)
    rows.append(dict(split=i,method=key,ap_at=metric,mean=v[:,k].mean(),delta=val,lo=low,hi=high,positive_classes=wins,precision=v[:,k+2].mean(),pos_change=d[:,4].mean(),old_neg_change=d[:,5].mean(),new_neg_change=d[:,6].mean(),same_neg_frac=v[:,7].mean(),margin_old=(d[:,4]-d[:,5]).mean(),margin_new=(d[:,4]-d[:,6]).mean()))
   for j,label in enumerate(m['names']):
    t=y==j;clusters.append(dict(split=i,method=key,label=label,change_all=d[t,0].mean(),change_200=d[t,1].mean(),change_p100=d[t,2].mean(),change_p200=d[t,3].mean(),turnover=1-v[t,7].mean()))
 table('cutoffs',rows);table('cutoff_per_class',clusters)
if __name__=='__main__':report()
