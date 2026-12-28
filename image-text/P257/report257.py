from audit import *
rows=[['split','role','mAP','precision','ties','raw','delta','lo','hi','won','classes','up','down','repair','harm','in','out','pairs_tied','pairs','present','absent']]
words={r['DisplayName'].lower() for r in csv.DictReader(Path('.review/official-openimages-v7-boxable.csv').open(encoding='utf8'))}
for k in range(2):
 p=A/'exclusive257a'/str(k)
 if not (p/'checksums.json').exists() or not (p/'checks257.json').exists():continue
 m,y,x=read(p);x[:,:,4:]/=100;j=np.array(m['indices']);a,b,u=read(A.parent/'P254/nested254a'/str(k));assert np.array_equal(b[j],y) and np.all(np.bincount(y)==40) and all(a[t]==m[t] for t in ['n','psha','model','gallery']);ck=json.loads((p/'checks257.json').read_text())['route257'];assert all(t['tol']for t in ck.values())
 err=x[:,[0,1,3],0]-u[j][:,[0,1,2],0];print('control',err.mean(0),abs(err).max(0));assert abs(err.mean(0)).max()<.01
 v=np.array([q.replace('_',' ').lower()in words for q in m['names']])[y]
 for i,name in enumerate(['CLIP','all','exclusive','restricted','permuted','hard']):
  d=x[:,i,0]-x[:,1,0];row=[k+1,name,*x[:,i,:4].mean(0),*ci(d,y),*x[:,i,4:].mean(0),d[v].mean(),d[~v].mean()];rows.append(row);print(k+1,name,np.round(row[2:9]+row[-2:],4))
 print('vs sham',np.round(ci(x[:,2,0]-x[:,4,0],y)[:3],4))
if len(rows)>1:table(A/'scores.csv',rows)
