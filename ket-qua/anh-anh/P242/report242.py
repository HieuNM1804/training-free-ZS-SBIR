from audit import *
names=['native','AR','fixed50','Route','gate'];rows=[['split','sketch','photo','mAP','precision','tie','d_Route','lo','hi','pos','C','up','down']];test=[]
for k in range(2):
 p=A/'gate242a'/str(k)
 if not (p/'done.json').exists():continue
 m,y,x=read(p);j=np.array(m['indices']);assert all(z['tol']for z in json.loads((p/'checks242.json').read_text())['route242'].values());a,b,u=read(A.parent/'P241'/'pair241a'/str(k));assert np.array_equal(b[j],y) and np.all(np.bincount(y)==40) and all(a[t]==m[t] for t in ['n','psha','model','gallery'])
 err=x[:,[0,1,4,16,19],0]-u[j][:,:5,0];print('control mean max',err.mean(0),abs(err).max(0));assert abs(err.mean(0)).max()<.01
 r=x[:,1:,0].reshape(len(y),5,5).transpose(0,2,1);print('Ext',k+1,'rows sketch, columns photo');print(np.round(r.mean(0),4));print('vs Route, AR',*[np.round(ci(r[:,4,4]-r[:,b,b],y)[:3],4)for b in [3,1]])
 for i in range(5):
  for h in range(5):rows.append([k+1,names[i],names[h],*x[:,1+i+5*h].mean(0),*ci(r[:,i,h]-r[:,3,3],y)])
 for b in [0,1,2,3]:test.append([k+1,names[b],*ci(r[:,4,4]-r[:,b,b],y)])
if len(rows)>1:table(A/'scores.csv',rows);table(A/'paired.csv',test)
