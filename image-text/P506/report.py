from audit import *
rows=[['ext','group','n','metric','avg','low','high','wins','classes','gain','loss']]
for k in range(2):
 a=np.load(A/f'terms{k}.npz');b=np.load(A.parent/f'P435/{k}.npz');f=np.load(A.parent/f'P302/{k}.npz');idx=a['idx'];y=a['y'];assert np.array_equal(f['y'][idx],y) and np.array_equal(b['y'],y) and np.array_equal(a['w'],b['w']);ids=a['h'];print('agreement',np.mean(ids==b['h']));assert np.mean(ids==b['h'])>.999
 s=f['ap'][:,ids,y[:,None]].astype(float).mean(0);d=s[:,::2]-s[:,1::2];d[(ids.reshape(len(y),16,2)==a['w'][:,None,None]).any(2)]=0;z=abs(d).sum(1);ok=z>0;v=a['v'];q=v[:,:,::2]-v[:,:,1::2];r=np.load(A.parent/f'P376/{k}.npz')['ranks'][idx];miss=(r>32).all(1)
 val=lambda u:50+50*(d*np.sign(u)).sum(1)/np.maximum(z,1e-30)
 dd=val(np.ones_like(d));test=val(q[:,0]);null=val(q[:,1]);
 for tag,g in [('all',ok),('miss',miss&ok)]:
  for name,w in [('DD',dd),('same',test),('shifted',null),('same-DD',test-dd),('same-shifted',test-null)]:
   row=[k+1,tag,int(g.sum()),name,*ci(w[g],y[g])];rows.append(row);print(*row[:4],np.round(row[4:7],3))
table(A/'agreement.csv',rows)
