from audit import *
rows=[['ext','group','metric','n','score','lo','hi','wins','classes','gain','loss']];check=[]
for k in (0,1):
 a=np.load(A/f'terms{k}.npz');b=np.load(A.parent/f'P435/{k}.npz');f=np.load(A.parent/f'P302/{k}.npz');m,y,x=read(A.parent/f'P350/residual350a/{k}');assert all(np.array_equal(a[j],b[j])for j in ('y','w','h','rel'));assert np.array_equal(m['indices'],a['idx']) and np.array_equal(f['y'][a['idx']],y)
 ids=a['h'];r=a['values'].astype('f8');M=r[:,0];err=abs(M-b['margin']).max();print(k,err);assert err<.00001
 A1=r[:,1];A2=r[:,2];C=M-A1;D=M-A2;check.append([float(err),float((np.sign(C[:,0])==np.sign(D[:,0])).mean())]);ap=f['ap'][:,ids,y[:,None]].astype(float).mean(0);d=ap[:,::2]-ap[:,1::2];norm=abs(d).sum(1);assert (norm>0).all()
 def val(z):return 50+50*(d*np.sign(z)).sum(1)/norm
 dd=val(np.ones_like(d));role=val(M[:,0]);u=val(A1[:,0]);c=val(C[:,0]);ctrl=val(C[:,1]);rep=val(D[:,0]);second=val(C[:,2]);mask=(np.load(A.parent/f'P376/{k}.npz')['ranks'][a['idx']]>32).all(1)
 for group,h in [('all',y>=0),('miss',mask)]:
  for key,col in [('DD',dd),('role',role),('unary',u),('cycle',c),('next',ctrl),('rep',rep),('resembles',second),('cycle-DD',c-dd),('cycle-next',c-ctrl),('rep-DD',rep-dd)]:
   row=[k+1,group,key,int(h.sum()),*ci(col[h],y[h])];rows.append(row);print(k+1,group,key,np.round(row[4:7],3))
table(A/'cycle.csv',rows);(A/'checks.json').write_text(json.dumps(check))
