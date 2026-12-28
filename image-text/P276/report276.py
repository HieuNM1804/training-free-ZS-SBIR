from audit import *
rows=[['split','group','evaluation','n','mass32','role','ap','delta','lo','hi','won','classes','up','down']]
for k in [0,1]:
 p=A/'tail276a'/str(k)
 if not(p/'checksums.json').exists():continue
 m,y,x=read(p);a,b,u=read(A.parent/f'P273/alias273a/{k}');assert all(m[i]==a[i] for i in ['model','gallery','psha','indices','qsha']) and np.array_equal(y,b)
 v=np.concatenate([np.load(p/f)['debit']for f,h in json.loads((p/'checksums.json').read_text())]);miss=v[:,0]>0
 assert len(y) in [1000,840] and miss.sum()==[268,305][k]
 print(k+1,'control',x[:,1,0].mean(),x[:,2,0].mean(),abs(x[:,2,0]-u[:,3,0]).mean())
 for g,subset in [(miss,'outside'),(y>=0,'all')]:
  for t,mode in [(2,'kd'),(9,'raw')]:
   S=v[g,t:t+7].T*100;full,head,near,far,rand,plus,minus=S;assert abs(S[:5].T-x[g,1:,0 if t==2 else 3]).max()<.001
   name=((plus-head)+(full-minus))*.5;other=full-head-name;assert np.max(abs(name+other+head-full))<1e-6
   for role,q in zip(['Route','head','near','far','rand','with_name','sans_name','alloc_name','alloc_rest','near_vs_rand'],[*S,name,other,near-rand]):
    if subset=='all' and role in ['with_name','sans_name','alloc_name','alloc_rest']:continue
    d=q if role.startswith(('alloc','near_vs')) else q-full
    row=[k+1,subset,mode,sum(g),v[g,1].mean(),role,q.mean(),*ci(d,y[g])];rows.append(row)
    if mode=='kd' and subset=='outside':print(role,np.round(row[6:10],3))
if len(rows)>1:table(A/'allocation.csv',rows)
