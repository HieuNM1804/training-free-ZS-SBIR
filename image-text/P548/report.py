from audit import *
rows=[['ext','tie','group','n','word','route','diff','lo','hi','impact','ilo','ihi']]
for k in (0,1):
 a=np.load(A.parent/f'P540/terms{k}.npz');p=np.load(A.parent/f'P302/{k}.npz');h=a['proposals'];y=a['y'];i=np.arange(len(y));m=h==a['w'][:,None];assert np.array_equal(a['side'],p['group'])and np.array_equal(y,p['y'][a['idx']]);T=p['ap'][:,h,y[:,None]].astype(float);R=a['v'][:,:2,0,1:].transpose(1,0,2).astype(float)
 for mode in ['first','uniform','last']:
  vals=[]
  for src in [T,R]:
   s=np.where(m[None],-1.,src);hit=s==s.max(2,keepdims=True);assert not (hit&m[None]).any()
   if mode=='uniform':z=(hit*src[::-1]).sum(2)/hit.sum(2)
   else:
    j=s.argmax(2)if mode=='first' else 31-s[:,:,::-1].argmax(2);z=np.array([src[1-t,i,j[t]]for t in (0,1)])
   vals.append(z.mean(0)*100)
  x,v=vals;r=np.load(A.parent/f'P289/{k}/rank289.npz')['q'][a['idx']];assert np.array_equal((r>0)&(r<=32),m.any(1));total=0
  for tag,g in [('hit',(r>0)&(r<=32)),('near',(r>32)&(r<=512)),('deep',r>512),('absent',r<1)]:
   row=[k+1,mode,tag,g.sum(),x[g].mean(),v[g].mean(),*ci((v-x)[g],y[g])[:3],*ci(g*(v-x),y)[:3]];rows.append(row);total+=row[9]
   if mode=='uniform':print(*row[:4],np.round(row[4:],3))
  ref=next(t for t in csv.DictReader((A.parent/'P547/matched.csv').open())if int(t['ext'])==k+1 and t['tie']==mode);assert abs(total-float(ref['diff']))<1e-7
table(A/'groups.csv',rows)
