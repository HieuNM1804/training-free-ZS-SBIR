from audit import *
rows=[['ext','tie','n','word','route','diff','lo','hi','wins','C','gain','loss']]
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
  x,v=vals;row=[k+1,mode,len(i),x.mean(),v.mean(),*ci(v-x,y)];rows.append(row);print(*row[:3],np.round(row[3:8],4))
  if mode=='first':
   c=[q for q in csv.DictReader((A.parent/'P540/cross.csv').open())if int(q['split'])==k+1 and q['menu']=='excluded'];assert abs(float(c[0]['word'])-x.mean())<1e-8 and abs(float(c[1]['route'])-v.mean())<1e-8
table(A/'matched.csv',rows)
