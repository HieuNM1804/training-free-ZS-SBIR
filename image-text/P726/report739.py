from audit import *
r=[['split','sample','measure','norm','n','eligible','same','offdiagonal','delta','lo','hi','wins','nc']]
for k in range(2):
 z=np.load(f'p739{k}.npz');o=np.load(f'p736{k}.npz');p=np.load(f'../P376/{k}.npz');ids=np.r_[z['idx'],z['extra']];y=z['y'];v=z['counts'].astype('f8')/200
 assert all(np.array_equal(z[x],o[x])for x in ('idx','extra','model','gallery','psha','qsha','y')) and np.allclose(v.sum(2),1) and np.array_equal(y,p['y'][ids])
 u=z['side'];nn=z['nn'].astype(int);assert len(u)==32875 and (nn!=np.arange(len(u))).all() and (u[nn]==u).all() and np.array_equal(np.bincount(u),[16438,16437]);J=np.r_[np.where(u==0)[0],np.where(u==1)[0]].astype('i8');assert hashlib.sha256(J.tobytes()).hexdigest()==str(z['part']);print('components',len(z['sizes']),'largest',z['sizes'].max())
 if k==0:nearest0=nn.copy();split=u.copy()
 else:print('changed nearest ids',sum(nearest0!=nn),'different half',sum(split!=u))

 print('replay',np.max(abs(v[:,0].max(1)-o['v'][:,0,2])));m=p['scores'][ids,:2][:,:,[0,1,3]].max((1,2))<.5;pilot=np.arange(len(y))<len(z['idx']);assert m.sum()==[345,377][k]
 for label,g in [('all',y>=0),('other3',m),('pilot',m&pilot),('repeat',m&~pilot),('rest',~m)]:
  ix=g&(np.bincount(y[g])[y]>=2) if g.all() else g&(np.bincount(y[g],minlength=y.max()+1)[y]>=2);c=y[ix]
  for a,n in [(1,'separate'),(3,'shared')]:
   for h in ['pair','mode']:
    x,b=v[ix,a],v[ix,a+1]
    if h=='mode':
     def mode(t):
      z=t==t.max(1,keepdims=True);return z/z.sum(1,keepdims=True)
     x,b=mode(x),mode(b)
    total=np.zeros((y.max()+1,b.shape[1]));np.add.at(total,c,b);ref=(total[c]-b)/(np.bincount(c)[c,None]-1);s=(x*b).sum(1)*100;d=(x*ref).sum(1)*100;row=[k+1,label,h,n,g.sum(),ix.sum(),s.mean(),d.mean(),*ci(s-d,c)[:5]];r.append(row)
    if label!='rest' and (n=='separate' or label=='other3'):print(*row[:6],np.round(row[6:11],2))
table(A/'disjoint739.csv',r)

