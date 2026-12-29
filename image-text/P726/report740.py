from audit import *
r=[['split','sample','cut','method','n','own','control','excess','lo','hi','wins','nc','empty']];tests=[]
for k,h in enumerate(['53fd22420102c3200e8312bb2090de627508631ffa9397752beaaa36ab5d0251','90333ade7f9e9eb3c555542a31218e781e4ee7797a8784526fa57e3f0e752ee6']):
 path=A/f'p740{k}.npz';assert sha(path)==h
 z=np.load(path);p=np.load(f'../P376/{k}.npz');o=np.load(f'p739{k}.npz');q=np.load(f'p733{k}.npz');y=z['y'];idx=np.r_[z['idx'],z['extra']];v=z['v'].astype(float);assert all(np.array_equal(z[i],f[i])for f in (q,o) for i in ['gallery','model','psha','qsha','idx','extra','y']);assert np.array_equal(y,p['y'][idx]);assert abs(v.sum(3)-1).max()<1e-6
 err=abs(v[:,k,:,0]-q['scores'][:,0,:][:,[1,2,4,5]]);print('errors',err.max(),err.mean(),z['checks']);assert err.mean()<.00005
 m=p['scores'][idx,:2][:,:,[0,1,3]].max((1,2))<.5;pilot=np.arange(len(y))<len(z['idx']);b=o['counts'][:,1:3].astype(float);g=b==b.max(2,keepdims=True);g=g/g.sum(2,keepdims=True);a=g.mean(1);assert np.all(a[np.arange(len(y)),y]==0)
 for name,l in [('all',y>=0),('other3',m),('pilot',m&pilot),('repeat',m&~pilot),('rest',~m)]:
  M=l&(np.bincount(y[l],minlength=y.max()+1)[y]>=2);c=y[M];u=a[M];s=np.zeros((y.max()+1,u.shape[1]));np.add.at(s,c,u);ref=(s[c]-u)/(np.bincount(c)[c,None]-1);assert np.allclose(ref.sum(1),1)
  for j in [0,1]:
   L=v[M,j,:,2:]*100;own=(L*u[:,None]).sum(2);ctl=(L*ref[:,None]).sum(2)
   for i,key in enumerate(['text','direct','CLS','message','text-direct']):
    x,d=(own[:,i],ctl[:,i]) if i<4 else (own[:,0]-own[:,1],ctl[:,0]-ctl[:,1]);row=[k+1,name,j,key,len(c),x.mean(),d.mean(),*ci(x-d,c)[:5],v[M,j,i,1].mean() if i<4 else ''];r.append(row)
    if name in ['other3','repeat','all'] and not j:print(*row[:5],np.round(row[5:10],3))
table(A/'loss740.csv',r)
