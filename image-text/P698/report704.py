from audit import *
rows=[['ext','gallery','contrast','mean','lo','hi','wins','classes','gross_up','gross_down']];ok=[]
for k in (0,1):
 z=np.load(A/f'p704{k}.npz');p=np.load(A/f'p700{k}.npz');t=np.load(A.parent/'P695'/f'p697{k}.npz');x=z['v'];y=z['y'];r=x[:,:3].astype(int)+1;N=len(y);ii=np.arange(N);assert np.array_equal(x[:,3:6],t['v'][:,64:67]) and np.all((r>0)&(r<=32))
 for h in [p,t]:assert np.array_equal(h['y'],y) and np.array_equal(h['idx'],z['idx'])
 print('ties',x[:,6].sum(),(x[:,:3]!=x[:,3:6]).sum());don=np.stack([np.flatnonzero((y==c)&(ii!=i)) for i,c in enumerate(y)]);assert don.shape==(N,39)
 full=p['full'].astype(float)*100;v=p['v'][:,:2,:,0].astype(float)*100
 for name,fold in [('full',[(full,full)]),('half',[(v[:,0],v[:,1]),(v[:,1],v[:,0])])]:
  out=[]
  for a,b in fold:
   def choose(q):
    ids=np.concatenate([np.zeros(q.shape[:-1]+(1,),dtype=int),np.ones(q.shape[:-1]+(1,),dtype=int),q],axis=-1);i=ii.reshape((N,)+(1,)*(ids.ndim-1));s=a[i,ids].argmax(-1,keepdims=True);return np.take_along_axis(b[i,ids],s,-1)[...,0]
   own=choose(r);ctrl=choose(r[don]).mean(1);top=choose(r[:,:0]);assert np.array_equal(top,b[ii,a[:,:2].argmax(1)])
   out.append(np.c_[b[:,0],b[:,1],b[ii[:,None],r],own,ctrl,top,b[ii,a.argmax(1)]])
  dd,first,native49,cls,fp,own,ctrl,top,anyword=np.mean(out,axis=0).T
  for tag,d in [('first',first-dd),('natural',native49-dd),('CLS',cls-dd),('FP',fp-dd),('own-DD',own-dd),('donor-DD',ctrl-dd),('own-donor',own-ctrl),('own-top',own-top),('any-own',anyword-own)]:
   line=[k+1,name,tag,*ci(d,y)];rows.append(line);print(*line[:3],np.round(line[3:6],4))
   if name=='half' and tag in ['own-DD','own-donor']:ok.append(line[4]>0 and (tag=='own-donor' or line[3]>=4))
print('gate',ok);table(A/'results704.csv',rows)
